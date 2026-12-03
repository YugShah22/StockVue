"""Leakage-safe walk-forward cross-validation splitter for Phase 5.5.3."""

from __future__ import annotations

from datetime import date
from uuid import UUID

from app.domain.prediction.dataset import DatasetRow, FeatureMatrix
from app.domain.prediction.panel_dataset import (
    PanelFeatureMatrix,
    PanelWalkForwardFold,
    PanelWalkForwardResult,
)
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary, WalkForwardFold
from app.domain.prediction.walk_forward_result import SkippedFoldRecord, WalkForwardResult
from app.services.prediction._purge import (
    _apply_purge_and_embargo,
    _apply_purge_and_embargo_by_date,
)
from app.services.prediction.dataset_splitter import DatasetValidator, PanelDatasetValidator


class WalkForwardSplitter:
    """Generates chronological walk-forward cross-validation folds from a FeatureMatrix.

    This is a pure, stateless service.  It never accesses repositories,
    databases, or external services, and never modifies its inputs.

    Algorithm
    ---------
    Given a :class:`~app.domain.prediction.dataset.FeatureMatrix` with *N* rows
    and a :class:`~app.domain.prediction.walk_forward_config.WalkForwardConfig`,
    fold *k* is defined as follows.

    **Expanding window** (``window_mode="expanding"``)::

        train  = rows[0 : W_tr + k * S]
        val    = rows[W_tr + k * S : W_tr + k * S + W_v]          (raw, before purge)
        test   = rows[W_tr + k * S + W_v : W_tr + k * S + W_v + W_te]  (raw)

    **Rolling window** (``window_mode="rolling"``)::

        train  = rows[k * S : k * S + W_tr]
        val    = rows[k * S + W_tr : k * S + W_tr + W_v]          (raw)
        test   = rows[k * S + W_tr + W_v : k * S + W_tr + W_v + W_te]  (raw)

    Generation stops when ``test_end > N`` (the test window would extend beyond
    the dataset).

    For each attempt:

    1. Validate that ``len(train_raw) >= config.min_train_samples``.  Skip if not.
    2. Apply purge and embargo to the validation segment using the maximum
       realization date across training rows.  Skip the fold if val becomes empty.
    3. Apply purge and embargo to the test segment using the maximum realization
       date across training **and retained validation** rows.  Skip if empty.
    4. Build and append a :class:`~app.domain.prediction.walk_forward_fold.WalkForwardFold`.

    Purge condition (identical to :class:`~app.services.prediction.dataset_splitter.DatasetSplitter`)::

        row.observation_date < max_prior_realization_date  (strict less-than)

    Raises
    ------
    TypeError
        If *matrix* is not a :class:`~app.domain.prediction.dataset.FeatureMatrix`
        or *config* is not a
        :class:`~app.domain.prediction.walk_forward_config.WalkForwardConfig`.
    ValueError
        If the matrix fails :class:`~app.services.prediction.dataset_splitter.DatasetValidator` checks.
    """

    def __init__(self) -> None:
        self._validator = DatasetValidator()
        self._panel_validator = PanelDatasetValidator()

    @property
    def validator(self) -> DatasetValidator:
        return self._validator

    @property
    def panel_validator(self) -> PanelDatasetValidator:
        return self._panel_validator

    def split(self, matrix: FeatureMatrix, config: WalkForwardConfig) -> WalkForwardResult:
        """Generate walk-forward folds from *matrix* according to *config*.

        Parameters
        ----------
        matrix:
            A validated :class:`~app.domain.prediction.dataset.FeatureMatrix`.
        config:
            The :class:`~app.domain.prediction.walk_forward_config.WalkForwardConfig`
            controlling window sizes, step, purging, and embargo.

        Returns
        -------
        WalkForwardResult
            An immutable result containing all retained folds and audit metadata.
            ``len(result.folds)`` may be 0 if the dataset is too small or all
            folds are skipped.
        """
        if not isinstance(config, WalkForwardConfig):
            raise TypeError(f"config must be a WalkForwardConfig, got {type(config).__name__}")

        self._validator.validate(matrix)

        rows: tuple[DatasetRow, ...] = matrix.rows
        N = len(rows)
        instrument_id: UUID = matrix.instrument_id

        W_tr = config.train_window_size
        W_v = config.val_window_size
        W_te = config.test_window_size
        S = config.step_size

        folds: list[WalkForwardFold] = []
        skipped_records: list[SkippedFoldRecord] = []
        folds_attempted = 0
        k = 0

        while True:
            # --- Compute raw window boundaries for fold attempt k ---
            if config.window_mode == "expanding":
                train_start = 0
                train_end = W_tr + k * S
            else:  # rolling
                train_start = k * S
                train_end = train_start + W_tr

            val_start = train_end
            val_end = val_start + W_v
            test_start = val_end
            test_end = test_start + W_te

            # Termination: stop when test window extends beyond the dataset
            if test_end > N:
                break

            folds_attempted += 1

            train_raw: tuple[DatasetRow, ...] = rows[train_start:train_end]
            val_raw: tuple[DatasetRow, ...] = rows[val_start:val_end]
            test_raw: tuple[DatasetRow, ...] = rows[test_start:test_end]

            # --- 1. Minimum training samples check ---
            if len(train_raw) < config.min_train_samples:
                skipped_records.append(SkippedFoldRecord(k, "INSUFFICIENT_TRAIN_SAMPLES"))
                k += 1
                continue

            # --- 2. Purge and embargo validation segment ---
            max_train_realization = max(r.realization_date for r in train_raw)
            val_rows, val_purged, val_embargoed = _apply_purge_and_embargo(
                segment=val_raw,
                max_prior_realization_date=max_train_realization,
                purge_overlap=config.purge_overlap,
                embargo_bars=config.embargo_bars,
            )

            if len(val_rows) == 0:
                val_reason = (
                    "VAL_EMPTY_AFTER_PURGE"
                    if val_purged == len(val_raw)
                    else "VAL_EMPTY_AFTER_EMBARGO"
                )
                skipped_records.append(SkippedFoldRecord(k, val_reason))
                k += 1
                continue

            # --- 3. Purge and embargo test segment ---
            # Test must not overlap ANY prior segment (train or retained val).
            max_prior_realization = max(
                max_train_realization,
                max(r.realization_date for r in val_rows),
            )
            test_rows, test_purged, test_embargoed = _apply_purge_and_embargo(
                segment=test_raw,
                max_prior_realization_date=max_prior_realization,
                purge_overlap=config.purge_overlap,
                embargo_bars=config.embargo_bars,
            )

            if len(test_rows) == 0:
                test_reason = (
                    "TEST_EMPTY_AFTER_PURGE"
                    if test_purged == len(test_raw)
                    else "TEST_EMPTY_AFTER_EMBARGO"
                )
                skipped_records.append(SkippedFoldRecord(k, test_reason))
                k += 1
                continue

            # --- 4. Build fold ---
            boundary = WalkForwardBoundary(
                first_train_observation_date=train_raw[0].observation_date,
                last_train_observation_date=train_raw[-1].observation_date,
                first_val_observation_date=val_rows[0].observation_date,
                last_val_observation_date=val_rows[-1].observation_date,
                first_test_observation_date=test_rows[0].observation_date,
                last_test_observation_date=test_rows[-1].observation_date,
            )
            folds.append(
                WalkForwardFold(
                    fold_index=k,
                    train_rows=train_raw,
                    val_rows=val_rows,
                    test_rows=test_rows,
                    val_rows_purged=val_purged,
                    val_rows_embargoed=val_embargoed,
                    test_rows_purged=test_purged,
                    test_rows_embargoed=test_embargoed,
                    boundary=boundary,
                    config=config,
                    source_matrix_instrument_id=instrument_id,
                    source_matrix_total_rows=N,
                    train_window_start_index=train_start,
                    train_window_end_index=train_end,
                    val_window_start_index=val_start,
                    val_window_end_index=val_end,
                    test_window_start_index=test_start,
                    test_window_end_index=test_end,
                    feature_names=matrix.feature_names,
                    feature_definitions=matrix.feature_definitions,
                )
            )
            k += 1

        return WalkForwardResult(
            folds=tuple(folds),
            skipped_fold_records=tuple(skipped_records),
            config=config,
            source_matrix_instrument_id=instrument_id,
            source_matrix_total_rows=N,
            folds_attempted=folds_attempted,
            folds_skipped=len(skipped_records),
        )

    def split_panel(
        self, panel: PanelFeatureMatrix, config: WalkForwardConfig
    ) -> PanelWalkForwardResult:
        """Generate date-aligned walk-forward folds over a multi-instrument ``PanelFeatureMatrix``.

        Window sizes and step sizes advance over distinct chronological observation dates
        so cross-sectional rows on the same date always remain together. Purging uses
        the maximum realization date across all instruments in prior partitions, and
        embargo steps forward by distinct observation dates.
        """
        if not isinstance(config, WalkForwardConfig):
            raise TypeError(f"config must be a WalkForwardConfig, got {type(config).__name__}")

        self._panel_validator.validate(panel)

        dates = panel.unique_observation_dates
        num_dates = len(dates)
        rows_by_date: dict[date, list[DatasetRow]] = {}
        for row in panel.rows:
            rows_by_date.setdefault(row.observation_date, []).append(row)

        def _collect_slice(d_start: int, d_end: int) -> tuple[DatasetRow, ...]:
            collected: list[DatasetRow] = []
            for d in dates[d_start:d_end]:
                collected.extend(rows_by_date[d])
            return tuple(collected)

        W_tr = config.train_window_size
        W_v = config.val_window_size
        W_te = config.test_window_size
        S = config.step_size

        folds: list[PanelWalkForwardFold] = []
        skipped_records: list[SkippedFoldRecord] = []
        folds_attempted = 0
        k = 0

        while True:
            if config.window_mode == "expanding":
                train_start = 0
                train_end = W_tr + k * S
            else:
                train_start = k * S
                train_end = train_start + W_tr

            val_start = train_end
            val_end = val_start + W_v
            test_start = val_end
            test_end = test_start + W_te

            if test_end > num_dates:
                break

            folds_attempted += 1

            train_raw = _collect_slice(train_start, train_end)
            val_raw = _collect_slice(val_start, val_end)
            test_raw = _collect_slice(test_start, test_end)

            if len(train_raw) < config.min_train_samples:
                skipped_records.append(SkippedFoldRecord(k, "INSUFFICIENT_TRAIN_SAMPLES"))
                k += 1
                continue

            max_train_realization = max(r.realization_date for r in train_raw)
            val_rows, val_purged, val_embargoed = _apply_purge_and_embargo_by_date(
                segment=val_raw,
                max_prior_realization_date=max_train_realization,
                purge_overlap=config.purge_overlap,
                embargo_bars=config.embargo_bars,
            )
            if len(val_rows) == 0:
                val_reason = (
                    "VAL_EMPTY_AFTER_PURGE"
                    if val_purged == len(val_raw)
                    else "VAL_EMPTY_AFTER_EMBARGO"
                )
                skipped_records.append(SkippedFoldRecord(k, val_reason))
                k += 1
                continue

            max_prior_realization = max(
                max_train_realization,
                max(r.realization_date for r in val_rows),
            )
            test_rows, test_purged, test_embargoed = _apply_purge_and_embargo_by_date(
                segment=test_raw,
                max_prior_realization_date=max_prior_realization,
                purge_overlap=config.purge_overlap,
                embargo_bars=config.embargo_bars,
            )
            if len(test_rows) == 0:
                test_reason = (
                    "TEST_EMPTY_AFTER_PURGE"
                    if test_purged == len(test_raw)
                    else "TEST_EMPTY_AFTER_EMBARGO"
                )
                skipped_records.append(SkippedFoldRecord(k, test_reason))
                k += 1
                continue

            boundary = WalkForwardBoundary(
                first_train_observation_date=train_raw[0].observation_date,
                last_train_observation_date=train_raw[-1].observation_date,
                first_val_observation_date=val_rows[0].observation_date,
                last_val_observation_date=val_rows[-1].observation_date,
                first_test_observation_date=test_rows[0].observation_date,
                last_test_observation_date=test_rows[-1].observation_date,
            )
            folds.append(
                PanelWalkForwardFold(
                    fold_index=k,
                    train_rows=train_raw,
                    val_rows=val_rows,
                    test_rows=test_rows,
                    val_rows_purged=val_purged,
                    val_rows_embargoed=val_embargoed,
                    test_rows_purged=test_purged,
                    test_rows_embargoed=test_embargoed,
                    boundary=boundary,
                    config=config,
                    source_panel_instrument_ids=panel.instrument_ids,
                    source_panel_total_rows=len(panel.rows),
                    train_date_start_index=train_start,
                    train_date_end_index=train_end,
                    val_date_start_index=val_start,
                    val_date_end_index=val_end,
                    test_date_start_index=test_start,
                    test_date_end_index=test_end,
                    feature_names=panel.feature_names,
                    feature_definitions=panel.feature_definitions,
                )
            )
            k += 1

        return PanelWalkForwardResult(
            folds=tuple(folds),
            skipped_fold_records=tuple(skipped_records),
            config=config,
            source_panel_instrument_ids=panel.instrument_ids,
            source_panel_total_rows=len(panel.rows),
            folds_attempted=folds_attempted,
            folds_skipped=len(skipped_records),
        )
