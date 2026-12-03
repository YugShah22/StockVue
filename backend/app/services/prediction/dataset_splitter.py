"""Leakage-safe chronological dataset splitter for Phase 5.3."""

from __future__ import annotations

import math
from datetime import date
from uuid import UUID

from app.domain.prediction.dataset import DatasetRow, FeatureMatrix
from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.split_config import SplitConfig
from app.domain.prediction.split_result import SplitBoundary, SplitResult
from app.services.prediction._purge import (
    _apply_purge_and_embargo,
    _apply_purge_and_embargo_by_date,
)


class DatasetValidator:
    """Validates a :class:FeatureMatrix against structural and content invariants.

    This is a pure, stateless service: it never accesses repositories, databases,
    or external services, and it never modifies its input.

    The following invariants are checked, in order:

    1. The argument is a :class:FeatureMatrix instance.
    2. At least one row is present.
    3. All rows have the same `instrument_id` as the matrix.
    4. Observation dates are strictly chronologically ordered (no duplicates).
    5. Each row's `realization_date` is strictly after its `observation_date`
       (already guaranteed by :class:DatasetRow, verified here defensively).
    6. Feature names are unique (already guaranteed by :class:FeatureMatrix).
    7. All feature values and target values are finite :class:~decimal.Decimal
       values (already guaranteed by :class:DatasetRow, verified defensively).
    8. Feature and target value are valid (not NaN, not Infinity).

    :meth:alidate raises `ValueError` or `TypeError` on the first
    violation found, with a descriptive message.  It returns `None` on success.
    """

    def validate(self, matrix: FeatureMatrix) -> None:
        if not isinstance(matrix, FeatureMatrix):
            raise TypeError(
                f"DatasetValidator.validate expects a FeatureMatrix, got {type(matrix).__name__}"
            )

        if len(matrix.rows) == 0:
            raise ValueError("FeatureMatrix must contain at least one row")

        # Feature-name uniqueness is enforced by FeatureMatrix.__post_init__,
        # but we assert it here explicitly for defence-in-depth.
        if len(set(matrix.feature_names)) != len(matrix.feature_names):
            raise ValueError(
                f"FeatureMatrix.feature_names contains duplicates; found {matrix.feature_names}"
            )

        prev_obs: date | None = None
        for i, row in enumerate(matrix.rows):
            # Instrument consistency
            if row.instrument_id != matrix.instrument_id:
                raise ValueError(
                    f"FeatureMatrix.rows[{i}] instrument_id ({row.instrument_id}) "
                    f"does not match matrix instrument_id ({matrix.instrument_id})"
                )
            # Chronological ordering
            if prev_obs is not None and row.observation_date <= prev_obs:
                if row.observation_date == prev_obs:
                    raise ValueError(
                        f"FeatureMatrix.rows[{i}] has duplicate observation_date "
                        f"{row.observation_date}"
                    )
                raise ValueError(
                    f"FeatureMatrix rows are not strictly chronologically ordered; "
                    f"row {i} observation_date {row.observation_date} is not after "
                    f"preceding date {prev_obs}"
                )
            # Realization strictly after observation
            if row.realization_date <= row.observation_date:
                raise ValueError(
                    f"FeatureMatrix.rows[{i}] realization_date ({row.realization_date}) "
                    f"must be strictly after observation_date ({row.observation_date})"
                )
            # Finite feature values (defensive re-check)
            for j, fv in enumerate(row.feature_values):
                if not fv.is_finite():
                    raise ValueError(
                        f"FeatureMatrix.rows[{i}].feature_values[{j}] is not finite: {fv}"
                    )
            # Finite target value
            if not row.target_value.is_finite():
                raise ValueError(
                    f"FeatureMatrix.rows[{i}].target_value is not finite: {row.target_value}"
                )
            prev_obs = row.observation_date


class PanelDatasetValidator:
    """Validates a :class:`~app.domain.prediction.panel_dataset.PanelFeatureMatrix`."""

    def validate(self, panel: PanelFeatureMatrix) -> None:
        if not isinstance(panel, PanelFeatureMatrix):
            raise TypeError(
                f"PanelDatasetValidator.validate expects a PanelFeatureMatrix, got {type(panel).__name__}"
            )
        if len(panel.rows) == 0:
            raise ValueError("PanelFeatureMatrix must contain at least one row")
        if len(set(panel.feature_names)) != len(panel.feature_names):
            raise ValueError(
                f"PanelFeatureMatrix.feature_names contains duplicates; found {panel.feature_names}"
            )

        inst_set = set(panel.instrument_ids)
        seen_keys: set[tuple[UUID, date]] = set()
        prev_order: tuple[date, UUID] | None = None
        for i, row in enumerate(panel.rows):
            if row.instrument_id not in inst_set:
                raise ValueError(
                    f"PanelFeatureMatrix.rows[{i}].instrument_id ({row.instrument_id}) "
                    "is not declared in panel.instrument_ids"
                )
            key = (row.instrument_id, row.observation_date)
            if key in seen_keys:
                raise ValueError(f"PanelFeatureMatrix.rows[{i}] has duplicate sample key {key}")
            seen_keys.add(key)
            order_key = (row.observation_date, row.instrument_id)
            if prev_order is not None and order_key <= prev_order:
                raise ValueError(
                    "PanelFeatureMatrix rows are not sorted by (observation_date, instrument_id)"
                )
            if row.realization_date <= row.observation_date:
                raise ValueError(
                    f"PanelFeatureMatrix.rows[{i}] realization_date ({row.realization_date}) "
                    f"must be strictly after observation_date ({row.observation_date})"
                )
            for j, fv in enumerate(row.feature_values):
                if not fv.is_finite():
                    raise ValueError(
                        f"PanelFeatureMatrix.rows[{i}].feature_values[{j}] is not finite: {fv}"
                    )
            if not row.target_value.is_finite():
                raise ValueError(
                    f"PanelFeatureMatrix.rows[{i}].target_value is not finite: {row.target_value}"
                )
            prev_order = order_key


class DatasetSplitter:
    """Splits a validated :class:FeatureMatrix chronologically into train / val / test sets.

    This is a pure, stateless service.  It never accesses repositories,
    databases, or external services, and never modifies its inputs.

    Algorithm
    ---------
    Given *n* total rows and a :class:SplitConfig:

    1. **Allocate** raw segment sizes::

           train_size = floor(train_fraction * n)
           val_size   = floor(val_fraction   * n)
           test_size  = n - train_size - val_size

       The remainder from integer rounding is absorbed by the test split.

    2. **Validate** that all raw segments contain at least one row.

    3. **Purge** overlapping target intervals from the head of the validation
       segment (when `config.purge_overlap is True`).  A validation row is
       purged when::

           row.observation_date < max_train_realization_date

       where `max_train_realization_date` is the maximum `realization_date`
       across all rows in the training segment.

    4. **Embargo** the first `config.embargo_bars` rows from the head of the
       validation segment (after purging).

    5. Repeat steps 3 and 4 for the test segment, using the maximum `realization_date`
       across all retained prior rows (training and validation) as the boundary.

    6. Build and return an immutable :class:SplitResult.

    Raises
    ------
    TypeError
        If *matrix* or *config* have incorrect types.
    ValueError
        If the matrix is invalid (via :class:DatasetValidator) or if any
        raw segment would be empty after allocation.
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

    def split(self, matrix: FeatureMatrix, config: SplitConfig) -> SplitResult:
        """Split *matrix* chronologically according to *config*.

        Parameters
        ----------
        matrix:
            A validated :class:FeatureMatrix.  Must contain at least 3 rows
            (so that each raw segment has at least one row).
        config:
            The :class:SplitConfig controlling fractions, purging, and embargo.

        Returns
        -------
        SplitResult
            An immutable result containing the three data partitions together
            with full audit metadata.

        Raises
        ------
        TypeError
            If *matrix* is not a :class:FeatureMatrix or *config* is not a
            :class:SplitConfig.
        ValueError
            If the matrix fails validation, or if any raw allocation segment
            would have zero rows.
        """
        if not isinstance(config, SplitConfig):
            raise TypeError(f"config must be a SplitConfig, got {type(config).__name__}")

        # Validate matrix structural invariants
        self._validator.validate(matrix)

        rows: tuple[DatasetRow, ...] = matrix.rows
        n = len(rows)

        # --- 1. Allocate raw segment sizes -----------------------------------
        train_size = math.floor(config.train_fraction * n)
        val_size = math.floor(config.val_fraction * n)
        test_size = n - train_size - val_size  # absorbs rounding remainder

        if train_size < 1:
            raise ValueError(
                f"train_fraction {config.train_fraction} allocates 0 rows from {n} total rows; "
                f"increase train_fraction or provide more data"
            )
        if val_size < 1:
            raise ValueError(
                f"val_fraction {config.val_fraction} allocates 0 rows from {n} total rows; "
                f"increase val_fraction or provide more data"
            )
        if test_size < 1:
            raise ValueError(
                f"test_fraction {config.test_fraction} allocates 0 rows from {n} total rows; "
                f"increase test_fraction or provide more data"
            )

        # --- 2. Slice raw segments -------------------------------------------
        train_raw: tuple[DatasetRow, ...] = rows[:train_size]
        val_raw: tuple[DatasetRow, ...] = rows[train_size : train_size + val_size]
        test_raw: tuple[DatasetRow, ...] = rows[train_size + val_size :]

        # --- 3 & 4. Purge and embargo validation split -----------------------
        max_train_realization = max(r.realization_date for r in train_raw)
        val_rows, val_purged, val_embargoed = _apply_purge_and_embargo(
            segment=val_raw,
            max_prior_realization_date=max_train_realization,
            purge_overlap=config.purge_overlap,
            embargo_bars=config.embargo_bars,
        )

        if len(val_rows) == 0:
            raise ValueError(
                f"Purging and embargo removed all rows from validation split "
                f"({val_purged} purged, {val_embargoed} embargoed); "
                f"increase val_fraction, decrease embargo_bars, or provide more data"
            )

        # --- 5. Purge and embargo test split ---------------------------------
        # Test rows must not overlap with ANY prior split (train or validation).
        # We take the maximum realization date across all retained prior rows.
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
            raise ValueError(
                f"Purging and embargo removed all rows from test split "
                f"({test_purged} purged, {test_embargoed} embargoed); "
                f"increase test_fraction, decrease embargo_bars, or provide more data"
            )

        # --- 6. Build boundary metadata --------------------------------------
        boundary = SplitBoundary(
            last_train_observation_date=train_raw[-1].observation_date,
            first_val_observation_date=val_rows[0].observation_date,
            last_val_observation_date=val_rows[-1].observation_date,
            first_test_observation_date=test_rows[0].observation_date,
        )

        return SplitResult(
            train_rows=train_raw,
            val_rows=val_rows,
            test_rows=test_rows,
            config=config,
            boundary=boundary,
            val_rows_purged=val_purged,
            val_rows_embargoed=val_embargoed,
            test_rows_purged=test_purged,
            test_rows_embargoed=test_embargoed,
            total_rows=n,
        )

    def split_panel(self, panel: PanelFeatureMatrix, config: SplitConfig) -> SplitResult:
        """Split a multi-instrument ``PanelFeatureMatrix`` strictly by chronological observation date.

        All constituents sharing an ``observation_date`` remain in the same partition,
        target-interval purging compares against the maximum ``realization_date`` across
        all instruments in preceding partitions, and ``embargo_bars`` advances by distinct
        observation dates.
        """
        if not isinstance(config, SplitConfig):
            raise TypeError(f"config must be a SplitConfig, got {type(config).__name__}")

        self._panel_validator.validate(panel)

        dates = panel.unique_observation_dates
        num_dates = len(dates)
        train_d = math.floor(config.train_fraction * num_dates)
        val_d = math.floor(config.val_fraction * num_dates)
        test_d = num_dates - train_d - val_d

        if train_d < 1 or val_d < 1 or test_d < 1:
            raise ValueError(
                f"SplitConfig fractions ({config.train_fraction}, {config.val_fraction}, "
                f"{config.test_fraction}) allocate empty date partition from {num_dates} "
                f"distinct panel dates (train={train_d}, val={val_d}, test={test_d})"
            )

        train_date_set = set(dates[:train_d])
        val_date_set = set(dates[train_d : train_d + val_d])

        train_raw_list: list[DatasetRow] = []
        val_raw_list: list[DatasetRow] = []
        test_raw_list: list[DatasetRow] = []
        for row in panel.rows:
            if row.observation_date in train_date_set:
                train_raw_list.append(row)
            elif row.observation_date in val_date_set:
                val_raw_list.append(row)
            else:
                test_raw_list.append(row)

        train_raw = tuple(train_raw_list)
        val_raw = tuple(val_raw_list)
        test_raw = tuple(test_raw_list)

        max_train_realization = max(r.realization_date for r in train_raw)
        val_rows, val_purged, val_embargoed = _apply_purge_and_embargo_by_date(
            segment=val_raw,
            max_prior_realization_date=max_train_realization,
            purge_overlap=config.purge_overlap,
            embargo_bars=config.embargo_bars,
        )
        if len(val_rows) == 0:
            raise ValueError(
                f"Purging and embargo removed all rows from validation split "
                f"({val_purged} purged, {val_embargoed} embargoed)"
            )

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
            raise ValueError(
                f"Purging and embargo removed all rows from test split "
                f"({test_purged} purged, {test_embargoed} embargoed)"
            )

        boundary = SplitBoundary(
            last_train_observation_date=train_raw[-1].observation_date,
            first_val_observation_date=val_rows[0].observation_date,
            last_val_observation_date=val_rows[-1].observation_date,
            first_test_observation_date=test_rows[0].observation_date,
        )

        return SplitResult(
            train_rows=train_raw,
            val_rows=val_rows,
            test_rows=test_rows,
            config=config,
            boundary=boundary,
            val_rows_purged=val_purged,
            val_rows_embargoed=val_embargoed,
            test_rows_purged=test_purged,
            test_rows_embargoed=test_embargoed,
            total_rows=len(panel.rows),
        )
