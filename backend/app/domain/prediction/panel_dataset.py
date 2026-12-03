"""Point-in-time multi-instrument panel dataset and walk-forward domain contracts (M2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from uuid import UUID

from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.inference_row import InferenceRow
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary
from app.domain.prediction.walk_forward_result import SkippedFoldRecord


def _validate_feature_schema(
    feature_names: tuple[str, ...] | list[str],
    feature_definitions: tuple[FeatureDefinition, ...] | list[FeatureDefinition],
    owner: str,
) -> tuple[tuple[str, ...], tuple[FeatureDefinition, ...]]:
    if not isinstance(feature_names, (tuple, list)):
        raise TypeError(
            f"{owner}.feature_names must be a tuple or list of str, got {type(feature_names).__name__}"
        )
    f_names = tuple(feature_names)
    if len(f_names) == 0:
        raise ValueError(f"{owner} must contain at least one feature")
    for i, name in enumerate(f_names):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{owner}.feature_names[{i}] must be a non-empty string, got {name!r}")
    if len(set(f_names)) != len(f_names):
        raise ValueError(f"{owner}.feature_names must be unique; found duplicates in {f_names}")

    if not isinstance(feature_definitions, (tuple, list)):
        raise TypeError(
            f"{owner}.feature_definitions must be a tuple or list of FeatureDefinition, "
            f"got {type(feature_definitions).__name__}"
        )
    f_defs = tuple(feature_definitions)
    for i, defn in enumerate(f_defs):
        if not isinstance(defn, FeatureDefinition):
            raise TypeError(
                f"{owner}.feature_definitions[{i}] must be a FeatureDefinition, got {type(defn).__name__}"
            )
    if len(f_names) != len(f_defs):
        raise ValueError(
            f"{owner}.feature_names length ({len(f_names)}) must equal "
            f"feature_definitions length ({len(f_defs)})"
        )
    return f_names, f_defs


def _validate_non_negative_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value}")


def _validate_instrument_ids(
    instrument_ids: tuple[UUID, ...] | list[UUID],
    owner: str,
) -> tuple[UUID, ...]:
    if not isinstance(instrument_ids, (tuple, list)):
        raise TypeError(
            f"{owner}.instrument_ids must be a tuple or list of UUID, got {type(instrument_ids).__name__}"
        )
    ids = tuple(instrument_ids)
    for i, inst_id in enumerate(ids):
        if not isinstance(inst_id, UUID):
            raise TypeError(
                f"{owner}.instrument_ids[{i}] must be a UUID instance, got {type(inst_id).__name__}"
            )
    if len(set(ids)) != len(ids):
        raise ValueError(f"{owner}.instrument_ids must not contain duplicate instrument IDs")
    return tuple(sorted(ids))


@dataclass(frozen=True)
class PanelInstrumentSummary:
    """Source provenance and retention summary for one instrument inside a panel dataset."""

    instrument_id: UUID
    bars_used: int
    retained_row_count: int
    dropped_incomplete_feature_count: int = 0
    dropped_incomplete_target_count: int = 0
    first_observation_date: date | None = None
    last_observation_date: date | None = None
    price_basis: PriceBasis | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.instrument_id, UUID):
            raise TypeError(
                f"PanelInstrumentSummary.instrument_id must be a UUID, got {type(self.instrument_id).__name__}"
            )
        _validate_non_negative_int(self.bars_used, "PanelInstrumentSummary.bars_used")
        _validate_non_negative_int(
            self.retained_row_count, "PanelInstrumentSummary.retained_row_count"
        )
        _validate_non_negative_int(
            self.dropped_incomplete_feature_count,
            "PanelInstrumentSummary.dropped_incomplete_feature_count",
        )
        _validate_non_negative_int(
            self.dropped_incomplete_target_count,
            "PanelInstrumentSummary.dropped_incomplete_target_count",
        )
        for attr_name in ("first_observation_date", "last_observation_date"):
            val = getattr(self, attr_name)
            if val is not None:
                if isinstance(val, datetime) or not isinstance(val, date):
                    raise TypeError(
                        f"PanelInstrumentSummary.{attr_name} must be a date or None, got {type(val).__name__}"
                    )
        if self.retained_row_count == 0:
            if self.first_observation_date is not None or self.last_observation_date is not None:
                raise ValueError(
                    "PanelInstrumentSummary observation dates must be None when retained_row_count is 0"
                )
        else:
            if self.first_observation_date is None or self.last_observation_date is None:
                raise ValueError(
                    "PanelInstrumentSummary requires first and last observation dates when retained_row_count > 0"
                )
            if self.first_observation_date > self.last_observation_date:
                raise ValueError(
                    "PanelInstrumentSummary.first_observation_date cannot be after last_observation_date"
                )
        if self.price_basis is not None and not isinstance(self.price_basis, PriceBasis):
            raise TypeError(
                f"PanelInstrumentSummary.price_basis must be a PriceBasis or None, "
                f"got {type(self.price_basis).__name__}"
            )


@dataclass(frozen=True)
class PanelFeatureMatrix:
    """Validated, immutable point-in-time multi-instrument research panel dataset.

    Observations are uniquely keyed by ``(instrument_id, observation_date)`` and
    strictly sorted in canonical panel order: ascending ``(observation_date, instrument_id)``.
    """

    instrument_ids: tuple[UUID, ...]
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]
    target_definition: TargetDefinition
    rows: tuple[DatasetRow, ...]
    universe: UniverseFilter | None = None
    observation_start: date | None = None
    observation_end: date | None = None
    dropped_incomplete_feature_count: int = 0
    dropped_incomplete_target_count: int = 0
    instrument_summaries: tuple[PanelInstrumentSummary, ...] = ()

    def __post_init__(self) -> None:
        sorted_ids = _validate_instrument_ids(self.instrument_ids, "PanelFeatureMatrix")
        object.__setattr__(self, "instrument_ids", sorted_ids)
        inst_set = set(sorted_ids)

        f_names, f_defs = _validate_feature_schema(
            self.feature_names,
            self.feature_definitions,
            "PanelFeatureMatrix",
        )
        object.__setattr__(self, "feature_names", f_names)
        object.__setattr__(self, "feature_definitions", f_defs)

        if not isinstance(self.target_definition, TargetDefinition):
            raise TypeError(
                f"PanelFeatureMatrix.target_definition must be a TargetDefinition, "
                f"got {type(self.target_definition).__name__}"
            )
        if self.universe is not None and not isinstance(self.universe, UniverseFilter):
            raise TypeError(
                f"PanelFeatureMatrix.universe must be a UniverseFilter or None, "
                f"got {type(self.universe).__name__}"
            )

        for attr_name in ("observation_start", "observation_end"):
            val = getattr(self, attr_name)
            if val is not None and (isinstance(val, datetime) or not isinstance(val, date)):
                raise TypeError(
                    f"PanelFeatureMatrix.{attr_name} must be a date or None, got {type(val).__name__}"
                )
        if (
            self.observation_start is not None
            and self.observation_end is not None
            and self.observation_start > self.observation_end
        ):
            raise ValueError(
                f"PanelFeatureMatrix.observation_start ({self.observation_start}) "
                f"cannot be after observation_end ({self.observation_end})"
            )

        _validate_non_negative_int(
            self.dropped_incomplete_feature_count,
            "PanelFeatureMatrix.dropped_incomplete_feature_count",
        )
        _validate_non_negative_int(
            self.dropped_incomplete_target_count,
            "PanelFeatureMatrix.dropped_incomplete_target_count",
        )

        if not isinstance(self.rows, (tuple, list)):
            raise TypeError(
                f"PanelFeatureMatrix.rows must be a tuple or list of DatasetRow, got {type(self.rows).__name__}"
            )
        r_tuple = tuple(self.rows)
        seen_keys: set[tuple[UUID, date]] = set()
        prev_order_key: tuple[date, UUID] | None = None
        for i, row in enumerate(r_tuple):
            if not isinstance(row, DatasetRow):
                raise TypeError(
                    f"PanelFeatureMatrix.rows[{i}] must be a DatasetRow, got {type(row).__name__}"
                )
            if row.instrument_id not in inst_set:
                raise ValueError(
                    f"PanelFeatureMatrix.rows[{i}].instrument_id ({row.instrument_id}) "
                    "is not present in PanelFeatureMatrix.instrument_ids"
                )
            if len(row.feature_values) != len(f_names):
                raise ValueError(
                    f"PanelFeatureMatrix.rows[{i}] feature_values width ({len(row.feature_values)}) "
                    f"does not match feature count ({len(f_names)})"
                )
            sample_key = (row.instrument_id, row.observation_date)
            if sample_key in seen_keys:
                raise ValueError(
                    f"PanelFeatureMatrix.rows[{i}] has duplicate sample key "
                    f"(instrument_id={row.instrument_id}, observation_date={row.observation_date})"
                )
            seen_keys.add(sample_key)

            order_key = (row.observation_date, row.instrument_id)
            if prev_order_key is not None and order_key <= prev_order_key:
                raise ValueError(
                    f"PanelFeatureMatrix rows must be deterministically ordered by "
                    f"(observation_date, instrument_id); row {i} ({order_key}) violates order "
                    f"after {prev_order_key}"
                )
            prev_order_key = order_key

        object.__setattr__(self, "rows", r_tuple)

        if not isinstance(self.instrument_summaries, (tuple, list)):
            raise TypeError(
                "PanelFeatureMatrix.instrument_summaries must be a tuple or list of PanelInstrumentSummary"
            )
        summaries = tuple(self.instrument_summaries)
        seen_summary_ids: set[UUID] = set()
        for i, s in enumerate(summaries):
            if not isinstance(s, PanelInstrumentSummary):
                raise TypeError(
                    f"PanelFeatureMatrix.instrument_summaries[{i}] must be a PanelInstrumentSummary, "
                    f"got {type(s).__name__}"
                )
            if s.instrument_id not in inst_set:
                raise ValueError(
                    f"PanelFeatureMatrix.instrument_summaries[{i}].instrument_id ({s.instrument_id}) "
                    "is not present in PanelFeatureMatrix.instrument_ids"
                )
            if s.instrument_id in seen_summary_ids:
                raise ValueError(
                    f"Duplicate instrument_id in instrument_summaries: {s.instrument_id}"
                )
            seen_summary_ids.add(s.instrument_id)
        if summaries and sum(s.retained_row_count for s in summaries) != len(r_tuple):
            raise ValueError(
                "Sum of PanelFeatureMatrix.instrument_summaries.retained_row_count must match total rows"
            )
        object.__setattr__(
            self, "instrument_summaries", tuple(sorted(summaries, key=lambda x: x.instrument_id))
        )

    @property
    def feature_matrix(self) -> tuple[tuple[Decimal, ...], ...]:
        """2D tuple of shape (n_samples, n_features)."""
        return tuple(r.feature_values for r in self.rows)

    @property
    def target_vector(self) -> tuple[Decimal, ...]:
        """1D tuple of shape (n_samples,)."""
        return tuple(r.target_value for r in self.rows)

    @property
    def row_instrument_ids(self) -> tuple[UUID, ...]:
        """Aligned 1D tuple of instrument_id per row."""
        return tuple(r.instrument_id for r in self.rows)

    @property
    def observation_dates(self) -> tuple[date, ...]:
        """Aligned 1D tuple of observation_date per row."""
        return tuple(r.observation_date for r in self.rows)

    @property
    def unique_observation_dates(self) -> tuple[date, ...]:
        """Sorted distinct observation dates present in the panel."""
        seen: list[date] = []
        last: date | None = None
        for r in self.rows:
            if r.observation_date != last:
                seen.append(r.observation_date)
                last = r.observation_date
        return tuple(seen)

    @property
    def realization_dates(self) -> tuple[date, ...]:
        """Aligned 1D tuple of realization_date per row."""
        return tuple(r.realization_date for r in self.rows)

    @property
    def active_instrument_ids(self) -> tuple[UUID, ...]:
        """Sorted unique instrument IDs that contributed at least one sample row."""
        return tuple(sorted({r.instrument_id for r in self.rows}))

    def rows_for_instrument(self, instrument_id: UUID) -> tuple[DatasetRow, ...]:
        """Return all rows belonging to ``instrument_id`` in chronological order."""
        return tuple(r for r in self.rows if r.instrument_id == instrument_id)

    def rows_for_date(self, observation_date: date) -> tuple[DatasetRow, ...]:
        """Return cross-sectional rows on ``observation_date`` sorted by ``instrument_id``."""
        return tuple(r for r in self.rows if r.observation_date == observation_date)

    def summary_for_instrument(self, instrument_id: UUID) -> PanelInstrumentSummary | None:
        """Return provenance summary for ``instrument_id`` when recorded."""
        for s in self.instrument_summaries:
            if s.instrument_id == instrument_id:
                return s
        return None

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class PanelInferenceMatrix:
    """Validated, immutable multi-instrument unlabeled panel matrix for inference."""

    instrument_ids: tuple[UUID, ...]
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]
    rows: tuple[InferenceRow, ...]
    universe: UniverseFilter | None = None
    observation_start: date | None = None
    observation_end: date | None = None
    dropped_incomplete_feature_count: int = 0
    instrument_summaries: tuple[PanelInstrumentSummary, ...] = ()

    def __post_init__(self) -> None:
        sorted_ids = _validate_instrument_ids(self.instrument_ids, "PanelInferenceMatrix")
        object.__setattr__(self, "instrument_ids", sorted_ids)
        inst_set = set(sorted_ids)

        f_names, f_defs = _validate_feature_schema(
            self.feature_names,
            self.feature_definitions,
            "PanelInferenceMatrix",
        )
        object.__setattr__(self, "feature_names", f_names)
        object.__setattr__(self, "feature_definitions", f_defs)

        if self.universe is not None and not isinstance(self.universe, UniverseFilter):
            raise TypeError(
                f"PanelInferenceMatrix.universe must be a UniverseFilter or None, "
                f"got {type(self.universe).__name__}"
            )
        for attr_name in ("observation_start", "observation_end"):
            val = getattr(self, attr_name)
            if val is not None and (isinstance(val, datetime) or not isinstance(val, date)):
                raise TypeError(
                    f"PanelInferenceMatrix.{attr_name} must be a date or None, got {type(val).__name__}"
                )
        if (
            self.observation_start is not None
            and self.observation_end is not None
            and self.observation_start > self.observation_end
        ):
            raise ValueError(
                f"PanelInferenceMatrix.observation_start ({self.observation_start}) "
                f"cannot be after observation_end ({self.observation_end})"
            )

        _validate_non_negative_int(
            self.dropped_incomplete_feature_count,
            "PanelInferenceMatrix.dropped_incomplete_feature_count",
        )

        if not isinstance(self.rows, (tuple, list)):
            raise TypeError("PanelInferenceMatrix.rows must be a tuple or list of InferenceRow")
        r_tuple = tuple(self.rows)
        seen_keys: set[tuple[UUID, date]] = set()
        prev_order_key: tuple[date, UUID] | None = None
        for i, row in enumerate(r_tuple):
            if not isinstance(row, InferenceRow):
                raise TypeError(
                    f"PanelInferenceMatrix.rows[{i}] must be an InferenceRow, got {type(row).__name__}"
                )
            if row.instrument_id not in inst_set:
                raise ValueError(
                    f"PanelInferenceMatrix.rows[{i}].instrument_id ({row.instrument_id}) "
                    "is not present in PanelInferenceMatrix.instrument_ids"
                )
            if len(row.feature_values) != len(f_names):
                raise ValueError(
                    f"PanelInferenceMatrix.rows[{i}] feature_values width ({len(row.feature_values)}) "
                    f"does not match feature count ({len(f_names)})"
                )
            sample_key = (row.instrument_id, row.observation_date)
            if sample_key in seen_keys:
                raise ValueError(
                    f"PanelInferenceMatrix.rows[{i}] has duplicate sample key "
                    f"(instrument_id={row.instrument_id}, observation_date={row.observation_date})"
                )
            seen_keys.add(sample_key)

            order_key = (row.observation_date, row.instrument_id)
            if prev_order_key is not None and order_key <= prev_order_key:
                raise ValueError(
                    f"PanelInferenceMatrix rows must be deterministically ordered by "
                    f"(observation_date, instrument_id); row {i} ({order_key}) violates order "
                    f"after {prev_order_key}"
                )
            prev_order_key = order_key
        object.__setattr__(self, "rows", r_tuple)

        if not isinstance(self.instrument_summaries, (tuple, list)):
            raise TypeError(
                "PanelInferenceMatrix.instrument_summaries must be a tuple or list of PanelInstrumentSummary"
            )
        summaries = tuple(self.instrument_summaries)
        seen_summary_ids: set[UUID] = set()
        for i, s in enumerate(summaries):
            if not isinstance(s, PanelInstrumentSummary):
                raise TypeError(
                    f"PanelInferenceMatrix.instrument_summaries[{i}] must be a PanelInstrumentSummary, "
                    f"got {type(s).__name__}"
                )
            if s.instrument_id not in inst_set:
                raise ValueError(
                    f"PanelInferenceMatrix.instrument_summaries[{i}].instrument_id ({s.instrument_id}) "
                    "is not present in PanelInferenceMatrix.instrument_ids"
                )
            if s.instrument_id in seen_summary_ids:
                raise ValueError(
                    f"Duplicate instrument_id in instrument_summaries: {s.instrument_id}"
                )
            seen_summary_ids.add(s.instrument_id)
        if summaries and sum(s.retained_row_count for s in summaries) != len(r_tuple):
            raise ValueError(
                "Sum of PanelInferenceMatrix.instrument_summaries.retained_row_count must match total rows"
            )
        object.__setattr__(
            self,
            "instrument_summaries",
            tuple(sorted(summaries, key=lambda x: x.instrument_id)),
        )

    @property
    def feature_matrix(self) -> tuple[tuple[Decimal, ...], ...]:
        return tuple(r.feature_values for r in self.rows)

    @property
    def row_instrument_ids(self) -> tuple[UUID, ...]:
        return tuple(r.instrument_id for r in self.rows)

    @property
    def observation_dates(self) -> tuple[date, ...]:
        return tuple(r.observation_date for r in self.rows)

    @property
    def unique_observation_dates(self) -> tuple[date, ...]:
        seen: list[date] = []
        last: date | None = None
        for r in self.rows:
            if r.observation_date != last:
                seen.append(r.observation_date)
                last = r.observation_date
        return tuple(seen)

    @property
    def active_instrument_ids(self) -> tuple[UUID, ...]:
        return tuple(sorted({r.instrument_id for r in self.rows}))

    def rows_for_instrument(self, instrument_id: UUID) -> tuple[InferenceRow, ...]:
        return tuple(r for r in self.rows if r.instrument_id == instrument_id)

    def rows_for_date(self, observation_date: date) -> tuple[InferenceRow, ...]:
        return tuple(r for r in self.rows if r.observation_date == observation_date)

    def summary_for_instrument(self, instrument_id: UUID) -> PanelInstrumentSummary | None:
        for s in self.instrument_summaries:
            if s.instrument_id == instrument_id:
                return s
        return None

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class PanelWalkForwardFold:
    """Immutable date-aligned walk-forward fold across a multi-instrument ``PanelFeatureMatrix``."""

    fold_index: int
    train_rows: tuple[DatasetRow, ...]
    val_rows: tuple[DatasetRow, ...]
    test_rows: tuple[DatasetRow, ...]
    val_rows_purged: int
    val_rows_embargoed: int
    test_rows_purged: int
    test_rows_embargoed: int
    boundary: WalkForwardBoundary
    config: WalkForwardConfig
    source_panel_instrument_ids: tuple[UUID, ...]
    source_panel_total_rows: int
    train_date_start_index: int
    train_date_end_index: int
    val_date_start_index: int
    val_date_end_index: int
    test_date_start_index: int
    test_date_end_index: int
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.config, WalkForwardConfig):
            raise TypeError(
                f"PanelWalkForwardFold.config must be a WalkForwardConfig, got {type(self.config).__name__}"
            )
        if not isinstance(self.boundary, WalkForwardBoundary):
            raise TypeError(
                f"PanelWalkForwardFold.boundary must be a WalkForwardBoundary, "
                f"got {type(self.boundary).__name__}"
            )
        sorted_ids = _validate_instrument_ids(
            self.source_panel_instrument_ids, "PanelWalkForwardFold"
        )
        object.__setattr__(self, "source_panel_instrument_ids", sorted_ids)
        inst_set = set(sorted_ids)

        f_names, f_defs = _validate_feature_schema(
            self.feature_names,
            self.feature_definitions,
            "PanelWalkForwardFold",
        )
        object.__setattr__(self, "feature_names", f_names)
        object.__setattr__(self, "feature_definitions", f_defs)

        _validate_non_negative_int(self.fold_index, "PanelWalkForwardFold.fold_index")
        for attr_name in (
            "val_rows_purged",
            "val_rows_embargoed",
            "test_rows_purged",
            "test_rows_embargoed",
            "source_panel_total_rows",
            "train_date_start_index",
            "train_date_end_index",
            "val_date_start_index",
            "val_date_end_index",
            "test_date_start_index",
            "test_date_end_index",
        ):
            _validate_non_negative_int(
                getattr(self, attr_name), f"PanelWalkForwardFold.{attr_name}"
            )

        object.__setattr__(self, "train_rows", tuple(self.train_rows))
        object.__setattr__(self, "val_rows", tuple(self.val_rows))
        object.__setattr__(self, "test_rows", tuple(self.test_rows))

        if not self.train_rows or not self.val_rows or not self.test_rows:
            raise ValueError(
                "PanelWalkForwardFold train_rows, val_rows, and test_rows must be non-empty"
            )

        for part_name, part_rows in (
            ("train_rows", self.train_rows),
            ("val_rows", self.val_rows),
            ("test_rows", self.test_rows),
        ):
            prev_order: tuple[date, UUID] | None = None
            for i, row in enumerate(part_rows):
                if not isinstance(row, DatasetRow):
                    raise TypeError(f"PanelWalkForwardFold.{part_name}[{i}] must be a DatasetRow")
                if row.instrument_id not in inst_set:
                    raise ValueError(
                        f"PanelWalkForwardFold.{part_name}[{i}] instrument_id {row.instrument_id} "
                        "not in source_panel_instrument_ids"
                    )
                if len(row.feature_values) != len(f_names):
                    raise ValueError(
                        f"PanelWalkForwardFold.{part_name}[{i}] feature width mismatch"
                    )
                order_key = (row.observation_date, row.instrument_id)
                if prev_order is not None and order_key <= prev_order:
                    raise ValueError(
                        f"PanelWalkForwardFold.{part_name} must be strictly sorted by (observation_date, instrument_id)"
                    )
                prev_order = order_key

        if self.train_rows[-1].observation_date >= self.val_rows[0].observation_date:
            raise ValueError(
                "PanelWalkForwardFold train observation dates must be strictly before val dates"
            )
        if self.val_rows[-1].observation_date >= self.test_rows[0].observation_date:
            raise ValueError(
                "PanelWalkForwardFold val observation dates must be strictly before test dates"
            )


@dataclass(frozen=True)
class PanelWalkForwardResult:
    """Immutable result of a date-aligned walk-forward run over a ``PanelFeatureMatrix``."""

    folds: tuple[PanelWalkForwardFold, ...]
    skipped_fold_records: tuple[SkippedFoldRecord, ...]
    config: WalkForwardConfig
    source_panel_instrument_ids: tuple[UUID, ...]
    source_panel_total_rows: int
    folds_attempted: int
    folds_skipped: int

    def __post_init__(self) -> None:
        if not isinstance(self.config, WalkForwardConfig):
            raise TypeError(
                f"PanelWalkForwardResult.config must be a WalkForwardConfig, "
                f"got {type(self.config).__name__}"
            )
        sorted_ids = _validate_instrument_ids(
            self.source_panel_instrument_ids, "PanelWalkForwardResult"
        )
        object.__setattr__(self, "source_panel_instrument_ids", sorted_ids)
        object.__setattr__(self, "folds", tuple(self.folds))
        object.__setattr__(self, "skipped_fold_records", tuple(self.skipped_fold_records))

        for attr_name in ("source_panel_total_rows", "folds_attempted", "folds_skipped"):
            _validate_non_negative_int(
                getattr(self, attr_name), f"PanelWalkForwardResult.{attr_name}"
            )
        if self.folds_skipped != len(self.skipped_fold_records):
            raise ValueError(
                f"PanelWalkForwardResult.folds_skipped ({self.folds_skipped}) must equal "
                f"len(skipped_fold_records) ({len(self.skipped_fold_records)})"
            )
        if self.folds_attempted != len(self.folds) + self.folds_skipped:
            raise ValueError(
                f"PanelWalkForwardResult.folds_attempted ({self.folds_attempted}) must equal "
                f"len(folds) ({len(self.folds)}) + folds_skipped ({self.folds_skipped})"
            )

        prev_idx: int | None = None
        for i, fold in enumerate(self.folds):
            if not isinstance(fold, PanelWalkForwardFold):
                raise TypeError(f"PanelWalkForwardResult.folds[{i}] must be a PanelWalkForwardFold")
            if prev_idx is not None and fold.fold_index <= prev_idx:
                raise ValueError(
                    "PanelWalkForwardResult.folds fold_index must be strictly increasing"
                )
            if fold.source_panel_instrument_ids != sorted_ids:
                raise ValueError(
                    f"PanelWalkForwardResult.folds[{i}].source_panel_instrument_ids mismatch"
                )
            prev_idx = fold.fold_index

    @property
    def folds_generated(self) -> int:
        return len(self.folds)
