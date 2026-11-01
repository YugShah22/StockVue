"""Walk-forward validation result domain model for Phase 5.5.3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
from uuid import UUID

from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardFold


class SkippedFoldRecord(NamedTuple):
    """Lightweight record describing why a fold attempt was skipped.

    Attributes
    ----------
    candidate_fold_index:
        The 0-based attempt index of the skipped fold.
    reason:
        One of:

        * ``"INSUFFICIENT_TRAIN_SAMPLES"`` — raw training window contained
          fewer rows than ``config.min_train_samples``.
        * ``"VAL_EMPTY_AFTER_PURGE"`` — all validation rows were eliminated by
          purging alone.
        * ``"VAL_EMPTY_AFTER_EMBARGO"`` — validation rows survived purging but
          were eliminated by embargo.
        * ``"TEST_EMPTY_AFTER_PURGE"`` — all test rows were eliminated by
          purging alone.
        * ``"TEST_EMPTY_AFTER_EMBARGO"`` — test rows survived purging but
          were eliminated by embargo.
    """

    candidate_fold_index: int
    reason: str


@dataclass(frozen=True)
class WalkForwardResult:
    """Immutable result of a walk-forward cross-validation run.

    Zero folds is **not** an error condition.  When the source dataset is too
    small to produce even a single valid fold, ``folds`` is an empty tuple.
    Callers should inspect ``folds_attempted``, ``folds_skipped``, and
    ``skipped_fold_records`` to diagnose the situation.

    Attributes
    ----------
    folds:
        Retained folds, in fold-index order.  May be empty.
    skipped_fold_records:
        Records for every fold attempt that was discarded.
    config:
        The :class:`WalkForwardConfig` used.
    source_matrix_instrument_id:
        Instrument UUID of the source FeatureMatrix.
    source_matrix_total_rows:
        Total rows in the source FeatureMatrix.
    folds_attempted:
        Total fold attempts (retained + skipped).
        ``folds_attempted == len(folds) + folds_skipped``.
    folds_skipped:
        Number of fold attempts that were discarded.
        ``folds_skipped == len(skipped_fold_records)``.
    """

    folds: tuple[WalkForwardFold, ...]
    skipped_fold_records: tuple[SkippedFoldRecord, ...]
    config: WalkForwardConfig
    source_matrix_instrument_id: UUID
    source_matrix_total_rows: int
    folds_attempted: int
    folds_skipped: int

    def __post_init__(self) -> None:
        if not isinstance(self.config, WalkForwardConfig):
            raise TypeError(
                f"WalkForwardResult.config must be a WalkForwardConfig, "
                f"got {type(self.config).__name__}"
            )
        if not isinstance(self.source_matrix_instrument_id, UUID):
            raise TypeError(
                f"WalkForwardResult.source_matrix_instrument_id must be a UUID, "
                f"got {type(self.source_matrix_instrument_id).__name__}"
            )

        # Normalize to tuples
        object.__setattr__(self, "folds", tuple(self.folds))
        object.__setattr__(self, "skipped_fold_records", tuple(self.skipped_fold_records))

        # Audit integer fields
        for attr_name in ("source_matrix_total_rows", "folds_attempted", "folds_skipped"):
            val = getattr(self, attr_name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(
                    f"WalkForwardResult.{attr_name} must be an int, got {type(val).__name__}"
                )
            if val < 0:
                raise ValueError(f"WalkForwardResult.{attr_name} must be >= 0, got {val}")

        # Accounting invariants
        if self.folds_skipped != len(self.skipped_fold_records):
            raise ValueError(
                f"WalkForwardResult.folds_skipped ({self.folds_skipped}) must equal "
                f"len(skipped_fold_records) ({len(self.skipped_fold_records)})"
            )
        if self.folds_attempted != len(self.folds) + self.folds_skipped:
            raise ValueError(
                f"WalkForwardResult.folds_attempted ({self.folds_attempted}) must equal "
                f"len(folds) ({len(self.folds)}) + folds_skipped ({self.folds_skipped})"
            )
        if self.folds_attempted < len(self.folds):
            raise ValueError(
                f"WalkForwardResult.folds_attempted ({self.folds_attempted}) must be "
                f">= len(folds) ({len(self.folds)})"
            )

        # Fold index monotonicity and instrument consistency
        prev_fold_index: int | None = None
        for i, fold in enumerate(self.folds):
            if not isinstance(fold, WalkForwardFold):
                raise TypeError(
                    f"WalkForwardResult.folds[{i}] must be a WalkForwardFold, "
                    f"got {type(fold).__name__}"
                )
            if prev_fold_index is not None and fold.fold_index <= prev_fold_index:
                raise ValueError(
                    f"WalkForwardResult.folds fold_index must be strictly increasing; "
                    f"fold {i} has index {fold.fold_index} which is not > {prev_fold_index}"
                )
            if fold.source_matrix_instrument_id != self.source_matrix_instrument_id:
                raise ValueError(
                    f"WalkForwardResult.folds[{i}].source_matrix_instrument_id "
                    f"({fold.source_matrix_instrument_id}) does not match "
                    f"result instrument_id ({self.source_matrix_instrument_id})"
                )
            prev_fold_index = fold.fold_index

    @property
    def folds_generated(self) -> int:
        """Number of retained folds (alias for ``len(folds)``)."""
        return len(self.folds)
