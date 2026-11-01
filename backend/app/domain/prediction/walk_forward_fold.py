"""Walk-forward fold and boundary domain models for Phase 5.5.3."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from uuid import UUID

from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.walk_forward_config import WalkForwardConfig


@dataclass(frozen=True)
class WalkForwardBoundary:
    """Date metadata for a single walk-forward fold.

    All fields are required; ``None`` is not permitted.  A fold is only created
    when all three partitions contain at least one row after purge and embargo.

    Attributes
    ----------
    first_train_observation_date:
        ``observation_date`` of the first row in the training partition.
    last_train_observation_date:
        ``observation_date`` of the last row in the training partition.
    first_val_observation_date:
        ``observation_date`` of the first retained row in the validation
        partition (after purge and embargo).
    last_val_observation_date:
        ``observation_date`` of the last retained row in the validation
        partition.
    first_test_observation_date:
        ``observation_date`` of the first retained row in the test partition
        (after purge and embargo).
    last_test_observation_date:
        ``observation_date`` of the last retained row in the test partition.
    """

    first_train_observation_date: date
    last_train_observation_date: date
    first_val_observation_date: date
    last_val_observation_date: date
    first_test_observation_date: date
    last_test_observation_date: date


@dataclass(frozen=True)
class WalkForwardFold:
    """Immutable result of a single walk-forward fold.

    Contains the three chronological data partitions (after purge and embargo)
    together with full audit metadata and window index provenance.

    This contract is **independent** of :class:`~app.domain.prediction.split_result.SplitResult`.
    ``SplitResult`` embeds a fraction-based :class:`~app.domain.prediction.split_config.SplitConfig`
    and a ``total_rows`` count that refers to the entire source matrix.  Walk-forward
    folds are defined by absolute observation counts and window index ranges, so a
    dedicated contract is cleaner and unambiguous.

    Attributes
    ----------
    fold_index:
        0-based fold *attempt* index.  When folds are skipped, gaps appear in
        the sequence of ``fold_index`` values across the folds in a
        :class:`WalkForwardResult`.
    train_rows:
        Raw training rows (purge is never applied to training).
    val_rows:
        Retained validation rows after purge and embargo.
    test_rows:
        Retained test rows after purge and embargo.
    val_rows_purged:
        Number of rows removed from the head of the raw validation segment due
        to target-interval overlap with the training segment.
    val_rows_embargoed:
        Number of rows removed from the head of the validation segment *after*
        purging to enforce the embargo period.  Never double-counted with
        ``val_rows_purged``.
    test_rows_purged:
        Number of rows removed from the head of the raw test segment due to
        target-interval overlap with the retained training and validation rows.
    test_rows_embargoed:
        Number of rows removed from the head of the test segment after purging.
    boundary:
        Chronological boundary dates for auditing.
    config:
        The :class:`WalkForwardConfig` that produced this fold.
    source_matrix_instrument_id:
        Instrument UUID of the source :class:`~app.domain.prediction.dataset.FeatureMatrix`.
    source_matrix_total_rows:
        Total number of rows in the source matrix (audit field).
    train_window_start_index:
        0-based inclusive row index in the source matrix where the raw training
        window begins.
    train_window_end_index:
        Exclusive row index where the raw training window ends.
        ``train_rows == matrix.rows[train_window_start_index:train_window_end_index]``.
    test_window_start_index:
        0-based inclusive row index in the source matrix where the raw test
        window begins (before purge/embargo).  Callers can use this with
        ``test_window_end_index`` to detect overlap between consecutive folds:
        ``overlap = max(0, fold_k.test_window_end_index - fold_k1.test_window_start_index)``.
    test_window_end_index:
        Exclusive row index where the raw test window ends (before purge/embargo).
    """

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
    source_matrix_instrument_id: UUID
    source_matrix_total_rows: int
    train_window_start_index: int
    train_window_end_index: int
    val_window_start_index: int
    val_window_end_index: int
    test_window_start_index: int
    test_window_end_index: int
    feature_names: tuple[str, ...] = ()
    feature_definitions: tuple[FeatureDefinition, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.config, WalkForwardConfig):
            raise TypeError(
                f"WalkForwardFold.config must be a WalkForwardConfig, got {type(self.config).__name__}"
            )
        if not isinstance(self.boundary, WalkForwardBoundary):
            raise TypeError(
                f"WalkForwardFold.boundary must be a WalkForwardBoundary, got {type(self.boundary).__name__}"
            )
        if not isinstance(self.source_matrix_instrument_id, UUID):
            raise TypeError(
                f"WalkForwardFold.source_matrix_instrument_id must be a UUID, "
                f"got {type(self.source_matrix_instrument_id).__name__}"
            )

        # Normalize feature schema metadata
        if not isinstance(self.feature_names, (tuple, list)):
            raise TypeError(
                f"WalkForwardFold.feature_names must be a tuple or list of str, got {type(self.feature_names).__name__}"
            )
        f_names = tuple(self.feature_names)
        for i, name in enumerate(f_names):
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"WalkForwardFold.feature_names[{i}] must be a non-empty string, got {name!r}"
                )
        if len(set(f_names)) != len(f_names):
            raise ValueError(
                f"WalkForwardFold.feature_names must be unique; found duplicates in {f_names}"
            )
        if len(f_names) == 0:
            raise ValueError("WalkForwardFold must contain at least one feature in feature_names")
        object.__setattr__(self, "feature_names", f_names)

        if not isinstance(self.feature_definitions, (tuple, list)):
            raise TypeError(
                f"WalkForwardFold.feature_definitions must be a tuple or list of FeatureDefinition, got {type(self.feature_definitions).__name__}"
            )
        f_defs = tuple(self.feature_definitions)
        for i, d in enumerate(f_defs):
            if not isinstance(d, FeatureDefinition):
                raise TypeError(
                    f"WalkForwardFold.feature_definitions[{i}] must be a FeatureDefinition, got {type(d).__name__}"
                )
        if len(f_names) != len(f_defs):
            raise ValueError(
                f"WalkForwardFold.feature_names length ({len(f_names)}) must equal "
                f"feature_definitions length ({len(f_defs)})"
            )
        object.__setattr__(self, "feature_definitions", f_defs)

        # Normalize row tuples on the frozen dataclass
        object.__setattr__(self, "train_rows", tuple(self.train_rows))
        object.__setattr__(self, "val_rows", tuple(self.val_rows))
        object.__setattr__(self, "test_rows", tuple(self.test_rows))

        # fold_index
        if isinstance(self.fold_index, bool) or not isinstance(self.fold_index, int):
            raise TypeError(
                f"WalkForwardFold.fold_index must be an int, got {type(self.fold_index).__name__}"
            )
        if self.fold_index < 0:
            raise ValueError(f"WalkForwardFold.fold_index must be >= 0, got {self.fold_index}")

        # Audit integer fields
        for attr_name in (
            "val_rows_purged",
            "val_rows_embargoed",
            "test_rows_purged",
            "test_rows_embargoed",
            "source_matrix_total_rows",
            "train_window_start_index",
            "train_window_end_index",
            "val_window_start_index",
            "val_window_end_index",
            "test_window_start_index",
            "test_window_end_index",
        ):
            val = getattr(self, attr_name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(
                    f"WalkForwardFold.{attr_name} must be an int, got {type(val).__name__}"
                )
            if val < 0:
                raise ValueError(f"WalkForwardFold.{attr_name} must be >= 0, got {val}")

        # Window index sanity and ordering
        if self.train_window_end_index <= self.train_window_start_index:
            raise ValueError(
                f"WalkForwardFold.train_window_end_index ({self.train_window_end_index}) must be "
                f"> train_window_start_index ({self.train_window_start_index})"
            )
        if self.val_window_end_index <= self.val_window_start_index:
            raise ValueError(
                f"WalkForwardFold.val_window_end_index ({self.val_window_end_index}) must be "
                f"> val_window_start_index ({self.val_window_start_index})"
            )
        if self.test_window_end_index <= self.test_window_start_index:
            raise ValueError(
                f"WalkForwardFold.test_window_end_index ({self.test_window_end_index}) must be "
                f"> test_window_start_index ({self.test_window_start_index})"
            )
        if self.val_window_start_index < self.train_window_end_index:
            raise ValueError(
                f"WalkForwardFold.val_window_start_index ({self.val_window_start_index}) must be "
                f">= train_window_end_index ({self.train_window_end_index})"
            )
        if self.test_window_start_index < self.train_window_end_index:
            raise ValueError(
                f"WalkForwardFold.test_window_start_index ({self.test_window_start_index}) must be "
                f">= train_window_end_index ({self.train_window_end_index})"
            )
        if self.test_window_start_index < self.val_window_end_index:
            raise ValueError(
                f"WalkForwardFold.test_window_start_index ({self.test_window_start_index}) must be "
                f">= val_window_end_index ({self.val_window_end_index})"
            )
        if self.test_window_end_index > self.source_matrix_total_rows:
            raise ValueError(
                f"WalkForwardFold.test_window_end_index ({self.test_window_end_index}) must be "
                f"<= source_matrix_total_rows ({self.source_matrix_total_rows})"
            )

        # Non-empty partitions
        if len(self.train_rows) == 0:
            raise ValueError("WalkForwardFold.train_rows must not be empty")
        if len(self.val_rows) == 0:
            raise ValueError("WalkForwardFold.val_rows must not be empty")
        if len(self.test_rows) == 0:
            raise ValueError("WalkForwardFold.test_rows must not be empty")

        # Minimum training samples
        if len(self.train_rows) < self.config.min_train_samples:
            raise ValueError(
                f"WalkForwardFold.train_rows length ({len(self.train_rows)}) is less than "
                f"config.min_train_samples ({self.config.min_train_samples})"
            )

        # Chronological ordering, instrument consistency, and feature width within each partition
        num_features = len(f_names)
        for partition_name, rows in (
            ("train_rows", self.train_rows),
            ("val_rows", self.val_rows),
            ("test_rows", self.test_rows),
        ):
            prev: date | None = None
            for i, row in enumerate(rows):
                if not isinstance(row, DatasetRow):
                    raise TypeError(
                        f"WalkForwardFold.{partition_name}[{i}] must be a DatasetRow, "
                        f"got {type(row).__name__}"
                    )
                if row.instrument_id != self.source_matrix_instrument_id:
                    raise ValueError(
                        f"WalkForwardFold.{partition_name}[{i}] instrument_id ({row.instrument_id}) "
                        f"does not match source_matrix_instrument_id ({self.source_matrix_instrument_id})"
                    )
                if len(row.feature_values) != num_features:
                    raise ValueError(
                        f"WalkForwardFold.{partition_name}[{i}] feature width ({len(row.feature_values)}) "
                        f"does not match feature count ({num_features})"
                    )
                if prev is not None and row.observation_date <= prev:
                    raise ValueError(
                        f"WalkForwardFold.{partition_name} is not strictly chronological: "
                        f"row {i} observation_date {row.observation_date} <= {prev}"
                    )
                prev = row.observation_date

        # Chronological ordering across partitions
        last_train_obs = self.train_rows[-1].observation_date
        first_val_obs = self.val_rows[0].observation_date
        last_val_obs = self.val_rows[-1].observation_date
        first_test_obs = self.test_rows[0].observation_date

        if last_train_obs >= first_val_obs:
            raise ValueError(
                f"WalkForwardFold: last train observation_date ({last_train_obs}) must be "
                f"< first val observation_date ({first_val_obs})"
            )
        if last_val_obs >= first_test_obs:
            raise ValueError(
                f"WalkForwardFold: last val observation_date ({last_val_obs}) must be "
                f"< first test observation_date ({first_test_obs})"
            )

        # Boundary date consistency
        b = self.boundary
        if b.first_train_observation_date != self.train_rows[0].observation_date:
            raise ValueError(
                f"WalkForwardBoundary.first_train_observation_date ({b.first_train_observation_date}) "
                f"does not match train_rows[0].observation_date ({self.train_rows[0].observation_date})"
            )
        if b.last_train_observation_date != self.train_rows[-1].observation_date:
            raise ValueError(
                f"WalkForwardBoundary.last_train_observation_date ({b.last_train_observation_date}) "
                f"does not match train_rows[-1].observation_date ({self.train_rows[-1].observation_date})"
            )
        if b.first_val_observation_date != self.val_rows[0].observation_date:
            raise ValueError(
                f"WalkForwardBoundary.first_val_observation_date ({b.first_val_observation_date}) "
                f"does not match val_rows[0].observation_date ({self.val_rows[0].observation_date})"
            )
        if b.last_val_observation_date != self.val_rows[-1].observation_date:
            raise ValueError(
                f"WalkForwardBoundary.last_val_observation_date ({b.last_val_observation_date}) "
                f"does not match val_rows[-1].observation_date ({self.val_rows[-1].observation_date})"
            )
        if b.first_test_observation_date != self.test_rows[0].observation_date:
            raise ValueError(
                f"WalkForwardBoundary.first_test_observation_date ({b.first_test_observation_date}) "
                f"does not match test_rows[0].observation_date ({self.test_rows[0].observation_date})"
            )
        if b.last_test_observation_date != self.test_rows[-1].observation_date:
            raise ValueError(
                f"WalkForwardBoundary.last_test_observation_date ({b.last_test_observation_date}) "
                f"does not match test_rows[-1].observation_date ({self.test_rows[-1].observation_date})"
            )
