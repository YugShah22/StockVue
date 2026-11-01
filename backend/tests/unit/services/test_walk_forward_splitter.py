"""Unit tests for Phase 5.5.3 WalkForwardSplitter service."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from uuid import UUID

import pytest

from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow, FeatureMatrix
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.dataset_builder import generate_feature_name
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter

_INST_ID = UUID("11111111-1111-1111-1111-111111111111")
_HORIZON = 1


def _make_feature_def(name: str = "sma", window: int = 5) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=FeatureCategory.TECHNICAL,
        description="Simple Moving Average",
        parameters={"window": window},
    )


def _make_matrix(
    n: int,
    start: date | None = None,
    horizon: int = _HORIZON,
    inst_id: UUID = _INST_ID,
) -> FeatureMatrix:
    d0 = start or date(2026, 1, 1)
    rows = []
    for i in range(n):
        obs = d0 + timedelta(days=i)
        real = obs + timedelta(days=horizon)
        rows.append(
            DatasetRow(
                instrument_id=inst_id,
                observation_date=obs,
                realization_date=real,
                feature_values=(Decimal(f"{i + 1}.0"),),
                target_value=Decimal("0.05"),
            )
        )
    f_def = _make_feature_def()
    f_name = generate_feature_name(f_def)
    return FeatureMatrix(
        instrument_id=inst_id,
        feature_names=(f_name,),
        feature_definitions=(f_def,),
        target_definition=TargetDefinition(name="forward_return", horizon_bars=horizon),
        rows=tuple(rows),
    )


class TestWalkForwardSplitterExpandingWindow:
    def test_expanding_window_boundaries_no_purge(self) -> None:
        # N=20, W_tr=8, W_v=4, W_te=4, S=4
        # Fold 0: train=0:8, val=8:12, test=12:16
        # Fold 1: train=0:12, val=12:16, test=16:20
        # Fold 2 would need test_end=24 > 20 -> stops at 2 folds
        matrix = _make_matrix(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
            embargo_bars=0,
        )
        splitter = WalkForwardSplitter()
        result = splitter.split(matrix, cfg)

        assert result.folds_generated == 2
        assert result.folds_attempted == 2
        assert result.folds_skipped == 0

        # Fold 0
        f0 = result.folds[0]
        assert f0.fold_index == 0
        assert len(f0.train_rows) == 8
        assert len(f0.val_rows) == 4
        assert len(f0.test_rows) == 4
        assert f0.train_rows == matrix.rows[0:8]
        assert f0.val_rows == matrix.rows[8:12]
        assert f0.test_rows == matrix.rows[12:16]
        assert f0.train_window_start_index == 0
        assert f0.train_window_end_index == 8
        assert f0.test_window_start_index == 12
        assert f0.test_window_end_index == 16

        # Fold 1
        f1 = result.folds[1]
        assert f1.fold_index == 1
        assert len(f1.train_rows) == 12
        assert len(f1.val_rows) == 4
        assert len(f1.test_rows) == 4
        assert f1.train_rows == matrix.rows[0:12]
        assert f1.val_rows == matrix.rows[12:16]
        assert f1.test_rows == matrix.rows[16:20]
        assert f1.train_window_start_index == 0
        assert f1.train_window_end_index == 12
        assert f1.test_window_start_index == 16
        assert f1.test_window_end_index == 20


class TestWalkForwardSplitterRollingWindow:
    def test_rolling_window_boundaries_no_purge(self) -> None:
        # N=20, W_tr=8, W_v=4, W_te=4, S=4
        # Fold 0: train=0:8, val=8:12, test=12:16
        # Fold 1: train=4:12, val=12:16, test=16:20
        matrix = _make_matrix(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
            embargo_bars=0,
        )
        splitter = WalkForwardSplitter()
        result = splitter.split(matrix, cfg)

        assert result.folds_generated == 2
        f0 = result.folds[0]
        assert f0.train_rows == matrix.rows[0:8]
        assert f0.val_rows == matrix.rows[8:12]
        assert f0.test_rows == matrix.rows[12:16]

        f1 = result.folds[1]
        assert f1.train_rows == matrix.rows[4:12]
        assert f1.val_rows == matrix.rows[12:16]
        assert f1.test_rows == matrix.rows[16:20]
        assert f1.train_window_start_index == 4
        assert f1.train_window_end_index == 12


class TestWalkForwardSplitterStepSizeAndTermination:
    def test_step_size_1_generates_maximum_folds(self) -> None:
        # N=10, W_tr=4, W_v=2, W_te=2, S=1
        # test_end for k:
        # k=0: 4 + 2 + 2 = 8 <= 10
        # k=1: 5 + 2 + 2 = 9 <= 10
        # k=2: 6 + 2 + 2 = 10 <= 10
        # k=3: 7 + 2 + 2 = 11 > 10 -> stop
        matrix = _make_matrix(10)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=4,
            val_window_size=2,
            test_window_size=2,
            step_size=1,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated == 3
        assert [f.fold_index for f in result.folds] == [0, 1, 2]

    def test_step_size_equal_to_test_window_gives_non_overlapping_test_windows(self) -> None:
        matrix = _make_matrix(20)
        cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=6,
            val_window_size=3,
            test_window_size=3,
            step_size=3,  # S == W_te
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        # Test windows should not overlap:
        for i in range(len(result.folds) - 1):
            assert (
                result.folds[i].test_window_end_index <= result.folds[i + 1].test_window_start_index
            )

    def test_insufficient_data_for_first_fold_returns_zero_folds(self) -> None:
        # N=10, but first fold needs 6+3+3 = 12 > 10
        matrix = _make_matrix(10)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=3,
            test_window_size=3,
            step_size=2,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated == 0
        assert result.folds_attempted == 0
        assert result.folds_skipped == 0
        assert len(result.skipped_fold_records) == 0

    def test_exact_dataset_size_for_single_fold(self) -> None:
        # N=10, W_tr=5, W_v=2, W_te=3 => sum=10. Exactly 1 fold fits.
        matrix = _make_matrix(10)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=5,
            val_window_size=2,
            test_window_size=3,
            step_size=2,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated == 1
        assert result.folds[0].fold_index == 0


class TestWalkForwardSplitterPurgeAndEmbargo:
    def test_purge_and_embargo_counts_and_boundaries(self) -> None:
        # Horizon=3.
        # Observation dates: day 1, 2, ..., 20.
        # Row obs=day i has real=day i+3.
        # W_tr=6 (days 1..6). max_train_realization = day 6+3 = day 9.
        # Val segment: days 7, 8, 9, 10, 11 (5 rows).
        # Purge condition: obs < max_train_realization (9).
        # Day 7 < 9 (purged).
        # Day 8 < 9 (purged).
        # Day 9 == 9 -> NOT PURGED (equality is not an overlap).
        # Day 10 >= 9 -> kept.
        # Day 11 >= 9 -> kept.
        # So val_rows_purged = 2.
        # Embargo_bars = 1: removes next 1 row (day 9).
        # Retained val rows: days 10, 11 (2 rows).
        matrix = _make_matrix(20, horizon=3)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=5,
            test_window_size=5,
            step_size=5,
            purge_overlap=True,
            embargo_bars=1,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated >= 1
        f0 = result.folds[0]
        assert f0.val_rows_purged == 2
        assert f0.val_rows_embargoed == 1
        assert len(f0.val_rows) == 2
        assert f0.val_rows[0].observation_date == date(2026, 1, 10)
        assert f0.val_rows[1].observation_date == date(2026, 1, 11)

    def test_purge_boundary_equality_is_not_purged(self) -> None:
        # Let's verify specifically that observation_date == max_prior_realization is kept
        matrix = _make_matrix(15, horizon=2)
        # Train: 4 rows (days 1..4), max_train_real = day 6.
        # Val raw: 4 rows (days 5, 6, 7, 8).
        # Day 5 < 6 -> purged (1 row).
        # Day 6 == 6 -> kept! (equality check).
        # Day 7, 8 -> kept.
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=4,
            val_window_size=4,
            test_window_size=4,
            step_size=5,
            purge_overlap=True,
            embargo_bars=0,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated >= 1
        f0 = result.folds[0]
        assert f0.val_rows_purged == 1
        assert f0.val_rows[0].observation_date == date(2026, 1, 6)

    def test_test_purge_uses_max_over_train_and_val(self) -> None:
        matrix = _make_matrix(25, horizon=3)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=6,
            test_window_size=6,
            step_size=6,
            purge_overlap=True,
            embargo_bars=0,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated >= 1
        f0 = result.folds[0]
        max_train_real = max(r.realization_date for r in f0.train_rows)
        max_val_real = max(r.realization_date for r in f0.val_rows)
        max_prior = max(max_train_real, max_val_real)

        # Retained test rows must all have observation_date >= max_prior
        for r in f0.test_rows:
            assert r.observation_date >= max_prior


class TestWalkForwardSplitterFoldSkipping:
    def test_insufficient_train_samples_records_skipped_fold(self) -> None:
        matrix = _make_matrix(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            min_train_samples=8,
        )
        # Bypass config post_init to simulate higher min_train_samples requirement
        object.__setattr__(cfg, "min_train_samples", 10)
        result = WalkForwardSplitter().split(matrix, cfg)
        # Fold 0 has train_size=8 < 10 -> skipped with INSUFFICIENT_TRAIN_SAMPLES
        # Fold 1 has train_size=12 >= 10 -> retained
        assert result.folds_skipped >= 1
        assert result.skipped_fold_records[0].candidate_fold_index == 0
        assert result.skipped_fold_records[0].reason == "INSUFFICIENT_TRAIN_SAMPLES"
        assert result.folds_generated == 1
        assert result.folds[0].fold_index == 1

    def test_val_empty_after_purge_records_skipped_fold(self) -> None:
        # Horizon=5. Train: 5 rows (days 1..5). Max real = day 10.
        # Val: 3 rows (days 6, 7, 8). All obs < 10 -> ALL PURGED!
        # Result: val becomes empty -> skipped with reason VAL_EMPTY_AFTER_PURGE.
        matrix = _make_matrix(25, horizon=5)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=5,
            val_window_size=3,
            test_window_size=4,
            step_size=3,
            purge_overlap=True,
            embargo_bars=0,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_skipped >= 1
        skip0 = result.skipped_fold_records[0]
        assert skip0.candidate_fold_index == 0
        assert skip0.reason == "VAL_EMPTY_AFTER_PURGE"

    def test_val_empty_after_embargo_records_skipped_fold(self) -> None:
        matrix = _make_matrix(25, horizon=1)
        # Val has 4 rows, embargo_bars = 4, purge_overlap=False.
        # Purge removes 0 rows; embargo removes all 4 rows.
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
            embargo_bars=4,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_skipped >= 1
        skip0 = result.skipped_fold_records[0]
        assert skip0.candidate_fold_index == 0
        assert skip0.reason == "VAL_EMPTY_AFTER_EMBARGO"

    def test_test_empty_after_purge_records_skipped_fold(self) -> None:
        # Horizon=4.
        # Train: 4 rows (days 1..4), max real = day 8.
        # Val: 6 rows (days 5..10). Days 5..7 purged (<8), days 8..10 kept (3 rows retained).
        # Max val realization = day 10 + 4 = day 14.
        # Test: 3 rows (days 11, 12, 13). All obs < 14 -> ALL PURGED!
        matrix = _make_matrix(25, horizon=4)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=4,
            val_window_size=6,
            test_window_size=3,
            step_size=3,
            purge_overlap=True,
            embargo_bars=0,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_skipped >= 1
        skip0 = result.skipped_fold_records[0]
        assert skip0.candidate_fold_index == 0
        assert skip0.reason == "TEST_EMPTY_AFTER_PURGE"

    def test_test_empty_after_embargo_records_skipped_fold(self) -> None:
        # Val has 6 rows with embargo=3 -> 3 rows retained (val NOT empty).
        # Test has 2 rows with embargo=3 -> all 2 rows embargoed (test EMPTY).
        matrix = _make_matrix(25, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=6,
            test_window_size=2,
            step_size=2,
            purge_overlap=False,
            embargo_bars=3,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_skipped >= 1
        skip0 = result.skipped_fold_records[0]
        assert skip0.candidate_fold_index == 0
        assert skip0.reason == "TEST_EMPTY_AFTER_EMBARGO"

    def test_folds_accounting_invariant_holds_when_folds_skipped(self) -> None:
        matrix = _make_matrix(25, horizon=4)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=4,
            test_window_size=4,
            step_size=3,
            purge_overlap=True,
            embargo_bars=1,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_attempted == len(result.folds) + result.folds_skipped
        assert result.folds_skipped == len(result.skipped_fold_records)


class TestWalkForwardSplitterLeakageAndInvariants:
    def test_disjoint_partitions_and_no_future_leakage(self) -> None:
        matrix = _make_matrix(30, horizon=2)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=3,
            purge_overlap=True,
            embargo_bars=1,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert result.folds_generated > 0

        for fold in result.folds:
            train_dates = {r.observation_date for r in fold.train_rows}
            val_dates = {r.observation_date for r in fold.val_rows}
            test_dates = {r.observation_date for r in fold.test_rows}

            # Mutually disjoint
            assert train_dates.isdisjoint(val_dates)
            assert train_dates.isdisjoint(test_dates)
            assert val_dates.isdisjoint(test_dates)

            # Chronological progression
            assert max(train_dates) < min(val_dates)
            assert max(val_dates) < min(test_dates)

    def test_deterministic_output(self) -> None:
        matrix = _make_matrix(25, horizon=2)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=6,
            val_window_size=4,
            test_window_size=4,
            step_size=2,
            purge_overlap=True,
            embargo_bars=1,
        )
        splitter = WalkForwardSplitter()
        res1 = splitter.split(matrix, cfg)
        res2 = splitter.split(matrix, cfg)
        assert res1 == res2

    def test_rejects_invalid_types(self) -> None:
        splitter = WalkForwardSplitter()
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=5,
            val_window_size=2,
            test_window_size=2,
            step_size=2,
        )
        with pytest.raises(TypeError, match="config must be a WalkForwardConfig"):
            splitter.split(_make_matrix(10), "bad_config")  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="expects a FeatureMatrix"):
            splitter.split("not_a_matrix", cfg)  # type: ignore[arg-type]
