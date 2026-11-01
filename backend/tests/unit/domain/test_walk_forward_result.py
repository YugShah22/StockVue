"""Unit tests for Phase 5.5.3 WalkForwardResult and SkippedFoldRecord domain models."""

from datetime import date
from decimal import Decimal
from uuid import UUID, uuid4

import pytest

from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary, WalkForwardFold
from app.domain.prediction.walk_forward_result import SkippedFoldRecord, WalkForwardResult

_INST_ID = UUID("00000000-0000-0000-0000-000000000001")


def _make_feature_def(name: str = "feat_1") -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=FeatureCategory.TECHNICAL,
        description="Feature",
        parameters={},
    )


def _make_dummy_fold(fold_index: int, inst_id: UUID = _INST_ID) -> WalkForwardFold:
    cfg = WalkForwardConfig(
        window_mode="expanding",
        train_window_size=2,
        val_window_size=1,
        test_window_size=1,
        step_size=1,
    )
    # Give unique observation dates per fold to maintain validity
    base_day = fold_index * 10 + 1
    train = (
        DatasetRow(
            inst_id,
            date(2026, 1, base_day),
            date(2026, 1, base_day + 1),
            (Decimal("1"),),
            Decimal("0.1"),
        ),
        DatasetRow(
            inst_id,
            date(2026, 1, base_day + 1),
            date(2026, 1, base_day + 2),
            (Decimal("2"),),
            Decimal("0.2"),
        ),
    )
    val = (
        DatasetRow(
            inst_id,
            date(2026, 1, base_day + 2),
            date(2026, 1, base_day + 3),
            (Decimal("3"),),
            Decimal("0.3"),
        ),
    )
    test = (
        DatasetRow(
            inst_id,
            date(2026, 1, base_day + 3),
            date(2026, 1, base_day + 4),
            (Decimal("4"),),
            Decimal("0.4"),
        ),
    )
    b = WalkForwardBoundary(
        first_train_observation_date=train[0].observation_date,
        last_train_observation_date=train[-1].observation_date,
        first_val_observation_date=val[0].observation_date,
        last_val_observation_date=val[-1].observation_date,
        first_test_observation_date=test[0].observation_date,
        last_test_observation_date=test[-1].observation_date,
    )
    f_def = _make_feature_def()
    return WalkForwardFold(
        fold_index=fold_index,
        train_rows=train,
        val_rows=val,
        test_rows=test,
        val_rows_purged=0,
        val_rows_embargoed=0,
        test_rows_purged=0,
        test_rows_embargoed=0,
        boundary=b,
        config=cfg,
        source_matrix_instrument_id=inst_id,
        source_matrix_total_rows=100,
        train_window_start_index=0,
        train_window_end_index=2,
        val_window_start_index=2,
        val_window_end_index=3,
        test_window_start_index=3,
        test_window_end_index=4,
        feature_names=("feat_1",),
        feature_definitions=(f_def,),
    )


class TestWalkForwardResult:
    def test_valid_result_with_multiple_folds(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=2,
            val_window_size=1,
            test_window_size=1,
            step_size=1,
        )
        fold0 = _make_dummy_fold(0)
        fold1 = _make_dummy_fold(1)

        result = WalkForwardResult(
            folds=(fold0, fold1),
            skipped_fold_records=(),
            config=cfg,
            source_matrix_instrument_id=_INST_ID,
            source_matrix_total_rows=100,
            folds_attempted=2,
            folds_skipped=0,
        )
        assert result.folds_generated == 2
        assert len(result.folds) == 2
        assert result.folds_attempted == 2
        assert result.folds_skipped == 0
        assert len(result.skipped_fold_records) == 0

    def test_valid_zero_folds_result(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=10,
            val_window_size=5,
            test_window_size=5,
            step_size=5,
        )
        result = WalkForwardResult(
            folds=(),
            skipped_fold_records=(),
            config=cfg,
            source_matrix_instrument_id=_INST_ID,
            source_matrix_total_rows=10,
            folds_attempted=0,
            folds_skipped=0,
        )
        assert result.folds_generated == 0
        assert len(result.folds) == 0
        assert result.folds_attempted == 0
        assert result.folds_skipped == 0

    def test_valid_result_with_skipped_folds(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=2,
            val_window_size=1,
            test_window_size=1,
            step_size=1,
        )
        fold0 = _make_dummy_fold(0)
        # fold 1 skipped, fold 2 retained
        fold2 = _make_dummy_fold(2)
        skipped = (SkippedFoldRecord(1, "VAL_EMPTY_AFTER_PURGE"),)

        result = WalkForwardResult(
            folds=(fold0, fold2),
            skipped_fold_records=skipped,
            config=cfg,
            source_matrix_instrument_id=_INST_ID,
            source_matrix_total_rows=100,
            folds_attempted=3,
            folds_skipped=1,
        )
        assert result.folds_generated == 2
        assert result.folds_attempted == 3
        assert result.folds_skipped == 1
        assert result.skipped_fold_records[0].candidate_fold_index == 1
        assert result.skipped_fold_records[0].reason == "VAL_EMPTY_AFTER_PURGE"

    def test_rejects_non_monotonic_fold_indices(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=2,
            val_window_size=1,
            test_window_size=1,
            step_size=1,
        )
        fold0 = _make_dummy_fold(0)
        fold1 = _make_dummy_fold(1)

        with pytest.raises(ValueError, match="fold_index must be strictly increasing"):
            WalkForwardResult(
                folds=(fold1, fold0),  # Decreasing!
                skipped_fold_records=(),
                config=cfg,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=100,
                folds_attempted=2,
                folds_skipped=0,
            )

    def test_rejects_accounting_mismatch(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=2,
            val_window_size=1,
            test_window_size=1,
            step_size=1,
        )
        fold0 = _make_dummy_fold(0)

        # folds_skipped != len(skipped_fold_records)
        with pytest.raises(
            ValueError, match="folds_skipped .* must equal len\\(skipped_fold_records\\)"
        ):
            WalkForwardResult(
                folds=(fold0,),
                skipped_fold_records=(),
                config=cfg,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=100,
                folds_attempted=2,
                folds_skipped=1,  # Mismatch!
            )

        # folds_attempted != len(folds) + folds_skipped
        with pytest.raises(ValueError, match="folds_attempted .* must equal"):
            WalkForwardResult(
                folds=(fold0,),
                skipped_fold_records=(),
                config=cfg,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=100,
                folds_attempted=5,  # Mismatch!
                folds_skipped=0,
            )

    def test_rejects_mixed_instrument_id(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=2,
            val_window_size=1,
            test_window_size=1,
            step_size=1,
        )
        other_inst = uuid4()
        fold0 = _make_dummy_fold(0, inst_id=other_inst)

        with pytest.raises(ValueError, match="does not match result instrument_id"):
            WalkForwardResult(
                folds=(fold0,),
                skipped_fold_records=(),
                config=cfg,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=100,
                folds_attempted=1,
                folds_skipped=0,
            )
