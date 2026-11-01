"""Unit and integration tests for Phase 5.5.3 walk_forward_adapter.py."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import numpy as np
import pytest

from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow, FeatureMatrix
from app.domain.prediction.split_result import SplitResult
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary, WalkForwardFold
from app.services.prediction.dataset_builder import generate_feature_name
from app.services.prediction.walk_forward_adapter import (
    FoldPreprocessedSplit,
    _build_synthetic_split_result,
    _to_fold_numpy_split,
    to_fold_preprocessed_split,
)
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter

_INST_ID = UUID("22222222-2222-2222-2222-222222222222")


def _make_feature_def(name: str = "sma", window: int = 5) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=FeatureCategory.TECHNICAL,
        description="Simple Moving Average",
        parameters={"window": window},
    )


def _make_matrix_multi_features(
    n: int,
    start: date | None = None,
    horizon: int = 1,
    inst_id: UUID = _INST_ID,
) -> FeatureMatrix:
    d0 = start or date(2026, 1, 1)
    f_def1 = _make_feature_def("sma", 5)
    f_def2 = _make_feature_def("rsi", 14)
    f_name1 = generate_feature_name(f_def1)
    f_name2 = generate_feature_name(f_def2)

    rows = []
    for i in range(n):
        obs = d0 + timedelta(days=i)
        real = obs + timedelta(days=horizon)
        # Non-trivial distinct feature values for checking mean/std
        feat1 = Decimal(f"{10.0 + i * 2.0}")
        feat2 = Decimal(f"{50.0 + (i % 3) * 5.0}")
        targ = Decimal(f"{-0.02 + (i % 5) * 0.01}")
        rows.append(
            DatasetRow(
                instrument_id=inst_id,
                observation_date=obs,
                realization_date=real,
                feature_values=(feat1, feat2),
                target_value=targ,
            )
        )
    return FeatureMatrix(
        instrument_id=inst_id,
        feature_names=(f_name1, f_name2),
        feature_definitions=(f_def1, f_def2),
        target_definition=TargetDefinition(name="forward_return", horizon_bars=horizon),
        rows=tuple(rows),
    )


def _make_fold_for_accounting(
    n_train: int = 6,
    n_val: int = 4,
    n_test: int = 4,
    val_purged: int = 0,
    val_embargoed: int = 0,
    test_purged: int = 0,
    test_embargoed: int = 0,
    inst_id: UUID = _INST_ID,
) -> WalkForwardFold:
    raw_val_len = n_val + val_purged + val_embargoed
    raw_test_len = n_test + test_purged + test_embargoed
    train_start = 0
    train_end = n_train
    val_start = train_end
    val_end = val_start + raw_val_len
    test_start = val_end
    test_end = test_start + raw_test_len

    cfg = WalkForwardConfig(
        window_mode="expanding",
        train_window_size=n_train,
        val_window_size=raw_val_len,
        test_window_size=raw_test_len,
        step_size=4,
        purge_overlap=(val_purged > 0 or test_purged > 0),
        embargo_bars=max(val_embargoed, test_embargoed),
    )
    f_def1 = _make_feature_def("sma", 5)
    f_def2 = _make_feature_def("rsi", 14)
    f_names = (generate_feature_name(f_def1), generate_feature_name(f_def2))

    train_rows = tuple(
        DatasetRow(
            instrument_id=inst_id,
            observation_date=date(2026, 1, 1) + timedelta(days=i),
            realization_date=date(2026, 1, 2) + timedelta(days=i),
            feature_values=(Decimal(f"{i + 1}.0"), Decimal("50.0")),
            target_value=Decimal("0.01"),
        )
        for i in range(n_train)
    )

    val_start_day = n_train + 10 + val_purged + val_embargoed
    val_rows = tuple(
        DatasetRow(
            instrument_id=inst_id,
            observation_date=date(2026, 1, 1) + timedelta(days=val_start_day + i),
            realization_date=date(2026, 1, 2) + timedelta(days=val_start_day + i),
            feature_values=(Decimal(f"{i + 10}.0"), Decimal("55.0")),
            target_value=Decimal("0.02"),
        )
        for i in range(n_val)
    )

    test_start_day = val_start_day + n_val + 10 + test_purged + test_embargoed
    test_rows = tuple(
        DatasetRow(
            instrument_id=inst_id,
            observation_date=date(2026, 1, 1) + timedelta(days=test_start_day + i),
            realization_date=date(2026, 1, 2) + timedelta(days=test_start_day + i),
            feature_values=(Decimal(f"{i + 20}.0"), Decimal("60.0")),
            target_value=Decimal("0.03"),
        )
        for i in range(n_test)
    )

    boundary = WalkForwardBoundary(
        first_train_observation_date=train_rows[0].observation_date,
        last_train_observation_date=train_rows[-1].observation_date,
        first_val_observation_date=val_rows[0].observation_date,
        last_val_observation_date=val_rows[-1].observation_date,
        first_test_observation_date=test_rows[0].observation_date,
        last_test_observation_date=test_rows[-1].observation_date,
    )

    return WalkForwardFold(
        fold_index=0,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        val_rows_purged=val_purged,
        val_rows_embargoed=val_embargoed,
        test_rows_purged=test_purged,
        test_rows_embargoed=test_embargoed,
        boundary=boundary,
        config=cfg,
        source_matrix_instrument_id=inst_id,
        source_matrix_total_rows=test_end + 10,
        train_window_start_index=train_start,
        train_window_end_index=train_end,
        val_window_start_index=val_start,
        val_window_end_index=val_end,
        test_window_start_index=test_start,
        test_window_end_index=test_end,
        feature_names=f_names,
        feature_definitions=(f_def1, f_def2),
    )


def _assert_split_result_accounting(sr: SplitResult, fold: WalkForwardFold) -> None:
    assert sr.train_rows == fold.train_rows
    assert sr.val_rows == fold.val_rows
    assert sr.test_rows == fold.test_rows
    assert sr.train_size == len(fold.train_rows)
    assert sr.val_size == len(fold.val_rows)
    assert sr.test_size == len(fold.test_rows)
    assert sr.retained_rows == len(fold.train_rows) + len(fold.val_rows) + len(fold.test_rows)
    assert sr.val_rows_purged == fold.val_rows_purged
    assert sr.val_rows_embargoed == fold.val_rows_embargoed
    assert sr.test_rows_purged == fold.test_rows_purged
    assert sr.test_rows_embargoed == fold.test_rows_embargoed
    assert sr.total_removed_rows == (
        fold.val_rows_purged
        + fold.val_rows_embargoed
        + fold.test_rows_purged
        + fold.test_rows_embargoed
    )
    # The fundamental domain invariant:
    assert sr.retained_rows + sr.total_removed_rows == sr.total_rows
    # Fraction sum tolerance:
    frac_sum = sr.config.train_fraction + sr.config.val_fraction + sr.config.test_fraction
    assert abs(frac_sum - 1.0) < 1e-9
    # Boundary integrity:
    assert sr.boundary.last_train_observation_date == fold.train_rows[-1].observation_date
    assert sr.boundary.first_val_observation_date == fold.val_rows[0].observation_date
    assert sr.boundary.last_val_observation_date == fold.val_rows[-1].observation_date
    assert sr.boundary.first_test_observation_date == fold.test_rows[0].observation_date


class TestSyntheticSplitResultAccounting:
    def test_accounting_no_removals(self) -> None:
        fold = _make_fold_for_accounting(
            val_purged=0, val_embargoed=0, test_purged=0, test_embargoed=0
        )
        sr = _build_synthetic_split_result(fold)
        _assert_split_result_accounting(sr, fold)
        assert sr.total_removed_rows == 0
        assert sr.retained_rows == sr.total_rows

    def test_accounting_val_purge_only(self) -> None:
        fold = _make_fold_for_accounting(
            val_purged=3, val_embargoed=0, test_purged=0, test_embargoed=0
        )
        sr = _build_synthetic_split_result(fold)
        _assert_split_result_accounting(sr, fold)
        assert sr.val_rows_purged == 3
        assert sr.total_removed_rows == 3

    def test_accounting_val_embargo_only(self) -> None:
        fold = _make_fold_for_accounting(
            val_purged=0, val_embargoed=2, test_purged=0, test_embargoed=0
        )
        sr = _build_synthetic_split_result(fold)
        _assert_split_result_accounting(sr, fold)
        assert sr.val_rows_embargoed == 2
        assert sr.total_removed_rows == 2

    def test_accounting_test_purge_only(self) -> None:
        fold = _make_fold_for_accounting(
            val_purged=0, val_embargoed=0, test_purged=2, test_embargoed=0
        )
        sr = _build_synthetic_split_result(fold)
        _assert_split_result_accounting(sr, fold)
        assert sr.test_rows_purged == 2
        assert sr.total_removed_rows == 2

    def test_accounting_test_embargo_only(self) -> None:
        fold = _make_fold_for_accounting(
            val_purged=0, val_embargoed=0, test_purged=0, test_embargoed=2
        )
        sr = _build_synthetic_split_result(fold)
        _assert_split_result_accounting(sr, fold)
        assert sr.test_rows_embargoed == 2
        assert sr.total_removed_rows == 2

    def test_accounting_multiple_removal_categories(self) -> None:
        fold = _make_fold_for_accounting(
            val_purged=2, val_embargoed=1, test_purged=3, test_embargoed=2
        )
        sr = _build_synthetic_split_result(fold)
        _assert_split_result_accounting(sr, fold)
        assert sr.val_rows_purged == 2
        assert sr.val_rows_embargoed == 1
        assert sr.test_rows_purged == 3
        assert sr.test_rows_embargoed == 2
        assert sr.total_removed_rows == 8

    def test_accounting_end_to_end_from_splitter(self) -> None:
        matrix = _make_matrix_multi_features(35, horizon=3)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=10,
            val_window_size=6,
            test_window_size=5,
            step_size=4,
            purge_overlap=True,
            embargo_bars=2,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert len(result.folds) >= 2
        for fold in result.folds:
            sr = _build_synthetic_split_result(fold)
            _assert_split_result_accounting(sr, fold)


class TestToFoldNumpySplit:
    def test_converts_fold_to_valid_numpy_split(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
            embargo_bars=0,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        split = _to_fold_numpy_split(fold0, matrix)
        assert split.X_train.shape == (8, 2)
        assert split.y_train.shape == (8,)
        assert split.X_val.shape == (4, 2)
        assert split.y_val.shape == (4,)
        assert split.X_test.shape == (4, 2)
        assert split.y_test.shape == (4,)
        assert not split.X_train.flags.writeable
        assert not split.y_train.flags.writeable
        assert split.feature_names == matrix.feature_names


class TestSourceProvenanceRejection:
    def test_rejects_matrix_instrument_id_mismatch(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        other_matrix = _make_matrix_multi_features(20, horizon=1, inst_id=uuid4())
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        with pytest.raises(ValueError, match="does not match fold.source_matrix_instrument_id"):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_matrix_row_count_mismatch(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        other_matrix = _make_matrix_multi_features(24, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        with pytest.raises(
            ValueError,
            match="matrix row count .* does not match fold.source_matrix_total_rows",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_matrix_feature_names_mismatch(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=("feat_different_1", "feat_different_2"),
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=matrix.rows,
        )
        with pytest.raises(
            ValueError,
            match="matrix.feature_names .* does not match fold.feature_names",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_matrix_feature_definitions_mismatch(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        other_defs = (_make_feature_def("sma", 10), matrix.feature_definitions[1])
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=matrix.feature_names,
            feature_definitions=other_defs,
            target_definition=matrix.target_definition,
            rows=matrix.rows,
        )
        with pytest.raises(
            ValueError,
            match="matrix.feature_definitions does not match fold.feature_definitions",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_feature_name_generator_inconsistency(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        # Feature matrix has name not matching generator
        bad_names = ("custom_name_1", matrix.feature_names[1])
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=bad_names,
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=matrix.rows,
        )
        # Update fold.feature_names to match so it gets past the fold.feature_names check
        object.__setattr__(fold0, "feature_names", bad_names)
        with pytest.raises(ValueError, match="does not match expected generated name"):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_modified_train_feature_values(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        modified_rows = list(matrix.rows)
        r0 = modified_rows[0]
        modified_rows[0] = DatasetRow(
            instrument_id=r0.instrument_id,
            observation_date=r0.observation_date,
            realization_date=r0.realization_date,
            feature_values=(Decimal("9999.0"), r0.feature_values[1]),
            target_value=r0.target_value,
        )
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=matrix.feature_names,
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=tuple(modified_rows),
        )
        with pytest.raises(
            ValueError,
            match="fold.train_rows does not match source matrix rows at training window",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_modified_train_target_value(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        modified_rows = list(matrix.rows)
        r0 = modified_rows[0]
        modified_rows[0] = DatasetRow(
            instrument_id=r0.instrument_id,
            observation_date=r0.observation_date,
            realization_date=r0.realization_date,
            feature_values=r0.feature_values,
            target_value=Decimal("0.999"),
        )
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=matrix.feature_names,
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=tuple(modified_rows),
        )
        with pytest.raises(
            ValueError,
            match="fold.train_rows does not match source matrix rows at training window",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_modified_train_observation_date(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        modified_rows = list(matrix.rows)
        r0 = modified_rows[0]
        modified_rows[0] = DatasetRow(
            instrument_id=r0.instrument_id,
            observation_date=r0.observation_date - timedelta(days=1),
            realization_date=r0.realization_date,
            feature_values=r0.feature_values,
            target_value=r0.target_value,
        )
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=matrix.feature_names,
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=tuple(modified_rows),
        )
        with pytest.raises(
            ValueError,
            match="fold.train_rows does not match source matrix rows at training window",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_modified_val_row(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        modified_rows = list(matrix.rows)
        r8 = modified_rows[8]
        modified_rows[8] = DatasetRow(
            instrument_id=r8.instrument_id,
            observation_date=r8.observation_date,
            realization_date=r8.realization_date,
            feature_values=(Decimal("9999.0"), r8.feature_values[1]),
            target_value=r8.target_value,
        )
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=matrix.feature_names,
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=tuple(modified_rows),
        )
        with pytest.raises(
            ValueError,
            match="fold.val_rows does not match source matrix rows at validation window",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_rejects_modified_test_row(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        modified_rows = list(matrix.rows)
        r12 = modified_rows[12]
        modified_rows[12] = DatasetRow(
            instrument_id=r12.instrument_id,
            observation_date=r12.observation_date,
            realization_date=r12.realization_date,
            feature_values=(Decimal("9999.0"), r12.feature_values[1]),
            target_value=r12.target_value,
        )
        other_matrix = FeatureMatrix(
            instrument_id=matrix.instrument_id,
            feature_names=matrix.feature_names,
            feature_definitions=matrix.feature_definitions,
            target_definition=matrix.target_definition,
            rows=tuple(modified_rows),
        )
        with pytest.raises(
            ValueError,
            match="fold.test_rows does not match source matrix rows at test window",
        ):
            _to_fold_numpy_split(fold0, other_matrix)

    def test_to_fold_preprocessed_split_delegates_provenance_validation(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fold0 = result.folds[0]

        other_matrix = _make_matrix_multi_features(20, horizon=1, inst_id=uuid4())
        with pytest.raises(ValueError, match="does not match fold.source_matrix_instrument_id"):
            to_fold_preprocessed_split(fold0, other_matrix)


class TestToFoldPreprocessedSplit:
    def test_independent_scalers_per_fold(self) -> None:
        # Expanding window has different training rows between fold 0 and fold 1
        matrix = _make_matrix_multi_features(24, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        assert len(result.folds) >= 2

        fps0 = to_fold_preprocessed_split(result.folds[0], matrix)
        fps1 = to_fold_preprocessed_split(result.folds[1], matrix)

        # Separate scaler instances
        assert fps0.scaler is not fps1.scaler

        # Scalers have different training sample counts (expanding window: 8 vs 12)
        assert fps0.scaler.n_samples_seen == 8
        assert fps1.scaler.n_samples_seen == 12

        # Scalers have different learned means
        assert not np.allclose(fps0.scaler.means, fps1.scaler.means)

    def test_training_only_standardization_and_target_preservation(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fps = to_fold_preprocessed_split(result.folds[0], matrix)

        # X_train must be centered at 0.0 with unit variance (if non-zero variance)
        train_means = np.mean(fps.preprocessed_split.X_train, axis=0)
        assert np.allclose(train_means, 0.0, atol=1e-12)

        # X_val must NOT be zero-centered, because it uses X_train's parameters!
        val_means = np.mean(fps.preprocessed_split.X_val, axis=0)
        assert not np.allclose(val_means, 0.0, atol=1e-6)

        # Targets are unscaled and byte-identical
        assert np.array_equal(fps.preprocessed_split.y_train, fps.numpy_split.y_train)
        assert np.array_equal(fps.preprocessed_split.y_val, fps.numpy_split.y_val)
        assert np.array_equal(fps.preprocessed_split.y_test, fps.numpy_split.y_test)

    def test_schema_consistency(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fps = to_fold_preprocessed_split(result.folds[0], matrix)

        assert fps.scaler.feature_names == matrix.feature_names
        assert fps.scaler.feature_definitions == matrix.feature_definitions
        assert fps.preprocessed_split.feature_names == matrix.feature_names


class TestFoldPreprocessedSplitContractValidation:
    def test_rejects_source_split_mismatch(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fps0 = to_fold_preprocessed_split(result.folds[0], matrix)
        fps1 = to_fold_preprocessed_split(result.folds[1], matrix)

        # Mismatch source_split
        with pytest.raises(ValueError, match="must be the same object as numpy_split"):
            FoldPreprocessedSplit(
                fold_index=0,
                numpy_split=fps0.numpy_split,
                preprocessed_split=fps1.preprocessed_split,  # from fps1!
                scaler=fps0.scaler,
                source_fold=result.folds[0],
            )

    def test_rejects_fold_index_mismatch(self) -> None:
        matrix = _make_matrix_multi_features(20, horizon=1)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=8,
            val_window_size=4,
            test_window_size=4,
            step_size=4,
            purge_overlap=False,
        )
        result = WalkForwardSplitter().split(matrix, cfg)
        fps0 = to_fold_preprocessed_split(result.folds[0], matrix)

        with pytest.raises(ValueError, match="must equal source_fold.fold_index"):
            FoldPreprocessedSplit(
                fold_index=99,  # Mismatch with fold_index=0
                numpy_split=fps0.numpy_split,
                preprocessed_split=fps0.preprocessed_split,
                scaler=fps0.scaler,
                source_fold=result.folds[0],
            )


class TestWalkForwardIntegration:
    def test_end_to_end_walk_forward_pipeline(self) -> None:
        # 30 bars, 2 features, forward return horizon=2
        # W_tr=10, W_v=4, W_te=4, S=3, purge=True, embargo=1
        matrix = _make_matrix_multi_features(30, horizon=2)
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=10,
            val_window_size=4,
            test_window_size=4,
            step_size=3,
            purge_overlap=True,
            embargo_bars=1,
        )

        splitter = WalkForwardSplitter()
        result = splitter.split(matrix, cfg)

        assert result.folds_generated > 0
        assert result.folds_attempted == len(result.folds) + result.folds_skipped

        preprocessed_folds: list[FoldPreprocessedSplit] = []
        for fold in result.folds:
            fps = to_fold_preprocessed_split(fold, matrix)
            preprocessed_folds.append(fps)

            # Assert fold index matches
            assert fps.fold_index == fold.fold_index

            # Assert training standardized correctly
            assert np.allclose(np.mean(fps.preprocessed_split.X_train, axis=0), 0.0, atol=1e-12)

            # Assert sample count
            assert fps.scaler.n_samples_seen == len(fold.train_rows)

            # Assert immutability / read-only
            assert not fps.preprocessed_split.X_train.flags.writeable
            assert not fps.preprocessed_split.X_val.flags.writeable
            assert not fps.preprocessed_split.X_test.flags.writeable

        # Compare scalers across folds — each fold has an independent fitted scaler
        for i in range(len(preprocessed_folds) - 1):
            assert preprocessed_folds[i].scaler is not preprocessed_folds[i + 1].scaler
            assert (
                preprocessed_folds[i].scaler.n_samples_seen
                < preprocessed_folds[i + 1].scaler.n_samples_seen
            )
