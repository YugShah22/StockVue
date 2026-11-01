"""Unit and integration tests for Phase 5.5.2: Leakage-Safe Feature Standardization.

Covers:
1. Fitting: Training-only calculation, population standard deviation (ddof=0), zero-variance handling.
2. Leakage Protection: Validation/test distributions do not affect fitted parameters.
3. Transformation: Correct standardization, input array immutability, output read-only arrays.
4. Inference: Frozen parameters reused, schema verification, zero-row support.
5. Target Integrity: Targets remain completely unscaled and unmodified.
6. Container Validation: Invariant enforcement in PreprocessedSplit and PreprocessedInferenceDataset.
7. Pipeline Integration: Full end-to-end flow with DatasetBuilder, DatasetSplitter, and StandardScaler.
"""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import numpy as np
import pytest

from app.domain.entities.market_bar import MarketBar
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.inference_matrix import InferenceMatrix
from app.domain.prediction.inference_row import InferenceRow
from app.domain.prediction.split_config import SplitConfig
from app.domain.prediction.split_result import SplitBoundary, SplitResult
from app.domain.prediction.target_definition import TargetDefinition
from app.services.features.feature_calculator_registry import create_default_feature_registry
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder, generate_feature_name
from app.services.prediction.dataset_splitter import DatasetSplitter
from app.services.prediction.ml_dataset_adapter import (
    NumpyInferenceDataset,
    NumpySplit,
    to_numpy_inference,
    to_numpy_split,
)
from app.services.prediction.standard_scaler import (
    FittedStandardScaler,
    PreprocessedInferenceDataset,
    PreprocessedSplit,
    StandardScaler,
)

_INST_ID = UUID("00000000-0000-0000-0000-000000000001")


def _make_feature_def(name: str = "sma", window: int = 5) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=FeatureCategory.TECHNICAL,
        description=f"{window}-period {name}",
        parameters={"window": window},
    )


def _make_split_from_data(
    X_train: list[list[float]],
    y_train: list[float],
    X_val: list[list[float]],
    y_val: list[float],
    X_test: list[list[float]],
    y_test: list[float],
    feature_names: tuple[str, ...] | None = None,
    feature_defs: tuple[FeatureDefinition, ...] | None = None,
) -> NumpySplit:
    """Helper to build a fully validated NumpySplit from raw float data."""
    inst_id = _INST_ID
    n_features = len(X_train[0]) if X_train else 1

    if feature_defs is None:
        feature_defs = tuple(
            _make_feature_def(name=f"feat_{i}", window=i + 1) for i in range(n_features)
        )
    if feature_names is None:
        feature_names = tuple(generate_feature_name(d) for d in feature_defs)

    curr_date = date(2026, 1, 1)

    def _build_partition_rows(
        X_data: list[list[float]], y_data: list[float]
    ) -> tuple[DatasetRow, ...]:
        nonlocal curr_date
        rows = []
        for x_row, y_val in zip(X_data, y_data, strict=True):
            f_vals = tuple(Decimal(str(v)) for v in x_row)
            t_val = Decimal(str(y_val))
            obs_d = curr_date
            real_d = curr_date + timedelta(days=1)
            rows.append(DatasetRow(inst_id, obs_d, real_d, f_vals, t_val))
            curr_date += timedelta(days=1)
        return tuple(rows)

    train_rows = _build_partition_rows(X_train, y_train)
    val_rows = _build_partition_rows(X_val, y_val)
    test_rows = _build_partition_rows(X_test, y_test)

    total_rows = len(train_rows) + len(val_rows) + len(test_rows)
    cfg = SplitConfig(
        train_fraction=len(train_rows) / total_rows,
        val_fraction=len(val_rows) / total_rows,
        test_fraction=len(test_rows) / total_rows,
    )
    boundary = SplitBoundary(
        last_train_observation_date=train_rows[-1].observation_date,
        first_val_observation_date=val_rows[0].observation_date,
        last_val_observation_date=val_rows[-1].observation_date,
        first_test_observation_date=test_rows[0].observation_date,
    )
    split_res = SplitResult(
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        config=cfg,
        boundary=boundary,
        val_rows_purged=0,
        val_rows_embargoed=0,
        test_rows_purged=0,
        test_rows_embargoed=0,
        total_rows=total_rows,
    )

    def _to_arr_2d(data: list[list[float]]) -> np.ndarray:
        a = np.array(data, dtype=np.float64, order="C")
        a.flags.writeable = False
        return a

    def _to_arr_1d(data: list[float]) -> np.ndarray:
        a = np.array(data, dtype=np.float64, order="C")
        a.flags.writeable = False
        return a

    return NumpySplit(
        X_train=_to_arr_2d(X_train),
        y_train=_to_arr_1d(y_train),
        X_val=_to_arr_2d(X_val),
        y_val=_to_arr_1d(y_val),
        X_test=_to_arr_2d(X_test),
        y_test=_to_arr_1d(y_test),
        feature_names=feature_names,
        feature_definitions=feature_defs,
        split_result=split_res,
    )


def _make_inference_from_data(
    X_data: list[list[float]],
    feature_names: tuple[str, ...] | None = None,
    feature_defs: tuple[FeatureDefinition, ...] | None = None,
) -> NumpyInferenceDataset:
    """Helper to build a fully validated NumpyInferenceDataset from raw float data."""
    inst_id = _INST_ID
    n_features = len(X_data[0]) if X_data else 1

    if feature_defs is None:
        feature_defs = tuple(
            _make_feature_def(name=f"feat_{i}", window=i + 1) for i in range(n_features)
        )
    if feature_names is None:
        feature_names = tuple(generate_feature_name(d) for d in feature_defs)

    curr_date = date(2026, 2, 1)
    rows = []
    for x_row in X_data:
        f_vals = tuple(Decimal(str(v)) for v in x_row)
        rows.append(InferenceRow(inst_id, curr_date, f_vals))
        curr_date += timedelta(days=1)

    inf_matrix = InferenceMatrix(inst_id, feature_names, feature_defs, tuple(rows))
    if len(X_data) == 0:
        arr = np.empty((0, n_features), dtype=np.float64, order="C")
    else:
        arr = np.array(X_data, dtype=np.float64, order="C")
    arr.flags.writeable = False

    return NumpyInferenceDataset(
        X=arr,
        feature_names=feature_names,
        feature_definitions=feature_defs,
        source_matrix=inf_matrix,
    )


class TestStandardScalerFitting:
    """Tests for fitting behavior, parameter calculation, and input rejection."""

    def test_fit_calculates_means_from_training_only(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0, 100.0], [20.0, 200.0], [30.0, 300.0]],
            y_train=[0.01, 0.02, 0.03],
            X_val=[[999.0, 999.0]],
            y_val=[0.99],
            X_test=[[-555.0, -555.0]],
            y_test=[-0.55],
        )
        scaler = StandardScaler().fit(split)

        assert isinstance(scaler, FittedStandardScaler)
        assert scaler.n_samples_seen == 3
        # Means must be calculated purely from X_train
        expected_means = np.array([20.0, 200.0], dtype=np.float64)
        assert np.array_equal(scaler.means, expected_means)

    def test_fit_calculates_population_standard_deviation_ddof_zero(self) -> None:
        # X_train: [10.0, 20.0, 30.0]
        # Mean = 20.0
        # Population variance: ((10-20)^2 + (20-20)^2 + (30-20)^2) / 3 = 200 / 3
        # Population std = sqrt(200 / 3) = 8.16496580927726
        # Sample std (ddof=1) would be sqrt(200 / 2) = 10.0
        split = _make_split_from_data(
            X_train=[[10.0], [20.0], [30.0]],
            y_train=[0.1, 0.2, 0.3],
            X_val=[[40.0]],
            y_val=[0.4],
            X_test=[[50.0]],
            y_test=[0.5],
        )
        scaler = FittedStandardScaler.fit(split)

        expected_pop_std = np.sqrt(200.0 / 3.0)
        sample_std = 10.0

        assert np.isclose(scaler.scales[0], expected_pop_std, rtol=1e-12)
        assert not np.isclose(scaler.scales[0], sample_std, rtol=1e-12)

    def test_fit_zero_variance_constant_features_use_scale_one(self) -> None:
        # Feature 0 is constant (42.0), Feature 1 varies
        split = _make_split_from_data(
            X_train=[[42.0, 10.0], [42.0, 20.0], [42.0, 30.0]],
            y_train=[0.1, 0.2, 0.3],
            X_val=[[42.0, 40.0]],
            y_val=[0.4],
            X_test=[[42.0, 50.0]],
            y_test=[0.5],
        )
        scaler = StandardScaler().fit(split)

        assert scaler.means[0] == 42.0
        assert scaler.scales[0] == 1.0  # Zero-variance feature gets scale 1.0 exactly
        assert scaler.scales[1] > 0.0
        assert len(scaler.scales) == 2  # Feature count preserved, not dropped

    def test_fit_single_sample_training_set(self) -> None:
        # N=1: population std is 0.0 for all features -> scale becomes 1.0
        split = _make_split_from_data(
            X_train=[[100.0, -50.0]],
            y_train=[0.05],
            X_val=[[110.0, -40.0]],
            y_val=[0.06],
            X_test=[[120.0, -30.0]],
            y_test=[0.07],
        )
        scaler = FittedStandardScaler.fit(split)

        assert scaler.n_samples_seen == 1
        assert np.array_equal(scaler.means, np.array([100.0, -50.0]))
        assert np.array_equal(scaler.scales, np.array([1.0, 1.0]))

    def test_fit_rejects_empty_training_data(self) -> None:
        # Manually assemble an empty X_train split to verify fit defensive validation
        valid_split = _make_split_from_data(
            X_train=[[1.0]],
            y_train=[0.1],
            X_val=[[2.0]],
            y_val=[0.2],
            X_test=[[3.0]],
            y_test=[0.3],
        )
        empty_x = np.empty((0, 1), dtype=np.float64, order="C")
        empty_x.flags.writeable = False

        # Construct tampered split with 0 training rows
        tampered_split = NumpySplit.__new__(NumpySplit)
        object.__setattr__(tampered_split, "X_train", empty_x)
        object.__setattr__(tampered_split, "y_train", valid_split.y_train)
        object.__setattr__(tampered_split, "X_val", valid_split.X_val)
        object.__setattr__(tampered_split, "y_val", valid_split.y_val)
        object.__setattr__(tampered_split, "X_test", valid_split.X_test)
        object.__setattr__(tampered_split, "y_test", valid_split.y_test)
        object.__setattr__(tampered_split, "feature_names", valid_split.feature_names)
        object.__setattr__(tampered_split, "feature_definitions", valid_split.feature_definitions)
        object.__setattr__(tampered_split, "split_result", valid_split.split_result)

        with pytest.raises(ValueError, match="Training dataset cannot be empty"):
            StandardScaler().fit(tampered_split)

    def test_fit_rejects_non_finite_inputs(self) -> None:
        valid_split = _make_split_from_data(
            X_train=[[1.0], [2.0]],
            y_train=[0.1, 0.2],
            X_val=[[3.0]],
            y_val=[0.3],
            X_test=[[4.0]],
            y_test=[0.4],
        )
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_x = np.array([[1.0], [bad_val]], dtype=np.float64, order="C")
            bad_x.flags.writeable = False

            tampered = NumpySplit.__new__(NumpySplit)
            object.__setattr__(tampered, "X_train", bad_x)
            object.__setattr__(tampered, "y_train", valid_split.y_train)
            object.__setattr__(tampered, "X_val", valid_split.X_val)
            object.__setattr__(tampered, "y_val", valid_split.y_val)
            object.__setattr__(tampered, "X_test", valid_split.X_test)
            object.__setattr__(tampered, "y_test", valid_split.y_test)
            object.__setattr__(tampered, "feature_names", valid_split.feature_names)
            object.__setattr__(tampered, "feature_definitions", valid_split.feature_definitions)
            object.__setattr__(tampered, "split_result", valid_split.split_result)

            with pytest.raises(ValueError, match="X_train contains non-finite values"):
                FittedStandardScaler.fit(tampered)

    def test_fit_rejects_non_numpy_split(self) -> None:
        with pytest.raises(TypeError, match="split must be a NumpySplit instance"):
            StandardScaler().fit(np.array([[1.0, 2.0]]))  # type: ignore[arg-type]

    def test_fit_parameters_are_read_only_and_immutable(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0], [20.0]],
            y_train=[0.1, 0.2],
            X_val=[[30.0]],
            y_val=[0.3],
            X_test=[[40.0]],
            y_test=[0.4],
        )
        scaler = StandardScaler().fit(split)

        assert not scaler.means.flags.writeable
        assert not scaler.scales.flags.writeable
        assert scaler.means.base is None
        assert scaler.scales.base is None

        with pytest.raises(ValueError, match="destination is read-only"):
            scaler.means[0] = 999.0
        with pytest.raises(ValueError, match="destination is read-only"):
            scaler.scales[0] = 999.0


class TestLeakageProtection:
    """Verifies that validation, test, and inference data never leak into fitted parameters."""

    def test_validation_and_test_distributions_do_not_affect_fitted_parameters(self) -> None:
        # Split A: Normal validation and test distributions
        split_a = _make_split_from_data(
            X_train=[[10.0], [20.0], [30.0]],
            y_train=[0.1, 0.2, 0.3],
            X_val=[[25.0]],
            y_val=[0.25],
            X_test=[[35.0]],
            y_test=[0.35],
        )

        # Split B: Identical training partition, but extreme outlier validation and test values
        split_b = _make_split_from_data(
            X_train=[[10.0], [20.0], [30.0]],
            y_train=[0.1, 0.2, 0.3],
            X_val=[[100000.0]],
            y_val=[0.99],
            X_test=[[-500000.0]],
            y_test=[-0.99],
        )

        scaler_a = FittedStandardScaler.fit(split_a)
        scaler_b = FittedStandardScaler.fit(split_b)

        # Invariant: Means and scales must be identical to the exact bit
        assert np.array_equal(scaler_a.means, scaler_b.means)
        assert np.array_equal(scaler_a.scales, scaler_b.scales)

    def test_validation_and_test_are_standardized_by_training_parameters_not_their_own(
        self,
    ) -> None:
        # Train has mean=15.0, scale=5.0
        # Val has values [100.0, 110.0] (its own mean would be 105.0)
        split = _make_split_from_data(
            X_train=[[10.0], [20.0]],
            y_train=[0.1, 0.2],
            X_val=[[100.0], [110.0]],
            y_val=[0.3, 0.4],
            X_test=[[-50.0], [-40.0]],
            y_test=[0.5, 0.6],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        # Transformed val: (100 - 15) / 5 = 17.0, (110 - 15) / 5 = 19.0
        assert np.array_equal(prep.X_val, np.array([[17.0], [19.0]]))
        # The mean of transformed val is 18.0, NOT 0.0! (Proves val is NOT self-standardized)
        assert np.mean(prep.X_val) == 18.0


class TestTransformationAndImmutability:
    """Tests for mathematical transformation correctness, memory immutability, and target integrity."""

    def test_transform_split_mathematical_correctness(self) -> None:
        # 2 features:
        # Feature 0: [10, 20] -> mean=15, pop_std=5
        # Feature 1: [100, 300] -> mean=200, pop_std=100
        split = _make_split_from_data(
            X_train=[[10.0, 100.0], [20.0, 300.0]],
            y_train=[0.01, 0.02],
            X_val=[[15.0, 200.0]],
            y_val=[0.03],
            X_test=[[25.0, 400.0]],
            y_test=[0.04],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        # Train:
        # (10-15)/5 = -1.0, (100-200)/100 = -1.0
        # (20-15)/5 = 1.0, (300-200)/100 = 1.0
        expected_train = np.array([[-1.0, -1.0], [1.0, 1.0]])
        assert np.allclose(prep.X_train, expected_train)

        # Val:
        # (15-15)/5 = 0.0, (200-200)/100 = 0.0
        expected_val = np.array([[0.0, 0.0]])
        assert np.allclose(prep.X_val, expected_val)

        # Test:
        # (25-15)/5 = 2.0, (400-200)/100 = 2.0
        expected_test = np.array([[2.0, 2.0]])
        assert np.allclose(prep.X_test, expected_test)

    def test_input_arrays_remain_strictly_unmodified(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0], [20.0]],
            y_train=[0.1, 0.2],
            X_val=[[30.0]],
            y_val=[0.3],
            X_test=[[40.0]],
            y_test=[0.4],
        )
        orig_train = split.X_train.copy()
        orig_val = split.X_val.copy()
        orig_test = split.X_test.copy()

        scaler = StandardScaler().fit(split)
        _ = scaler.transform_split(split)

        # Verify exact byte preservation of original input buffers
        assert np.array_equal(split.X_train, orig_train)
        assert np.array_equal(split.X_val, orig_val)
        assert np.array_equal(split.X_test, orig_test)

    def test_output_arrays_are_float64_contiguous_and_read_only(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0], [20.0]],
            y_train=[0.1, 0.2],
            X_val=[[30.0]],
            y_val=[0.3],
            X_test=[[40.0]],
            y_test=[0.4],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        for arr_name in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
            arr = getattr(prep, arr_name)
            assert arr.dtype == np.float64
            assert arr.flags.c_contiguous
            assert not arr.flags.writeable
            assert arr.base is None  # Container owns its contiguous memory buffer

            with pytest.raises(ValueError, match="destination is read-only"):
                arr[0] = 999.0

    def test_constant_features_safely_transform_to_zero(self) -> None:
        # Constant feature (val=100.0)
        split = _make_split_from_data(
            X_train=[[100.0], [100.0], [100.0]],
            y_train=[0.1, 0.2, 0.3],
            X_val=[[100.0], [105.0]],
            y_val=[0.4, 0.5],
            X_test=[[100.0]],
            y_test=[0.6],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        # Training samples must transform to 0.0 without div-by-zero or NaN
        assert np.array_equal(prep.X_train, np.zeros((3, 1)))

        # Val samples: 100 -> (100-100)/1 = 0.0; 105 -> (105-100)/1 = 5.0
        assert np.array_equal(prep.X_val, np.array([[0.0], [5.0]]))

    def test_targets_remain_strictly_unmodified_and_unscaled(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0], [20.0]],
            y_train=[0.123456, -0.654321],
            X_val=[[30.0]],
            y_val=[0.000001],
            X_test=[[40.0]],
            y_test=[-0.999999],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        assert np.array_equal(prep.y_train, split.y_train)
        assert np.array_equal(prep.y_val, split.y_val)
        assert np.array_equal(prep.y_test, split.y_test)


class TestInferenceTransformation:
    """Tests for inference transformation and schema enforcement."""

    def test_inference_uses_training_fitted_parameters(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0, 100.0], [20.0, 300.0]],
            y_train=[0.01, 0.02],
            X_val=[[15.0, 200.0]],
            y_val=[0.03],
            X_test=[[25.0, 400.0]],
            y_test=[0.04],
        )
        scaler = StandardScaler().fit(split)

        # Create inference dataset sharing the exact same feature names/defs
        inf_ds = _make_inference_from_data(
            X_data=[[15.0, 200.0], [20.0, 300.0]],
            feature_names=split.feature_names,
            feature_defs=split.feature_definitions,
        )
        prep_inf = scaler.transform_inference(inf_ds)

        assert isinstance(prep_inf, PreprocessedInferenceDataset)
        assert prep_inf.row_count == 2
        assert prep_inf.feature_count == 2
        # (15-15)/5=0, (200-200)/100=0
        # (20-15)/5=1, (300-200)/100=1
        assert np.allclose(prep_inf.X, np.array([[0.0, 0.0], [1.0, 1.0]]))

    def test_inference_empty_rows_transforms_cleanly(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0], [20.0]],
            y_train=[0.1, 0.2],
            X_val=[[30.0]],
            y_val=[0.3],
            X_test=[[40.0]],
            y_test=[0.4],
        )
        scaler = StandardScaler().fit(split)

        empty_inf = _make_inference_from_data(
            X_data=[],
            feature_names=split.feature_names,
            feature_defs=split.feature_definitions,
        )
        prep_inf = scaler.transform_inference(empty_inf)

        assert prep_inf.X.shape == (0, 1)
        assert prep_inf.row_count == 0

    def test_inference_rejects_feature_count_mismatch(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0, 20.0]],
            y_train=[0.1],
            X_val=[[30.0, 40.0]],
            y_val=[0.2],
            X_test=[[50.0, 60.0]],
            y_test=[0.3],
        )
        scaler = StandardScaler().fit(split)

        # Inference has 1 feature instead of 2
        inf_1f = _make_inference_from_data(X_data=[[10.0]])
        with pytest.raises(ValueError, match="Feature count mismatch"):
            scaler.transform_inference(inf_1f)

    def test_inference_rejects_feature_names_mismatch(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0]],
            y_train=[0.1],
            X_val=[[20.0]],
            y_val=[0.2],
            X_test=[[30.0]],
            y_test=[0.3],
        )
        scaler = StandardScaler().fit(split)

        other_def = _make_feature_def("rsi", 14)
        inf_diff_name = _make_inference_from_data(
            X_data=[[10.0]],
            feature_names=("technical_rsi_14",),
            feature_defs=(other_def,),
        )
        with pytest.raises(ValueError, match="Feature names mismatch or reordered"):
            scaler.transform_inference(inf_diff_name)

    def test_inference_rejects_reordered_features(self) -> None:
        f_defs = (
            _make_feature_def("sma", 5),
            _make_feature_def("return", 1),
        )
        f_names = (generate_feature_name(f_defs[0]), generate_feature_name(f_defs[1]))

        split = _make_split_from_data(
            X_train=[[10.0, 1.0], [20.0, 2.0]],
            y_train=[0.1, 0.2],
            X_val=[[30.0, 3.0]],
            y_val=[0.3],
            X_test=[[40.0, 4.0]],
            y_test=[0.4],
            feature_names=f_names,
            feature_defs=f_defs,
        )
        scaler = StandardScaler().fit(split)

        # Invert column order
        f_defs_rev = (f_defs[1], f_defs[0])
        f_names_rev = (f_names[1], f_names[0])
        inf_rev = _make_inference_from_data(
            X_data=[[1.0, 10.0]],
            feature_names=f_names_rev,
            feature_defs=f_defs_rev,
        )
        with pytest.raises(ValueError, match="Feature names mismatch or reordered"):
            scaler.transform_inference(inf_rev)

    def test_inference_rejects_feature_definition_mismatch(self) -> None:
        f_def1 = _make_feature_def("sma", 5)
        f_name1 = generate_feature_name(f_def1)

        split = _make_split_from_data(
            X_train=[[10.0]],
            y_train=[0.1],
            X_val=[[20.0]],
            y_val=[0.2],
            X_test=[[30.0]],
            y_test=[0.3],
            feature_names=(f_name1,),
            feature_defs=(f_def1,),
        )
        scaler = StandardScaler().fit(split)

        # Same feature name, but different underlying definition (window=10)
        f_def_diff = _make_feature_def("sma", 10)
        inf_diff_def = _make_inference_from_data(
            X_data=[[10.0]],
            feature_names=(f_name1,),
            feature_defs=(f_def_diff,),
        )
        with pytest.raises(ValueError, match="Feature definitions mismatch"):
            scaler.transform_inference(inf_diff_def)


class TestPreprocessedContainersValidation:
    """Tests container validation invariants in PreprocessedSplit and PreprocessedInferenceDataset."""

    def test_preprocessed_split_rejects_tampered_target(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0]],
            y_train=[0.1],
            X_val=[[20.0]],
            y_val=[0.2],
            X_test=[[30.0]],
            y_test=[0.3],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        # Tamper with y_train
        bad_y = np.array([999.0], dtype=np.float64, order="C")
        bad_y.flags.writeable = False

        with pytest.raises(ValueError, match="PreprocessedSplit.y_train does not match"):
            PreprocessedSplit(
                X_train=prep.X_train,
                y_train=bad_y,
                X_val=prep.X_val,
                y_val=prep.y_val,
                X_test=prep.X_test,
                y_test=prep.y_test,
                feature_names=prep.feature_names,
                feature_definitions=prep.feature_definitions,
                source_split=split,
                scaler=scaler,
            )

    def test_preprocessed_split_rejects_tampered_x_values(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0]],
            y_train=[0.1],
            X_val=[[20.0]],
            y_val=[0.2],
            X_test=[[30.0]],
            y_test=[0.3],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        # Tamper with X_train (values not standardized with scaler)
        bad_x = np.array([[999.0]], dtype=np.float64, order="C")
        bad_x.flags.writeable = False

        with pytest.raises(ValueError, match="PreprocessedSplit.X_train values do not match"):
            PreprocessedSplit(
                X_train=bad_x,
                y_train=prep.y_train,
                X_val=prep.X_val,
                y_val=prep.y_val,
                X_test=prep.X_test,
                y_test=prep.y_test,
                feature_names=prep.feature_names,
                feature_definitions=prep.feature_definitions,
                source_split=split,
                scaler=scaler,
            )

    def test_preprocessed_inference_rejects_tampered_x_values(self) -> None:
        split = _make_split_from_data(
            X_train=[[10.0]],
            y_train=[0.1],
            X_val=[[20.0]],
            y_val=[0.2],
            X_test=[[30.0]],
            y_test=[0.3],
        )
        scaler = StandardScaler().fit(split)
        inf_ds = _make_inference_from_data(
            X_data=[[15.0]],
            feature_names=split.feature_names,
            feature_defs=split.feature_definitions,
        )

        bad_x = np.array([[999.0]], dtype=np.float64, order="C")
        bad_x.flags.writeable = False

        with pytest.raises(ValueError, match="PreprocessedInferenceDataset.X values do not match"):
            PreprocessedInferenceDataset(
                X=bad_x,
                feature_names=inf_ds.feature_names,
                feature_definitions=inf_ds.feature_definitions,
                source_dataset=inf_ds,
                scaler=scaler,
            )


class TestPipelineIntegration:
    """End-to-end integration across DatasetBuilder, DatasetSplitter, adapter, and StandardScaler."""

    def test_end_to_end_pipeline_integration(self) -> None:
        inst_id = uuid4()
        engine = FeatureEngine(create_default_feature_registry())
        builder = DatasetBuilder(feature_engine=engine)

        base_time = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
        bars = [
            MarketBar(
                instrument_id=inst_id,
                timestamp=base_time + timedelta(days=i),
                open=Decimal(str(100 + i * 2)),
                high=Decimal(str(105 + i * 2)),
                low=Decimal(str(95 + i * 2)),
                close=Decimal(str(100 + i * 2)),
                volume=Decimal("10000"),
            )
            for i in range(12)
        ]

        features = [
            FeatureDefinition(
                name="sma",
                category=FeatureCategory.TECHNICAL,
                description="2-period SMA",
                parameters={"window": 2},
            ),
            FeatureDefinition(
                name="return",
                category=FeatureCategory.TECHNICAL,
                description="1-period Return",
                parameters={"window": 1},
            ),
        ]
        target = TargetDefinition(name="forward_return", horizon_bars=1)

        # 1. Build training FeatureMatrix (10 rows)
        matrix = builder.build_dataset(
            instrument_id=inst_id,
            bars=bars,
            features=features,
            target=target,
        )
        assert len(matrix) == 10

        # 2. Split with actual DatasetSplitter
        config = SplitConfig(
            train_fraction=0.50,
            val_fraction=0.25,
            test_fraction=0.25,
            purge_overlap=True,
            embargo_bars=1,
        )
        splitter = DatasetSplitter()
        split_result = splitter.split(matrix, config)

        # 3. Adapt to NumPy
        numpy_split = to_numpy_split(matrix, split_result)

        # 4. Fit StandardScaler on NumPy split
        scaler = StandardScaler().fit(numpy_split)
        assert scaler.n_samples_seen == 5

        # 5. Transform split
        prep_split = scaler.transform_split(numpy_split)
        assert prep_split.n_train == 5
        assert prep_split.n_val == 1
        assert prep_split.n_test == 2
        assert prep_split.feature_count == 2

        # Transformed training features should be centered around 0
        train_means = np.mean(prep_split.X_train, axis=0)
        assert np.allclose(train_means, [0.0, 0.0], atol=1e-12)

        # Targets must remain byte-for-byte identical to source
        assert np.array_equal(prep_split.y_train, numpy_split.y_train)
        assert np.array_equal(prep_split.y_val, numpy_split.y_val)
        assert np.array_equal(prep_split.y_test, numpy_split.y_test)

        # 6. Build and transform inference dataset
        inf_matrix = builder.build_inference_dataset(
            instrument_id=inst_id,
            bars=bars,
            features=features,
        )
        numpy_inf = to_numpy_inference(inf_matrix)
        prep_inf = scaler.transform_inference(numpy_inf)

        assert prep_inf.row_count == len(inf_matrix)
        assert prep_inf.feature_count == 2
        # Verified that inference features are transformed using scaler
        expected_inf_x = (numpy_inf.X - scaler.means) / scaler.scales
        assert np.array_equal(prep_inf.X, expected_inf_x)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
class TestNumericalOverflowRegression:
    """Regression tests for numerical overflow in parameter estimation and transformation."""

    def test_extreme_training_values_causing_mean_overflow_are_rejected(self) -> None:
        """Finite training values whose sum/mean overflows float64 to inf must be rejected."""
        split = _make_split_from_data(
            X_train=[[1e308], [1e308]],
            y_train=[0.1, 0.2],
            X_val=[[1.0]],
            y_val=[0.3],
            X_test=[[1.0]],
            y_test=[0.4],
        )
        with pytest.raises(ValueError, match="means contains non-finite values"):
            StandardScaler().fit(split)

    def test_extreme_training_values_causing_std_overflow_are_rejected(self) -> None:
        """Finite training values whose squared deviations overflow float64 to inf must be rejected."""
        split = _make_split_from_data(
            X_train=[[1e300], [-1e300]],
            y_train=[0.1, 0.2],
            X_val=[[1.0]],
            y_val=[0.3],
            X_test=[[1.0]],
            y_test=[0.4],
        )
        with pytest.raises(ValueError, match="scales contains non-finite values"):
            StandardScaler().fit(split)

    def test_validation_transformation_overflow_is_rejected(self) -> None:
        """Validation samples causing arithmetic overflow during standardization are rejected."""
        # Train has a small scale: mean = 5e-101, scale = 5e-101
        split = _make_split_from_data(
            X_train=[[0.0], [1e-100]],
            y_train=[0.1, 0.2],
            X_val=[[1e250]],
            y_val=[0.3],
            X_test=[[1.0]],
            y_test=[0.4],
        )
        scaler = StandardScaler().fit(split)
        # (1e250 - 5e-101) / 5e-101 overflows float64 to +inf
        with pytest.raises(
            ValueError,
            match=r"PreprocessedSplit\.X_val contains non-finite values",
        ):
            scaler.transform_split(split)

    def test_test_transformation_overflow_is_rejected(self) -> None:
        """Test partition samples causing arithmetic overflow during standardization are rejected."""
        split = _make_split_from_data(
            X_train=[[0.0], [1e-100]],
            y_train=[0.1, 0.2],
            X_val=[[1.0]],
            y_val=[0.3],
            X_test=[[-1e250]],
            y_test=[0.4],
        )
        scaler = StandardScaler().fit(split)
        # (-1e250 - 5e-101) / 5e-101 overflows float64 to -inf
        with pytest.raises(
            ValueError,
            match=r"PreprocessedSplit\.X_test contains non-finite values",
        ):
            scaler.transform_split(split)

    def test_inference_transformation_overflow_is_rejected(self) -> None:
        """Inference samples causing arithmetic overflow during standardization are rejected."""
        split = _make_split_from_data(
            X_train=[[0.0], [1e-100]],
            y_train=[0.1, 0.2],
            X_val=[[1.0]],
            y_val=[0.3],
            X_test=[[1.0]],
            y_test=[0.4],
        )
        scaler = StandardScaler().fit(split)
        inf_ds = _make_inference_from_data(
            [[1e250]],
            feature_names=split.feature_names,
            feature_defs=split.feature_definitions,
        )
        # (1e250 - 5e-101) / 5e-101 overflows float64 to +inf
        with pytest.raises(
            ValueError,
            match=r"PreprocessedInferenceDataset\.X contains non-finite values",
        ):
            scaler.transform_inference(inf_ds)

    def test_no_invalid_fitted_scaler_can_be_constructed(self) -> None:
        """Direct instantiation of FittedStandardScaler with non-finite arrays is rejected."""
        f_def = _make_feature_def("feat_0", 1)
        f_name = generate_feature_name(f_def)

        bad_means = np.array([np.inf], dtype=np.float64)
        bad_means.flags.writeable = False
        valid_scales = np.array([1.0], dtype=np.float64)
        valid_scales.flags.writeable = False

        # Non-finite means
        with pytest.raises(ValueError, match="means contains non-finite values"):
            FittedStandardScaler(
                means=bad_means,
                scales=valid_scales,
                feature_names=(f_name,),
                feature_definitions=(f_def,),
                n_samples_seen=10,
            )

        valid_means = np.array([0.0], dtype=np.float64)
        valid_means.flags.writeable = False
        bad_scales = np.array([np.nan], dtype=np.float64)
        bad_scales.flags.writeable = False

        # Non-finite scales
        with pytest.raises(ValueError, match="scales contains non-finite values"):
            FittedStandardScaler(
                means=valid_means,
                scales=bad_scales,
                feature_names=(f_name,),
                feature_definitions=(f_def,),
                n_samples_seen=10,
            )

    def test_no_invalid_preprocessed_output_can_be_constructed(self) -> None:
        """Direct instantiation of preprocessed containers with non-finite arrays is rejected."""
        split = _make_split_from_data(
            X_train=[[10.0]],
            y_train=[0.1],
            X_val=[[20.0]],
            y_val=[0.2],
            X_test=[[30.0]],
            y_test=[0.3],
        )
        scaler = StandardScaler().fit(split)
        prep = scaler.transform_split(split)

        non_finite_x = np.array([[np.inf]], dtype=np.float64, order="C")
        non_finite_x.flags.writeable = False

        # PreprocessedSplit with non-finite X_train
        with pytest.raises(
            ValueError, match=r"PreprocessedSplit\.X_train contains non-finite values"
        ):
            PreprocessedSplit(
                X_train=non_finite_x,
                y_train=prep.y_train,
                X_val=prep.X_val,
                y_val=prep.y_val,
                X_test=prep.X_test,
                y_test=prep.y_test,
                feature_names=prep.feature_names,
                feature_definitions=prep.feature_definitions,
                source_split=split,
                scaler=scaler,
            )

        # PreprocessedInferenceDataset with non-finite X
        inf_ds = _make_inference_from_data(
            [[15.0]],
            feature_names=split.feature_names,
            feature_defs=split.feature_definitions,
        )
        with pytest.raises(
            ValueError, match=r"PreprocessedInferenceDataset\.X contains non-finite values"
        ):
            PreprocessedInferenceDataset(
                X=non_finite_x,
                feature_names=inf_ds.feature_names,
                feature_definitions=inf_ds.feature_definitions,
                source_dataset=inf_ds,
                scaler=scaler,
            )
