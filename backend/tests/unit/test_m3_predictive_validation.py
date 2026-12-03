"""M3 Predictive Validation Unit & Regression Tests."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import numpy as np
import pytest

from app.domain.entities.market_bar import MarketBar
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.validation import ModelConfig, ValidationPrediction
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder
from app.services.prediction.metrics import (
    compute_cross_sectional_metrics,
    compute_regression_metrics,
    compute_regression_metrics_from_arrays,
    spearman_rank_correlation,
)
from app.services.prediction.models import (
    FittedReturnModel,
    LinearRegressionBaselineModel,
    ReturnModel,
    RidgeRegressionBaselineModel,
    TrainingMeanBaselineModel,
    ZeroReturnBaselineModel,
)
from app.services.prediction.predictive_validator import (
    PredictiveValidationService,
    TrailingReturnRegimeClassifier,
)


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_synthetic_linear_panel(
    *,
    num_dates: int = 80,
    noise_after_date: int | None = None,
) -> PanelFeatureMatrix:
    """Create a multi-instrument panel where y = 0.05 + 0.02 * x1 - 0.01 * x2 deterministically."""
    inst_ids = (
        UUID("00000000-0000-0000-0000-000000000a01"),
        UUID("00000000-0000-0000-0000-000000000a02"),
        UUID("00000000-0000-0000-0000-000000000a03"),
        UUID("00000000-0000-0000-0000-000000000a04"),
    )
    f_defs = (
        FeatureDefinition(
            name="return",
            category=FeatureCategory.TECHNICAL,
            description="20-day return",
            parameters={"window": 20},
        ),
        FeatureDefinition(
            name="volatility",
            category=FeatureCategory.TECHNICAL,
            description="10-day volatility",
            parameters={"window": 10},
        ),
    )
    f_names = ("return_window_20", "volatility_window_10")
    t_def = TargetDefinition(name="forward_return", horizon_bars=20)
    obs_days = _trading_days(date(2025, 1, 1), num_dates + 25)

    rows: list[DatasetRow] = []
    for t_idx in range(num_dates):
        obs_d = obs_days[t_idx]
        real_d = obs_days[t_idx + 20]
        for j_idx, inst_id in enumerate(inst_ids):
            x1 = Decimal(str(round(0.01 * ((t_idx % 7) - 3) + 0.015 * (j_idx - 1.5), 6)))
            x2 = Decimal(str(round(0.02 * ((t_idx + j_idx) % 5 + 1), 6)))
            if noise_after_date is not None and t_idx >= noise_after_date:
                # Deliberate unlearnable regime break only in validation dates
                y = Decimal("0.90") if j_idx % 2 == 0 else Decimal("-0.80")
            else:
                y = Decimal("0.05") + Decimal("2") * x1 - Decimal("1") * x2
            rows.append(
                DatasetRow(
                    instrument_id=inst_id,
                    observation_date=obs_d,
                    realization_date=real_d,
                    feature_values=(x1, x2),
                    target_value=y,
                )
            )

    return PanelFeatureMatrix(
        instrument_ids=inst_ids,
        feature_names=f_names,
        feature_definitions=f_defs,
        target_definition=t_def,
        rows=tuple(rows),
    )


class _NaNStubFittedModel(FittedReturnModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    @property
    def fitted_parameters(self) -> tuple[tuple[str, float], ...]:
        return (("stub", 0.0),)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.full((X.shape[0],), math.nan, dtype=np.float64)
        if X.shape[0] > 0:
            out[0] = 0.01
        out.flags.writeable = False
        return out


class _NaNStubModel(ReturnModel):
    def __init__(self) -> None:
        self._config = ModelConfig(model_name="nan_stub", model_type="stub")

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FittedReturnModel:
        return _NaNStubFittedModel(self._config)


class TestM3ModelsAndMetrics:
    def test_baseline_and_linear_ridge_models_exact_recovery(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(120, 2))
        y = 0.05 + 2.0 * X[:, 0] - 1.5 * X[:, 1]
        X_eval = np.array([[1.0, 2.0], [-1.0, 0.5]], dtype=np.float64)
        y_eval = np.array([0.05 + 2.0 - 3.0, 0.05 - 2.0 - 0.75], dtype=np.float64)
        names = ("f1", "f2")

        zero_fit = ZeroReturnBaselineModel().fit(X, y, names)
        assert np.allclose(zero_fit.predict(X_eval), [0.0, 0.0])

        mean_fit = TrainingMeanBaselineModel().fit(X, y, names)
        assert np.allclose(mean_fit.predict(X_eval), [float(np.mean(y))] * 2)

        ols_fit = LinearRegressionBaselineModel().fit(X, y, names)
        ols_preds = ols_fit.predict(X_eval)
        assert np.allclose(ols_preds, y_eval, atol=1e-12)

        ridge_fit = RidgeRegressionBaselineModel(alpha=0.001).fit(X, y, names)
        ridge_preds = ridge_fit.predict(X_eval)
        assert np.allclose(ridge_preds, y_eval, atol=1e-4)
        # Heavy regularization shrinks weight magnitude strictly below OLS
        heavy_ridge = RidgeRegressionBaselineModel(alpha=500.0).fit(X, y, names)
        w_ols = np.array([v for k, v in ols_fit.fitted_parameters if k.startswith("coef_")])
        w_heavy = np.array([v for k, v in heavy_ridge.fitted_parameters if k.startswith("coef_")])
        assert np.linalg.norm(w_heavy) < np.linalg.norm(w_ols)

    def test_regression_metrics_exactness_zero_variance_and_nan_handling(self) -> None:
        # Exact known values: actual=[0.1, -0.1, 0.2], pred=[0.2, -0.2, 0.2]
        # errors=[0.1, -0.1, 0.0] -> MAE = 0.2/3, RMSE = sqrt(0.02/3)
        y_true = np.array([0.1, -0.1, 0.2], dtype=np.float64)
        y_pred = np.array([0.2, -0.2, 0.2], dtype=np.float64)
        m = compute_regression_metrics_from_arrays(y_true, y_pred)
        assert m.evaluated_count == 3
        assert m.missing_prediction_count == 0
        assert m.coverage == pytest.approx(1.0)
        assert m.mae == pytest.approx(0.2 / 3.0, abs=1e-12)
        assert m.rmse == pytest.approx(math.sqrt(0.02 / 3.0), abs=1e-12)
        assert m.directional_accuracy == pytest.approx(1.0)
        assert m.r2 == pytest.approx(4.0 / 7.0, abs=1e-12)
        # Verify compute_regression_metrics matches array computation
        pred_objs = [
            ValidationPrediction(
                0,
                UUID(int=idx + 1),
                date(2025, 1, idx + 1),
                date(2025, 2, idx + 1),
                Decimal(str(a)),
                Decimal(str(p)),
            )
            for idx, (a, p) in enumerate(zip(y_true, y_pred, strict=True))
        ]
        assert compute_regression_metrics(pred_objs) == m

        # Zero-variance targets -> R2 must be None (never converted to 0.0!)
        m_const = compute_regression_metrics_from_arrays(
            np.array([0.05, 0.05, 0.05]), np.array([0.04, 0.05, 0.06])
        )
        assert m_const.r2 is None
        assert m_const.mae == pytest.approx(0.02 / 3.0, abs=1e-12)

        # Partial NaN predictions preserve coverage without filling missing with zero
        m_nan = compute_regression_metrics_from_arrays(
            np.array([0.1, -0.2, 0.3]), np.array([0.1, math.nan, math.inf])
        )
        assert m_nan.total_observations == 3
        assert m_nan.evaluated_count == 1
        assert m_nan.missing_prediction_count == 2
        assert m_nan.coverage == pytest.approx(1.0 / 3.0)
        assert m_nan.mae == pytest.approx(0.0)
        assert m_nan.r2 is None  # evaluated_count < 2

        # All-NaN predictions -> all metrics undefined (None), never 0.0
        m_all_nan = compute_regression_metrics_from_arrays(
            np.array([0.1, 0.2]), np.array([math.nan, math.nan])
        )
        assert m_all_nan.mae is None
        assert m_all_nan.rmse is None
        assert m_all_nan.r2 is None
        assert m_all_nan.directional_accuracy is None

    def test_spearman_rank_ic_ties_constant_inputs_and_cross_section_size(self) -> None:
        # Monotonic positive correlation -> exact +1.0
        assert spearman_rank_correlation(
            np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])
        ) == pytest.approx(1.0, abs=1e-12)

        # Exact tie-aware calculation: x=[1, 2, 2, 4] ranks=[1, 2.5, 2.5, 4]
        # vs y=[10, 20, 30, 40] ranks=[1, 2, 3, 4]
        # cov = 4.5, std_x^2 = 4.5, std_y^2 = 5 -> 4.5 / sqrt(22.5)
        expected_tie = 4.5 / math.sqrt(4.5 * 5.0)
        assert spearman_rank_correlation(
            np.array([1.0, 2.0, 2.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0])
        ) == pytest.approx(expected_tie, abs=1e-12)

        # Constant predictions (e.g. ZeroReturnBaselineModel) -> None, NOT 0.0!
        assert (
            spearman_rank_correlation(np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.2, 0.3])) is None
        )

        # Cross-sectional date metrics check min_cross_section_size and per-date preservation
        d1 = date(2025, 4, 1)
        d2 = date(2025, 4, 2)
        d3 = date(2025, 4, 3)
        preds = [
            # d1 has only 2 stocks (< 3) -> ineligible
            ValidationPrediction(
                0, UUID(int=1), d1, date(2025, 5, 1), Decimal("0.01"), Decimal("0.01")
            ),
            ValidationPrediction(
                0, UUID(int=2), d1, date(2025, 5, 1), Decimal("0.02"), Decimal("0.02")
            ),
            # d2 has 3 stocks: perfect +1 rank order
            ValidationPrediction(
                0, UUID(int=1), d2, date(2025, 5, 2), Decimal("0.01"), Decimal("0.01")
            ),
            ValidationPrediction(
                0, UUID(int=2), d2, date(2025, 5, 2), Decimal("0.02"), Decimal("0.02")
            ),
            ValidationPrediction(
                0, UUID(int=3), d2, date(2025, 5, 2), Decimal("0.03"), Decimal("0.03")
            ),
            # d3 has 3 stocks: poor -1 rank order (must NOT be hidden!)
            ValidationPrediction(
                0, UUID(int=1), d3, date(2025, 5, 5), Decimal("0.03"), Decimal("0.01")
            ),
            ValidationPrediction(
                0, UUID(int=2), d3, date(2025, 5, 5), Decimal("0.02"), Decimal("0.02")
            ),
            ValidationPrediction(
                0, UUID(int=3), d3, date(2025, 5, 5), Decimal("0.01"), Decimal("0.03")
            ),
        ]
        cs = compute_cross_sectional_metrics(preds, min_cross_section_size=3)
        assert cs.total_observation_dates == 3
        assert cs.eligible_date_count == 2
        assert cs.daily_rank_ics[0].rank_ic is None
        assert cs.daily_rank_ics[1].rank_ic == pytest.approx(1.0)
        assert cs.daily_rank_ics[2].rank_ic == pytest.approx(-1.0)
        assert cs.mean_rank_ic == pytest.approx(0.0, abs=1e-12)
        assert cs.rank_ic_std is not None and cs.rank_ic_std > 0.0
        assert cs.rank_ic_ir == pytest.approx(0.0, abs=1e-12)


class TestM3WalkForwardPipelineAndLeakagePrevention:
    def test_no_preprocessing_or_future_target_leakage_and_fold_isolation(self) -> None:
        panel_clean = _make_synthetic_linear_panel(num_dates=115)
        # Anti-leakage panel injects wild outcomes starting at t_idx=40 (pure validation zone for Fold 0)
        panel_future_shock = _make_synthetic_linear_panel(num_dates=115, noise_after_date=40)

        wf_cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=35,
            val_window_size=30,
            test_window_size=25,
            step_size=10,
            purge_overlap=True,
            embargo_bars=2,
            min_train_samples=20,
        )
        service = PredictiveValidationService()
        exp_ts = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
        exp_id = UUID("11111111-1111-1111-1111-111111111111")

        # Exact linear recovery on clean synthetic OOS panel
        rep_ols = service.validate_model(
            panel_clean,
            wf_cfg,
            LinearRegressionBaselineModel(),
            experiment_id=exp_id,
            created_at=exp_ts,
        )
        assert rep_ols.aggregate_regression_metrics.mae == pytest.approx(0.0, abs=1e-10)
        assert rep_ols.aggregate_regression_metrics.r2 == pytest.approx(1.0, abs=1e-10)
        assert rep_ols.aggregate_cross_sectional_metrics.mean_rank_ic == pytest.approx(
            1.0, abs=1e-12
        )

        # Future shock in validation rows MUST NOT change Fold 0's scaler or fitted model parameters,
        # nor can OLS magically gain good accuracy on future shock!
        rep_shock = service.validate_model(
            panel_future_shock,
            wf_cfg,
            LinearRegressionBaselineModel(),
            experiment_id=exp_id,
            created_at=exp_ts,
        )
        fold0_clean = rep_ols.fold_results[0]
        fold0_shock = rep_shock.fold_results[0]
        assert fold0_clean.scaler_means == fold0_shock.scaler_means
        assert fold0_clean.scaler_scales == fold0_shock.scaler_scales
        assert fold0_clean.fitted_parameters == fold0_shock.fitted_parameters
        assert (
            fold0_shock.regression_metrics.r2 is not None
            and fold0_shock.regression_metrics.r2 < 0.0
        )

        # Fold 0 and Fold 1 have distinct training windows -> independent scalers and fitted weights!
        assert rep_ols.fold_results[0].scaler_means != rep_ols.fold_results[1].scaler_means or (
            rep_ols.fold_results[0].fitted_parameters != rep_ols.fold_results[1].fitted_parameters
        )

        # Verify M2 global purge + embargo alignment on every evaluated fold
        for fold_res in rep_ols.fold_results:
            assert fold_res.boundary.last_train_observation_date < (
                fold_res.boundary.first_val_observation_date
            )
            keys = [(p.instrument_id, p.observation_date) for p in fold_res.predictions]
            assert len(keys) == len(set(keys))

    def test_overlapping_validation_windows_explicit_policies(self) -> None:
        panel = _make_synthetic_linear_panel(num_dates=120)
        wf_cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=30,
            val_window_size=35,
            test_window_size=25,
            step_size=5,  # < val_window_size -> validation folds overlap!
            purge_overlap=True,
            embargo_bars=1,
            min_train_samples=20,
        )
        svc = PredictiveValidationService()

        # overlap_policy="error" explicitly fails on overlapping OOS observations
        with pytest.raises(ValueError, match="Overlapping out-of-sample observation"):
            svc.validate_model(
                panel, wf_cfg, RidgeRegressionBaselineModel(), overlap_policy="error"
            )

        rep_earliest = svc.validate_model(
            panel, wf_cfg, RidgeRegressionBaselineModel(alpha=1.0), overlap_policy="earliest_fold"
        )
        rep_latest = svc.validate_model(
            panel, wf_cfg, RidgeRegressionBaselineModel(alpha=1.0), overlap_policy="latest_fold"
        )

        assert rep_earliest.duplicate_oos_observations_dropped > 0
        assert (
            rep_earliest.duplicate_oos_observations_dropped
            == rep_latest.duplicate_oos_observations_dropped
        )
        # Aggregated predictions must never contain duplicate (instrument_id, observation_date) pairs
        oos_keys = [
            (p.instrument_id, p.observation_date) for p in rep_earliest.out_of_sample_predictions
        ]
        assert len(oos_keys) == len(set(oos_keys))
        assert len(rep_earliest.out_of_sample_predictions) < sum(
            f.validation_sample_count for f in rep_earliest.fold_results
        )

        # Latest-fold keeps later fold indices on duplicated keys
        earliest_by_k = {
            (p.instrument_id, p.observation_date): p.fold_index
            for p in rep_earliest.out_of_sample_predictions
        }
        latest_by_k = {
            (p.instrument_id, p.observation_date): p.fold_index
            for p in rep_latest.out_of_sample_predictions
        }
        assert any(latest_by_k[k] > earliest_by_k[k] for k in earliest_by_k)

    def test_nan_model_coverage_determinism_and_regime_evaluation(self) -> None:
        panel = _make_synthetic_linear_panel(num_dates=90)
        wf_cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=30,
            val_window_size=35,
            test_window_size=25,
            step_size=25,
            purge_overlap=True,
            embargo_bars=0,
            min_train_samples=20,
        )
        svc = PredictiveValidationService()
        fixed_ts = datetime(2026, 2, 1, 9, 0, tzinfo=UTC)

        # Missing/NaN model output explicitly tracked via predicted_return=None and coverage < 1.0
        rep_nan = svc.validate_model(panel, wf_cfg, _NaNStubModel(), created_at=fixed_ts)
        assert rep_nan.aggregate_regression_metrics.missing_prediction_count > 0
        assert rep_nan.aggregate_regression_metrics.coverage is not None
        assert rep_nan.aggregate_regression_metrics.coverage < 1.0
        assert any(p.predicted_return is None for p in rep_nan.out_of_sample_predictions)

        # PIT Regime evaluation + baseline suite determinism
        regime_cls = TrailingReturnRegimeClassifier(feature_name="return_window_20", threshold=0.0)
        models = [
            ZeroReturnBaselineModel(),
            TrainingMeanBaselineModel(),
            LinearRegressionBaselineModel(),
            RidgeRegressionBaselineModel(alpha=2.0),
        ]
        suite_1 = svc.evaluate_suite(
            panel,
            wf_cfg,
            models,
            regime_classifier=regime_cls,
            created_at=fixed_ts,
        )
        suite_2 = svc.evaluate_suite(
            panel,
            wf_cfg,
            models,
            regime_classifier=regime_cls,
            created_at=fixed_ts,
        )
        assert list(suite_1.keys()) == [
            "zero_return",
            "train_mean",
            "linear_regression",
            "ridge_alpha_2",
        ]
        # Every report across repeated runs preserves identical fitted parameters & metrics
        for name in suite_1:
            r1 = suite_1[name]
            r2 = suite_2[name]
            assert r1.out_of_sample_predictions == r2.out_of_sample_predictions
            assert r1.aggregate_regression_metrics == r2.aggregate_regression_metrics
            assert r1.aggregate_cross_sectional_metrics == r2.aggregate_cross_sectional_metrics
            assert r1.regime_evaluations == r2.regime_evaluations

        ridge_rep = suite_1["ridge_alpha_2"]
        assert ridge_rep.regime_definition is not None
        regime_names = {re.regime_label for re in ridge_rep.regime_evaluations}
        assert regime_names <= {"positive_trailing_trend", "negative_trailing_trend"}
        assert sum(
            re.regression_metrics.total_observations for re in ridge_rep.regime_evaluations
        ) == len(ridge_rep.out_of_sample_predictions)

    def test_single_instrument_and_domain_layer_numpy_free_compatibility(self) -> None:
        # Verify validation domain contracts remain free of NumPy in their module namespace
        import app.domain.prediction.validation as validation_mod

        assert "numpy" not in vars(validation_mod)

        # Verify single-instrument DatasetBuilder remains unaffected
        inst_id = UUID("00000000-0000-0000-0000-000000000999")
        days = _trading_days(date(2025, 1, 1), 60)
        bars = [
            MarketBar(
                instrument_id=inst_id,
                timestamp=datetime(d.year, d.month, d.day, 15, 30, tzinfo=UTC),
                open=Decimal("100") + Decimal(i),
                high=Decimal("102") + Decimal(i),
                low=Decimal("99") + Decimal(i),
                close=Decimal("101") + Decimal(i),
                volume=Decimal("1000"),
                price_basis=PriceBasis.RAW,
            )
            for i, d in enumerate(days)
        ]
        builder = DatasetBuilder(FeatureEngine(create_cross_sectional_feature_registry()))
        fm = builder.build_dataset(
            inst_id,
            bars,
            [
                FeatureDefinition(
                    name="return",
                    category=FeatureCategory.TECHNICAL,
                    description="20d ret",
                    parameters={"window": 20},
                )
            ],
            TargetDefinition(name="forward_return", horizon_bars=20),
        )
        assert len(fm) > 0

    def test_linear_ridge_boundary_cases_and_unpenalized_intercept(self) -> None:
        """Constant targets, zero-variance features, rank-deficient X, n_samples=1, unpenalized intercept."""
        names = ("f1", "f2")
        X_eval = np.array([[1.0, 2.0], [3.0, 6.0]], dtype=np.float64)

        # 1. Constant target + collinear features -> exact constant prediction without singularity
        X_collinear = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=np.float64)
        y_const = np.array([0.07, 0.07, 0.07, 0.07], dtype=np.float64)
        ols_const = LinearRegressionBaselineModel().fit(X_collinear, y_const, names)
        ridge_const = RidgeRegressionBaselineModel(alpha=100.0).fit(X_collinear, y_const, names)
        assert np.allclose(ols_const.predict(X_eval), [0.07, 0.07], atol=1e-12)
        assert np.allclose(ridge_const.predict(X_eval), [0.07, 0.07], atol=1e-12)
        # Intercept not shrunk toward zero even under huge alpha
        assert dict(ridge_const.fitted_parameters)["intercept"] == pytest.approx(0.07, abs=1e-12)

        # 2. Constant (zero-variance) feature column + single-sample training edge case (n=1)
        X_zero_col = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]], dtype=np.float64)
        y_lin = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        ridge_zc = RidgeRegressionBaselineModel(alpha=1.0).fit(X_zero_col, y_lin, names)
        assert dict(ridge_zc.fitted_parameters)["coef_f1"] == pytest.approx(0.0, abs=1e-12)

        X_single = np.array([[0.0, 0.0]], dtype=np.float64)
        y_single = np.array([0.03], dtype=np.float64)
        for cls_m in (
            ZeroReturnBaselineModel(),
            TrainingMeanBaselineModel(),
            LinearRegressionBaselineModel(),
            RidgeRegressionBaselineModel(alpha=1.0),
        ):
            fit_single = cls_m.fit(X_single, y_single, names)
            preds = fit_single.predict(X_eval)
            assert preds.shape == (2,)
            assert np.all(np.isfinite(preds))

    def test_regime_invariance_to_future_data_and_honest_evaluated_provenance(self) -> None:
        """Regime labels depend solely on obs_date historical features; metadata excludes unpredicted instruments."""
        panel_early = _make_synthetic_linear_panel(num_dates=50)
        panel_extended = _make_synthetic_linear_panel(num_dates=90, noise_after_date=50)
        classifier = TrailingReturnRegimeClassifier("return_window_20", threshold=0.0)

        labels_early = classifier.classify_panel(panel_early)
        labels_extended = classifier.classify_panel(panel_extended)
        # Future bars/returns appended after date 50 NEVER change any historical date's regime label!
        for key, label in labels_early.items():
            assert labels_extended[key] == label

        # CrossSectionalMetrics & ValidationExperimentReport never count unpredicted instruments
        d1 = date(2025, 5, 1)
        # Zero valid Rank IC pairs (inst 3 has None -> only 2 < min_cross_section_size=3 finite pairs)
        cs_none = compute_cross_sectional_metrics(
            [
                ValidationPrediction(
                    0, UUID(int=1), d1, date(2025, 6, 1), Decimal("0.01"), Decimal("0.01")
                ),
                ValidationPrediction(
                    0, UUID(int=2), d1, date(2025, 6, 1), Decimal("0.02"), Decimal("0.02")
                ),
                ValidationPrediction(0, UUID(int=3), d1, date(2025, 6, 1), Decimal("0.03"), None),
            ],
            min_cross_section_size=3,
        )
        assert cs_none.eligible_date_count == 0
        assert cs_none.unique_instrument_count == 0

        # NaN stub only returns finite value on index 0 of each fold (leaving other instruments unpredicted)
        panel = _make_synthetic_linear_panel(num_dates=90)
        wf_cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=30,
            val_window_size=35,
            test_window_size=25,
            step_size=25,
            purge_overlap=True,
            embargo_bars=0,
            min_train_samples=20,
        )
        rep = PredictiveValidationService().validate_model(panel, wf_cfg, _NaNStubModel())
        assert set(rep.evaluated_instrument_ids) < set(rep.instrument_ids)
        assert rep.evaluated_instrument_ids == (UUID("00000000-0000-0000-0000-000000000a01"),)
