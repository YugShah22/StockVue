"""Synthetic paired-metric, ablation, and block-bootstrap checks."""

from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from uuid import UUID

import numpy as np
import pytest

from app.domain.prediction.research import DateBlockBootstrapConfig, ResearchConfig
from app.domain.prediction.validation import ValidationPrediction
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.models import (
    LinearRegressionBaselineModel,
    RidgeRegressionBaselineModel,
)
from app.services.prediction.predictive_validator import TrailingReturnRegimeClassifier
from app.services.prediction.research import PredictionResearchService
from app.services.prediction.research_comparison import _align, _measure
from app.services.prediction.research_uncertainty import _moving_block_sums, paired_uncertainty
from tests.unit.test_m3_predictive_validation import (
    _make_synthetic_linear_panel,
    _NaNStubModel,
)

_CONFIG = WalkForwardConfig(
    window_mode="expanding",
    train_window_size=30,
    val_window_size=32,
    test_window_size=25,
    step_size=8,
    purge_overlap=True,
    min_train_samples=20,
)


def _prediction(index: int, actual: int, prediction: int | None) -> ValidationPrediction:
    return ValidationPrediction(
        0,
        UUID(int=index),
        date(2025, 1, 1),
        date(2025, 1, 2),
        Decimal(actual),
        Decimal(prediction) if prediction is not None else None,
        "regime",
    )


def test_paired_metrics_and_coverage_use_common_observations() -> None:
    model = [_prediction(1, 2, 1), _prediction(2, -2, -2), _prediction(3, 5, None)]
    reference = [_prediction(4, 5, 0), _prediction(2, -2, 0), _prediction(1, 2, 0)]
    pairs = _align(model, reference)
    metrics, _, _, _ = _measure(pairs, ResearchConfig(min_cross_section_size=2))
    assert metrics.coverage.total_observations == 4
    assert metrics.coverage.model_missing == 2
    assert metrics.coverage.reference_missing == 1
    assert metrics.coverage.coverage_difference == -0.25
    assert metrics.coverage.common_predictions == 2
    assert metrics.mae_difference == -1.5
    assert metrics.rmse_difference == pytest.approx(2**-0.5 - 2)
    assert metrics.relative_mae_improvement == 0.75
    assert metrics.relative_rmse_improvement == pytest.approx(1 - 2**-0.5 / 2)
    assert metrics.reference_relative_r2_oos == 0.875
    assert metrics.directional_accuracy_difference == 1
    assert metrics.model_rank_ic == 1
    assert metrics.reference_rank_ic is metrics.rank_ic_difference is None

    perfect_reference = [replace(row, predicted_return=row.actual_return) for row in reference]
    perfect, _, _, _ = _measure(_align(model, perfect_reference), ResearchConfig())
    assert perfect.reference_relative_r2_oos is None
    assert perfect.relative_mae_improvement is perfect.relative_rmse_improvement is None
    empty, _, _, _ = _measure(_align(model, ()), ResearchConfig())
    assert empty.coverage.common_predictions == 0
    assert empty.mae_difference is empty.reference_relative_r2_oos is None
    with pytest.raises(ValueError, match="Conflicting"):
        _align(model, [replace(reference[-1], fold_index=1)])


def test_suite_matches_folds_regimes_and_retains_preprocessing_provenance() -> None:
    panel = _make_synthetic_linear_panel(num_dates=112)
    service = PredictionResearchService()
    models = [
        RidgeRegressionBaselineModel(alpha=0.5),
        _NaNStubModel(),
        LinearRegressionBaselineModel(),
    ]
    options = ResearchConfig(overlap_policy="latest_fold", min_regime_dates=100)
    regimes = TrailingReturnRegimeClassifier(panel.feature_names[0])
    report = service.run(panel, _CONFIG, models, config=options, regime_classifier=regimes)
    repeated = service.run(panel, _CONFIG, models[::-1], config=options, regime_classifier=regimes)
    assert report.comparisons == repeated.comparisons
    names = [item.model_config.model_name for item in report.experiments]
    assert names == sorted(names)
    assert len(names) == 5
    first = report.experiments[0]
    for item in report.experiments:
        assert item.walk_forward_config == _CONFIG
        assert item.preprocessing_config == first.preprocessing_config
        assert item.feature_definitions == panel.feature_definitions
        assert item.target_definition == panel.target_definition
        assert item.overlap_policy == "latest_fold"
        assert tuple(f.boundary for f in item.fold_results) == tuple(
            f.boundary for f in first.fold_results
        )

    partial = next(c for c in report.comparisons if c.model_name == "nan_stub")
    assert partial.aggregate.coverage.model_missing > 0
    assert (
        partial.aggregate.coverage.common_predictions
        == partial.aggregate.coverage.model_predictions
    )
    linear = next(c for c in report.comparisons if c.model_name == first.model_config.model_name)
    assert linear.aggregate.reference_relative_r2_oos == pytest.approx(1)
    assert linear.temporal.status == "measured"
    assert linear.temporal.fraction_outperforming == 1
    assert linear.temporal.best_fold is not None and linear.temporal.worst_fold is not None
    assert linear.temporal.distributions[0].iqr is not None
    assert len(linear.regimes) == 2
    assert all(r.status == "insufficient_dates" for r in linear.regimes)
    assert sum(r.performance.coverage.common_predictions for r in linear.regimes) == (
        linear.aggregate.coverage.common_predictions
    )
    assert linear.uncertainty is not None
    assert linear.uncertainty.mae_difference.status == "insufficient_dates"
    assert linear.uncertainty.rank_ic_difference.status == "undefined"

    # Alter only outcomes whose features are observed after the first training window.
    shocked = _make_synthetic_linear_panel(num_dates=112, noise_after_date=30)
    rerun = service.run(shocked, _CONFIG)
    original_fold = first.fold_results[0]
    changed_fold = rerun.experiments[0].fold_results[0]
    assert original_fold.scaler_means == changed_fold.scaler_means
    assert original_fold.fitted_parameters == changed_fold.fitted_parameters


def test_ablation_projects_columns_and_preserves_regime_and_oos_keys() -> None:
    panel = _make_synthetic_linear_panel(num_dates=112)
    service = PredictionResearchService()
    model = LinearRegressionBaselineModel()
    regime_feature, other = panel.feature_names
    ablation = service.ablate(
        panel,
        _CONFIG,
        model,
        subsets={"other_only": (other,)},
        exclude_groups={"exclude_regime_feature": (regime_feature,)},
        regime_classifier=TrailingReturnRegimeClassifier(regime_feature),
    )
    assert len(ablation.variants) == 2
    assert ablation.source_panel_rows == len(panel)
    for variant in ablation.variants:
        assert variant.excluded_features == (regime_feature,)
        assert variant.experiment.feature_names == (other,)
        assert variant.experiment.regime_definition == ablation.full.regime_definition
        assert variant.versus_full.aggregate.coverage.common_predictions == len(
            ablation.full.out_of_sample_predictions
        )
        difference = variant.versus_full.aggregate.mae_difference
        assert difference is not None and difference > 0
    for invalid in ((), ("unknown",), (other, other)):
        with pytest.raises(ValueError):
            service.ablate(panel, _CONFIG, model, subsets={"invalid": invalid})
    with pytest.raises(ValueError, match="excludes every feature"):
        service.ablate(panel, _CONFIG, model, exclude_groups={"all": panel.feature_names})
    with pytest.raises(ValueError, match="block_length must be at least"):
        service.run(panel, _CONFIG, config=ResearchConfig(bootstrap=DateBlockBootstrapConfig(2)))
    with pytest.raises(ValueError, match="purge_overlap"):
        service.run(panel, replace(_CONFIG, purge_overlap=False))


def test_no_comparable_folds_is_explicit() -> None:
    panel = _make_synthetic_linear_panel(num_dates=20)
    report = PredictionResearchService().run(panel, _CONFIG)
    comparison = report.comparisons[0]
    assert comparison.temporal.status == "insufficient_folds"
    assert comparison.temporal.fraction_outperforming is None
    assert comparison.aggregate.coverage.common_predictions == 0
    assert comparison.aggregate.mae_difference is None


def test_bootstrap_resamples_contiguous_blocks_and_preserves_cross_sections() -> None:
    config = DateBlockBootstrapConfig(block_length=2, resamples=100, seed=12)
    blocks = _moving_block_sums(np.array([[1], [10], [100], [1000]]), 2, config)
    expected = {a + b for a in (11, 110, 1100) for b in (11, 110, 1100)}
    assert set(blocks[:, 0]) <= expected
    assert len(set(blocks[:, 0])) > 1
    calendar = tuple(date(2025, 1, 1) + timedelta(days=index) for index in range(12))
    model = [
        replace(
            _prediction(index, 2, 2),
            observation_date=day,
            realization_date=day + timedelta(days=1),
        )
        for day in calendar
        for index in (1, 2)
    ]
    reference = [replace(row, predicted_return=Decimal(0)) for row in model]
    ics = dict.fromkeys(calendar, 0.5)
    uncertainty = paired_uncertainty(model, reference, ics, calendar, 2, config)
    assert uncertainty == paired_uncertainty(model, reference, ics, calendar, 2, config)
    for interval, expected_value in (
        (uncertainty.mae_difference, -2),
        (uncertainty.rmse_difference, -2),
        (uncertainty.rank_ic_difference, 0.5),
    ):
        assert interval.status == "estimated"
        assert interval.eligible_dates == 12
        assert interval.lower == interval.upper == expected_value

    # Missing IC alone must not suppress the paired-loss intervals.
    del ics[calendar[4]]
    sparse_ic = paired_uncertainty(model, reference, ics, calendar, 2, config)
    assert sparse_ic.rank_ic_difference.status == "discontinuous_dates"
    assert sparse_ic.mae_difference == uncertainty.mae_difference

    # Remove Monday from both forecasts, with and without its grid entry.
    missing = calendar[5]
    left = [row for row in model if row.observation_date != missing]
    right = [row for row in reference if row.observation_date != missing]
    for grid in (calendar, tuple(day for day in calendar if day != missing)):
        result = paired_uncertainty(left, right, {}, grid, 2, config)
        assert result.rmse_difference.status == "discontinuous_dates"
        assert result.mae_difference.lower is None


def test_sse_and_bootstrap_share_m3_error_precision() -> None:
    days = tuple(date(2025, 1, 1) + timedelta(days=i) for i in range(5))
    reference = [
        replace(
            _prediction(1, 1, 1),
            actual_return=Decimal("1.00000000000000001"),
            observation_date=day,
            realization_date=day + timedelta(days=1),
        )
        for day in days
    ]
    model = [replace(row, predicted_return=row.actual_return) for row in reference]
    metrics, _, _, _ = _measure(_align(model, reference), ResearchConfig())
    assert metrics.reference_metrics.rmse == 0
    assert metrics.reference_relative_r2_oos is None
    interval = paired_uncertainty(model, reference, {}, days, 1, DateBlockBootstrapConfig())
    assert interval.rmse_difference.lower == interval.rmse_difference.upper == 0
