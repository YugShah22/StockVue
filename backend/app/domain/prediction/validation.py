"""Immutable, NumPy-free predictive validation domain contracts (M3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary
from app.domain.prediction.walk_forward_result import SkippedFoldRecord

OverlapPolicy = Literal["earliest_fold", "latest_fold", "error"]
EvaluationPartition = Literal["val", "test"]


def _check_non_negative_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def _check_optional_finite_float(value: float | None, field_name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be float or None, got {type(value).__name__}")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite when not None, got {value}")


@dataclass(frozen=True)
class ModelConfig:
    """Declarative metadata specifying a predictive baseline model."""

    model_name: str
    model_type: str
    parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("ModelConfig.model_name must be a non-empty string")
        if not isinstance(self.model_type, str) or not self.model_type.strip():
            raise ValueError("ModelConfig.model_type must be a non-empty string")
        object.__setattr__(self, "model_name", self.model_name.strip())
        object.__setattr__(self, "model_type", self.model_type.strip())

        params = tuple(sorted((str(k), str(v)) for k, v in self.parameters))
        object.__setattr__(self, "parameters", params)


@dataclass(frozen=True)
class ValidationPrediction:
    """One aligned out-of-sample prediction anchored to ``(fold_index, instrument_id, observation_date)``."""

    fold_index: int
    instrument_id: UUID
    observation_date: date
    realization_date: date
    actual_return: Decimal
    predicted_return: Decimal | None
    regime_label: str | None = None

    def __post_init__(self) -> None:
        _check_non_negative_int(self.fold_index, "ValidationPrediction.fold_index")
        if not isinstance(self.instrument_id, UUID):
            raise TypeError(
                f"ValidationPrediction.instrument_id must be UUID, got {type(self.instrument_id).__name__}"
            )
        if isinstance(self.observation_date, datetime) or not isinstance(
            self.observation_date, date
        ):
            raise TypeError("ValidationPrediction.observation_date must be a date, not datetime")
        if isinstance(self.realization_date, datetime) or not isinstance(
            self.realization_date, date
        ):
            raise TypeError("ValidationPrediction.realization_date must be a date, not datetime")
        if self.realization_date <= self.observation_date:
            raise ValueError(
                f"ValidationPrediction.realization_date ({self.realization_date}) must be strictly "
                f"after observation_date ({self.observation_date})"
            )
        if not isinstance(self.actual_return, Decimal) or not self.actual_return.is_finite():
            raise ValueError(
                f"ValidationPrediction.actual_return must be finite Decimal, got {self.actual_return!r}"
            )
        if self.predicted_return is not None and (
            not isinstance(self.predicted_return, Decimal) or not self.predicted_return.is_finite()
        ):
            raise ValueError(
                f"ValidationPrediction.predicted_return must be finite Decimal or None, "
                f"got {self.predicted_return!r}"
            )
        if self.regime_label is not None:
            if not isinstance(self.regime_label, str) or not self.regime_label.strip():
                raise ValueError(
                    "ValidationPrediction.regime_label must be non-empty str when provided"
                )
            object.__setattr__(self, "regime_label", self.regime_label.strip())


@dataclass(frozen=True)
class RegressionMetrics:
    """Statistical regression and directional evaluation metrics (undefined -> ``None``)."""

    total_observations: int
    evaluated_count: int
    missing_prediction_count: int
    coverage: float | None
    mae: float | None
    rmse: float | None
    r2: float | None
    mean_actual: float | None
    mean_predicted: float | None
    prediction_bias: float | None
    directional_accuracy: float | None

    def __post_init__(self) -> None:
        _check_non_negative_int(self.total_observations, "RegressionMetrics.total_observations")
        _check_non_negative_int(self.evaluated_count, "RegressionMetrics.evaluated_count")
        _check_non_negative_int(
            self.missing_prediction_count, "RegressionMetrics.missing_prediction_count"
        )
        if self.evaluated_count + self.missing_prediction_count != self.total_observations:
            raise ValueError(
                "RegressionMetrics evaluated_count + missing_prediction_count must equal total_observations"
            )
        for attr_name in (
            "coverage",
            "mae",
            "rmse",
            "r2",
            "mean_actual",
            "mean_predicted",
            "prediction_bias",
            "directional_accuracy",
        ):
            _check_optional_finite_float(getattr(self, attr_name), f"RegressionMetrics.{attr_name}")


@dataclass(frozen=True)
class DailyRankIC:
    """Cross-sectional Spearman rank correlation recorded for a single observation date."""

    observation_date: date
    instrument_count: int
    rank_ic: float | None

    def __post_init__(self) -> None:
        if isinstance(self.observation_date, datetime) or not isinstance(
            self.observation_date, date
        ):
            raise TypeError("DailyRankIC.observation_date must be a date")
        _check_non_negative_int(self.instrument_count, "DailyRankIC.instrument_count")
        _check_optional_finite_float(self.rank_ic, "DailyRankIC.rank_ic")


@dataclass(frozen=True)
class CrossSectionalMetrics:
    """Cross-sectional Spearman Rank IC summary preserving per-date breakdown."""

    min_cross_section_size: int
    total_observation_dates: int
    eligible_date_count: int
    unique_instrument_count: int
    mean_rank_ic: float | None
    rank_ic_std: float | None
    rank_ic_ir: float | None
    daily_rank_ics: tuple[DailyRankIC, ...] = ()

    def __post_init__(self) -> None:
        _check_non_negative_int(
            self.min_cross_section_size, "CrossSectionalMetrics.min_cross_section_size"
        )
        if self.min_cross_section_size < 2:
            raise ValueError("CrossSectionalMetrics.min_cross_section_size must be >= 2")
        _check_non_negative_int(
            self.total_observation_dates, "CrossSectionalMetrics.total_observation_dates"
        )
        _check_non_negative_int(
            self.eligible_date_count, "CrossSectionalMetrics.eligible_date_count"
        )
        _check_non_negative_int(
            self.unique_instrument_count, "CrossSectionalMetrics.unique_instrument_count"
        )
        object.__setattr__(self, "daily_rank_ics", tuple(self.daily_rank_ics))
        for attr_name in ("mean_rank_ic", "rank_ic_std", "rank_ic_ir"):
            _check_optional_finite_float(
                getattr(self, attr_name), f"CrossSectionalMetrics.{attr_name}"
            )


@dataclass(frozen=True)
class RegimeDefinition:
    """Point-in-time historical market regime classification metadata."""

    name: str
    description: str
    lookback_feature_name: str
    thresholds: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("RegimeDefinition.name cannot be empty")
        if not self.description.strip():
            raise ValueError("RegimeDefinition.description cannot be empty")
        if not self.lookback_feature_name.strip():
            raise ValueError("RegimeDefinition.lookback_feature_name cannot be empty")
        object.__setattr__(
            self, "thresholds", tuple(sorted((str(k), str(v)) for k, v in self.thresholds))
        )


@dataclass(frozen=True)
class RegimeEvaluation:
    """Out-of-sample evaluation slice restricted to one point-in-time historical regime."""

    regime_label: str
    regression_metrics: RegressionMetrics
    cross_sectional_metrics: CrossSectionalMetrics


@dataclass(frozen=True)
class FoldValidationResult:
    """Validation metrics, fitted metadata, and predictions produced independently on one fold."""

    fold_index: int
    boundary: WalkForwardBoundary
    train_sample_count: int
    validation_sample_count: int
    scaler_means: tuple[float, ...]
    scaler_scales: tuple[float, ...]
    fitted_parameters: tuple[tuple[str, float], ...]
    predictions: tuple[ValidationPrediction, ...]
    regression_metrics: RegressionMetrics
    cross_sectional_metrics: CrossSectionalMetrics

    def __post_init__(self) -> None:
        _check_non_negative_int(self.fold_index, "FoldValidationResult.fold_index")
        _check_non_negative_int(self.train_sample_count, "FoldValidationResult.train_sample_count")
        _check_non_negative_int(
            self.validation_sample_count, "FoldValidationResult.validation_sample_count"
        )
        object.__setattr__(self, "scaler_means", tuple(self.scaler_means))
        object.__setattr__(self, "scaler_scales", tuple(self.scaler_scales))
        object.__setattr__(self, "fitted_parameters", tuple(self.fitted_parameters))
        object.__setattr__(self, "predictions", tuple(self.predictions))


@dataclass(frozen=True)
class ValidationExperimentReport:
    """Reproducible provenance and out-of-sample evaluation report for one M3 experiment."""

    experiment_id: UUID
    created_at: datetime
    model_config: ModelConfig
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]
    target_definition: TargetDefinition
    universe: UniverseFilter | None
    instrument_ids: tuple[UUID, ...]
    dataset_start_date: date
    dataset_end_date: date
    walk_forward_config: WalkForwardConfig
    evaluation_partition: EvaluationPartition
    overlap_policy: OverlapPolicy
    preprocessing_config: tuple[tuple[str, str], ...]
    regime_definition: RegimeDefinition | None
    software_versions: tuple[tuple[str, str], ...]
    folds_attempted: int
    folds_skipped: int
    skipped_fold_records: tuple[SkippedFoldRecord, ...]
    fold_results: tuple[FoldValidationResult, ...]
    out_of_sample_predictions: tuple[ValidationPrediction, ...]
    duplicate_oos_observations_dropped: int
    aggregate_regression_metrics: RegressionMetrics
    aggregate_cross_sectional_metrics: CrossSectionalMetrics
    regime_evaluations: tuple[RegimeEvaluation, ...] = ()
    evaluated_instrument_ids: tuple[UUID, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, UUID):
            raise TypeError("ValidationExperimentReport.experiment_id must be a UUID")
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ValueError("ValidationExperimentReport.created_at must be timezone-aware")
        if self.evaluation_partition not in ("val", "test"):
            raise ValueError(
                f"Invalid evaluation_partition: {self.evaluation_partition!r}; expected 'val' or 'test'"
            )
        if self.overlap_policy not in ("earliest_fold", "latest_fold", "error"):
            raise ValueError(
                f"Invalid overlap_policy: {self.overlap_policy!r}; expected 'earliest_fold', 'latest_fold', or 'error'"
            )
        if self.dataset_start_date > self.dataset_end_date:
            raise ValueError("dataset_start_date cannot be after dataset_end_date")
        object.__setattr__(self, "feature_names", tuple(self.feature_names))
        object.__setattr__(self, "feature_definitions", tuple(self.feature_definitions))
        object.__setattr__(self, "instrument_ids", tuple(self.instrument_ids))
        object.__setattr__(self, "evaluated_instrument_ids", tuple(self.evaluated_instrument_ids))
        object.__setattr__(self, "preprocessing_config", tuple(self.preprocessing_config))
        object.__setattr__(self, "software_versions", tuple(self.software_versions))
        object.__setattr__(self, "skipped_fold_records", tuple(self.skipped_fold_records))
        object.__setattr__(self, "fold_results", tuple(self.fold_results))
        object.__setattr__(self, "out_of_sample_predictions", tuple(self.out_of_sample_predictions))
        object.__setattr__(self, "regime_evaluations", tuple(self.regime_evaluations))
