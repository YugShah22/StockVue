"""Immutable contracts for paired out-of-sample prediction research."""

from dataclasses import dataclass
from datetime import date
from typing import Literal
from uuid import UUID

from app.domain.prediction.validation import (
    EvaluationPartition,
    OverlapPolicy,
    RegressionMetrics,
    ValidationExperimentReport,
)
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary


@dataclass(frozen=True)
class SessionEvidence:
    start: date
    end: date
    scheduled: tuple[date, ...]
    confirmed: frozenset[date]
    reference: str


@dataclass(frozen=True)
class DateBlockBootstrapConfig:
    block_length: int | None = None
    resamples: int = 1000
    seed: int = 0
    confidence_level: float = 0.95
    sessions: SessionEvidence | None = None

    def __post_init__(self) -> None:
        evidence = self.sessions
        if evidence is not None and (
            not evidence.reference.strip()
            or not evidence.scheduled
            or tuple(sorted(evidence.confirmed)) != evidence.scheduled
            or evidence.start > evidence.scheduled[0]
            or evidence.end < evidence.scheduled[-1]
        ):
            raise ValueError("Bootstrap requires a complete verified session schedule")
        for value in (self.resamples, self.seed, self.block_length):
            if value is not None and type(value) is not int:
                raise TypeError("resamples, seed and block_length must be integers")
        if self.resamples < 100 or self.seed < 0:
            raise ValueError("Require at least 100 resamples and a nonnegative seed")
        if self.block_length is not None and self.block_length < 1:
            raise ValueError("block_length must be positive")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must lie strictly between 0 and 1")


@dataclass(frozen=True)
class ResearchConfig:
    evaluation_partition: EvaluationPartition = "val"
    overlap_policy: OverlapPolicy = "earliest_fold"
    min_cross_section_size: int = 3
    min_regime_dates: int = 5
    bootstrap: DateBlockBootstrapConfig | None = DateBlockBootstrapConfig()

    def __post_init__(self) -> None:
        if type(self.min_regime_dates) is not int or self.min_regime_dates < 2:
            raise ValueError("min_regime_dates must be an integer of at least 2")


@dataclass(frozen=True)
class PredictionCoverage:
    """Counts relative to the union of observation keys in the two reports."""

    total_observations: int
    model_predictions: int
    reference_predictions: int
    common_predictions: int

    @property
    def model_missing(self) -> int:
        return self.total_observations - self.model_predictions

    @property
    def reference_missing(self) -> int:
        return self.total_observations - self.reference_predictions

    @property
    def coverage_difference(self) -> float | None:
        if self.total_observations:
            return (self.model_predictions - self.reference_predictions) / self.total_observations
        return None


@dataclass(frozen=True)
class PairedPerformance:
    coverage: PredictionCoverage
    observation_dates: int
    paired_dates: int
    total_instruments: int
    model_instruments: int
    reference_instruments: int
    paired_instruments: int
    model_metrics: RegressionMetrics
    reference_metrics: RegressionMetrics
    mae_difference: float | None
    rmse_difference: float | None
    relative_mae_improvement: float | None
    relative_rmse_improvement: float | None
    reference_relative_r2_oos: float | None
    directional_accuracy_difference: float | None
    model_rank_ic: float | None
    reference_rank_ic: float | None
    model_rank_ic_dates: int
    reference_rank_ic_dates: int
    common_rank_ic_dates: int
    rank_ic_difference: float | None


@dataclass(frozen=True)
class PairedFold:
    fold_index: int
    boundary: WalkForwardBoundary
    performance: PairedPerformance


@dataclass(frozen=True)
class FoldMetricDistribution:
    metric: str
    eligible_folds: int
    median: float | None
    iqr: float | None


@dataclass(frozen=True)
class TemporalRobustness:
    """Chronological within-fold comparisons. Overlapping folds can share observations."""

    folds: tuple[PairedFold, ...]
    comparable_folds: int
    status: Literal["measured", "insufficient_folds"]
    distributions: tuple[FoldMetricDistribution, ...]
    fraction_outperforming: float | None
    best_fold: PairedFold | None
    worst_fold: PairedFold | None


@dataclass(frozen=True)
class RegimeRobustness:
    label: str | None
    status: Literal["measured", "insufficient_dates", "unclassified"]
    performance: PairedPerformance


@dataclass(frozen=True)
class BootstrapInterval:
    status: Literal["estimated", "undefined", "insufficient_dates", "discontinuous_dates"]
    eligible_dates: int
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class PairedUncertainty:
    block_length: int
    calendar_dates: int
    mae_difference: BootstrapInterval
    rmse_difference: BootstrapInterval
    rank_ic_difference: BootstrapInterval


@dataclass(frozen=True)
class ResearchComparison:
    model_name: str
    reference_name: str
    aggregate: PairedPerformance
    temporal: TemporalRobustness
    regimes: tuple[RegimeRobustness, ...]
    uncertainty: PairedUncertainty | None


@dataclass(frozen=True)
class ResearchExperimentReport:
    config: ResearchConfig
    experiments: tuple[ValidationExperimentReport, ...]
    comparisons: tuple[ResearchComparison, ...]


@dataclass(frozen=True)
class FeatureAblationReport:
    config: ResearchConfig
    full: ValidationExperimentReport
    variants: tuple["FeatureAblationVariant", ...]
    source_panel_rows: int
    source_incomplete_feature_drops: int


@dataclass(frozen=True)
class FeatureAblationVariant:
    name: str
    excluded_features: tuple[str, ...]
    experiment: ValidationExperimentReport
    versus_full: ResearchComparison


ObservationKey = tuple[date, UUID]
