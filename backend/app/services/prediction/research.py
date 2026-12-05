"""Run prespecified prediction research using the M3 validation pipeline."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime
from uuid import UUID

from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.research import (
    FeatureAblationReport,
    FeatureAblationVariant,
    ResearchConfig,
    ResearchExperimentReport,
)
from app.domain.prediction.validation import RegimeDefinition, ValidationExperimentReport
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.models import (
    LinearRegressionBaselineModel,
    ReturnModel,
    RidgeRegressionBaselineModel,
    TrainingMeanBaselineModel,
    ZeroReturnBaselineModel,
)
from app.services.prediction.predictive_validator import (
    PredictiveValidationService,
    RegimeClassifier,
)
from app.services.prediction.research_comparison import compare_reports, date_grid

_DEFAULT_CONFIG = ResearchConfig()


class _FixedPanelRegimes(RegimeClassifier):
    """Reuse the full panel's causal labels even when its regime feature is excluded."""

    def __init__(self, classifier: RegimeClassifier, panel: PanelFeatureMatrix) -> None:
        self._definition = classifier.regime_definition
        self._labels = classifier.classify_panel(panel)

    @property
    def regime_definition(self) -> RegimeDefinition:
        return self._definition

    def classify_panel(self, panel: PanelFeatureMatrix) -> dict[tuple[UUID, date], str]:
        # The service only passes the original panel or a column projection of it.
        return self._labels.copy()


class PredictionResearchService:
    def __init__(self, validator: PredictiveValidationService | None = None) -> None:
        self._validator = validator or PredictiveValidationService()

    def run(
        self,
        panel: PanelFeatureMatrix,
        walk_forward: WalkForwardConfig,
        models: Sequence[ReturnModel] | None = None,
        *,
        config: ResearchConfig = _DEFAULT_CONFIG,
        regime_classifier: RegimeClassifier | None = None,
    ) -> ResearchExperimentReport:
        """Evaluate prespecified configurations and compare each to both reference types."""
        if not walk_forward.purge_overlap:
            raise ValueError(
                "Prediction research requires purge_overlap for forward-return targets"
            )
        candidates = (
            list(models)
            if models is not None
            else [
                LinearRegressionBaselineModel(),
                RidgeRegressionBaselineModel(),
            ]
        )
        types = {model.model_config.model_type for model in candidates}
        if "zero_return" not in types:
            candidates.append(ZeroReturnBaselineModel())
        if "train_mean" not in types:
            candidates.append(TrainingMeanBaselineModel())
        candidates.sort(key=lambda model: model.model_config.model_name)
        grid, minimum_block = _research_grid(panel, config)
        regimes = _FixedPanelRegimes(regime_classifier, panel) if regime_classifier else None
        reports = tuple(
            self._validator.evaluate_suite(
                panel=panel,
                walk_forward_config=walk_forward,
                models=candidates,
                evaluation_partition=config.evaluation_partition,
                overlap_policy=config.overlap_policy,
                min_cross_section_size=config.min_cross_section_size,
                regime_classifier=regimes,
            ).values()
        )
        references = tuple(
            report
            for report in reports
            if report.model_config.model_type in ("zero_return", "train_mean")
        )
        comparisons = tuple(
            compare_reports(report, reference, config, grid, minimum_block)
            for report in reports
            for reference in references
            if report is not reference
        )
        return ResearchExperimentReport(config, reports, comparisons)

    def ablate(
        self,
        panel: PanelFeatureMatrix,
        walk_forward: WalkForwardConfig,
        model: ReturnModel,
        *,
        subsets: Mapping[str, Sequence[str]] | None = None,
        exclude_groups: Mapping[str, Sequence[str]] | None = None,
        config: ResearchConfig = _DEFAULT_CONFIG,
        regime_classifier: RegimeClassifier | None = None,
    ) -> FeatureAblationReport:
        """Compare named column projections on the original full panel's complete cases."""
        if not walk_forward.purge_overlap:
            raise ValueError(
                "Prediction research requires purge_overlap for forward-return targets"
            )
        selections = _ablation_selections(panel.feature_names, subsets or {}, exclude_groups or {})
        grid, minimum_block = _research_grid(panel, config)
        regimes = _FixedPanelRegimes(regime_classifier, panel) if regime_classifier else None
        shared_time = datetime.now(UTC)

        def validate(matrix: PanelFeatureMatrix) -> ValidationExperimentReport:
            return self._validator.validate_model(
                matrix,
                walk_forward,
                model,
                evaluation_partition=config.evaluation_partition,
                overlap_policy=config.overlap_policy,
                min_cross_section_size=config.min_cross_section_size,
                regime_classifier=regimes,
                created_at=shared_time,
            )

        full = validate(panel)
        variants = []
        for name, indices in selections:
            experiment = validate(
                replace(
                    panel,
                    feature_names=tuple(panel.feature_names[index] for index in indices),
                    feature_definitions=tuple(
                        panel.feature_definitions[index] for index in indices
                    ),
                    rows=tuple(
                        replace(
                            row,
                            feature_values=tuple(row.feature_values[index] for index in indices),
                        )
                        for row in panel.rows
                    ),
                )
            )
            variants.append(
                FeatureAblationVariant(
                    name,
                    tuple(
                        feature
                        for index, feature in enumerate(panel.feature_names)
                        if index not in indices
                    ),
                    experiment,
                    compare_reports(experiment, full, config, grid, minimum_block),
                )
            )
        return FeatureAblationReport(
            config, full, tuple(variants), len(panel.rows), panel.dropped_incomplete_feature_count
        )


def _research_grid(
    panel: PanelFeatureMatrix, config: ResearchConfig
) -> tuple[tuple[date, ...], int]:
    evidence = config.bootstrap.sessions if config.bootstrap else None
    grid, minimum = date_grid(panel, evidence.scheduled if evidence else None)
    if config.bootstrap and config.bootstrap.block_length is not None:
        if config.bootstrap.block_length < minimum:
            raise ValueError(f"Bootstrap block_length must be at least {minimum} for this panel")
    return grid, minimum


def _ablation_selections(
    features: tuple[str, ...],
    subsets: Mapping[str, Sequence[str]],
    exclude_groups: Mapping[str, Sequence[str]],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    names = subsets.keys() | exclude_groups.keys()
    if not names or subsets.keys() & exclude_groups.keys():
        raise ValueError("Provide at least one variant with a unique name")
    selected = []
    available = set(features)
    for name in sorted(names):
        items = subsets[name] if name in subsets else exclude_groups[name]
        if not name.strip() or name == "full":
            raise ValueError("Variant names must be nonempty and cannot be 'full'")
        if isinstance(items, str) or not items or len(set(items)) != len(items):
            raise ValueError(f"{name!r} requires a nonempty sequence of distinct feature names")
        if unknown := set(items) - available:
            raise ValueError(f"{name!r} contains unknown features: {sorted(unknown)}")
        included = set(items) if name in subsets else available - set(items)
        if not included:
            raise ValueError(f"{name!r} excludes every feature")
        selected.append(
            (name, tuple(i for i, feature in enumerate(features) if feature in included))
        )
    return tuple(selected)
