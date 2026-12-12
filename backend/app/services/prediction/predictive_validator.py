"""Walk-forward, leakage-safe predictive validation pipeline for M3."""

from __future__ import annotations

import math
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID, uuid4

import numpy as np

from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.validation import (
    EvaluationPartition,
    FoldValidationResult,
    OverlapPolicy,
    RegimeDefinition,
    RegimeEvaluation,
    ValidationExperimentReport,
    ValidationPrediction,
)
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.dataset_splitter import PanelDatasetValidator
from app.services.prediction.metrics import (
    compute_cross_sectional_metrics,
    compute_regression_metrics,
)
from app.services.prediction.ml_dataset_adapter import _rows_to_numpy_arrays
from app.services.prediction.models import FittedReturnModel, ReturnModel
from app.services.prediction.standard_scaler import FittedStandardScaler
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter


class RegimeClassifier(ABC):
    """Observation-date regime labeler using strictly historical information only."""

    @property
    @abstractmethod
    def regime_definition(self) -> RegimeDefinition: ...

    @abstractmethod
    def classify_panel(
        self,
        panel: PanelFeatureMatrix,
    ) -> dict[tuple[UUID, date], str]: ...


class TrailingReturnRegimeClassifier(RegimeClassifier):
    """Classify each observation date strictly from an existing historical trailing feature.

    Labels cross-sectional dates as ``"positive_trailing_trend"`` when the
    cross-sectional mean of ``feature_name`` across instruments on that
    ``observation_date`` is ``>= threshold``, and ``"negative_trailing_trend"``
    when ``< threshold``. Because ``PanelFeatureMatrix`` features are computed
    from ``bars <= observation_date``, zero future information influences regime
    assignments.
    """

    def __init__(self, feature_name: str, threshold: float = 0.0) -> None:
        if not isinstance(feature_name, str) or not feature_name.strip():
            raise ValueError("feature_name must be non-empty")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise TypeError("threshold must be numeric")
        if not math.isfinite(float(threshold)):
            raise ValueError("threshold must be finite")
        self._feature_name = feature_name.strip()
        self._threshold = float(threshold)
        self._definition = RegimeDefinition(
            name="trailing_cross_sectional_trend",
            description=(
                "Point-in-time cross-sectional regime comparing the date-level mean of "
                f"historical feature '{self._feature_name}' against threshold {self._threshold}."
            ),
            lookback_feature_name=self._feature_name,
            thresholds=(("threshold", f"{self._threshold:g}"),),
        )

    @property
    def regime_definition(self) -> RegimeDefinition:
        return self._definition

    def classify_panel(
        self,
        panel: PanelFeatureMatrix,
    ) -> dict[tuple[UUID, date], str]:
        if self._feature_name not in panel.feature_names:
            raise ValueError(
                f"Regime feature '{self._feature_name}' not found in panel feature_names: "
                f"{panel.feature_names}"
            )
        col_idx = panel.feature_names.index(self._feature_name)
        by_date: dict[date, list[DatasetRow]] = {}
        for row in panel.rows:
            by_date.setdefault(row.observation_date, []).append(row)

        labels: dict[tuple[UUID, date], str] = {}
        for obs_date, rows in by_date.items():
            mean_val = sum(float(r.feature_values[col_idx]) for r in rows) / len(rows)
            label = (
                "positive_trailing_trend"
                if mean_val >= self._threshold
                else "negative_trailing_trend"
            )
            for r in rows:
                labels[(r.instrument_id, obs_date)] = label
        return labels


def _float_to_optional_decimal(val: float) -> Decimal | None:
    if not math.isfinite(val):
        return None
    return Decimal(str(val))


def _software_version_metadata() -> tuple[tuple[str, str], ...]:
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return (
        ("numpy", str(np.__version__)),
        ("python", py_ver),
    )


class PredictiveValidationService:
    """Runs leakage-free walk-forward model training and evaluation over M2 panels."""

    def __init__(
        self,
        walk_forward_splitter: WalkForwardSplitter | None = None,
    ) -> None:
        self._splitter = walk_forward_splitter or WalkForwardSplitter()
        self._panel_validator = PanelDatasetValidator()

    @property
    def splitter(self) -> WalkForwardSplitter:
        return self._splitter

    def validate_model(
        self,
        panel: PanelFeatureMatrix,
        walk_forward_config: WalkForwardConfig,
        model: ReturnModel,
        *,
        evaluation_partition: EvaluationPartition = "val",
        overlap_policy: OverlapPolicy = "earliest_fold",
        min_cross_section_size: int = 3,
        regime_classifier: RegimeClassifier | None = None,
        validation_fit: Callable[
            [np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]], FittedReturnModel
        ]
        | None = None,
        experiment_id: UUID | None = None,
        created_at: datetime | None = None,
    ) -> ValidationExperimentReport:
        """Train and evaluate ``model`` independently across purged M2 walk-forward folds."""
        if not isinstance(model, ReturnModel):
            raise TypeError(f"model must be a ReturnModel instance, got {type(model).__name__}")
        if evaluation_partition not in ("val", "test"):
            raise ValueError(
                f"evaluation_partition must be 'val' or 'test', got {evaluation_partition!r}"
            )
        if overlap_policy not in ("earliest_fold", "latest_fold", "error"):
            raise ValueError(
                f"overlap_policy must be 'earliest_fold', 'latest_fold', or 'error', got {overlap_policy!r}"
            )
        if regime_classifier is not None and not isinstance(regime_classifier, RegimeClassifier):
            raise TypeError(
                f"regime_classifier must be a RegimeClassifier or None, got {type(regime_classifier).__name__}"
            )

        resolved_created_at = created_at if created_at is not None else datetime.now(UTC)
        if resolved_created_at.tzinfo is None:
            raise ValueError("created_at must be a timezone-aware datetime")
        resolved_experiment_id = experiment_id if experiment_id is not None else uuid4()

        self._panel_validator.validate(panel)
        wf_result = self._splitter.split_panel(panel, walk_forward_config)
        num_features = len(panel.feature_names)

        regime_labels: dict[tuple[UUID, date], str] = {}
        regime_def: RegimeDefinition | None = None
        if regime_classifier is not None:
            regime_def = regime_classifier.regime_definition
            regime_labels = regime_classifier.classify_panel(panel)

        fold_results: list[FoldValidationResult] = []
        for fold in wf_result.folds:
            X_train_raw, y_train = _rows_to_numpy_arrays(
                fold.train_rows, num_features, f"fold_{fold.fold_index}_train"
            )
            eval_rows = fold.val_rows if evaluation_partition == "val" else fold.test_rows
            X_eval_raw, _ = _rows_to_numpy_arrays(
                eval_rows, num_features, f"fold_{fold.fold_index}_{evaluation_partition}"
            )

            # Leakage firewall: fit preprocessing & model exclusively on fold.train_rows
            scaler = FittedStandardScaler.fit_array(
                X_train_raw,
                feature_names=panel.feature_names,
                feature_definitions=panel.feature_definitions,
            )
            X_train_scaled = scaler.transform_features(
                X_train_raw, panel.feature_names, panel.feature_definitions
            )
            X_eval_scaled = scaler.transform_features(
                X_eval_raw, panel.feature_names, panel.feature_definitions
            )

            if validation_fit is None:
                fitted_model = model.fit(X_train_scaled, y_train, panel.feature_names)
            else:
                if evaluation_partition != "test" or not walk_forward_config.purge_overlap:
                    raise ValueError("Validation selection requires purged test evaluation")
                X_val, y_val = _rows_to_numpy_arrays(fold.val_rows, num_features, "validation")
                X_val_scaled = scaler.transform_features(
                    X_val, panel.feature_names, panel.feature_definitions
                )
                fitted_model = validation_fit(
                    X_train_scaled, y_train, X_val_scaled, y_val, panel.feature_names
                )
            raw_preds = fitted_model.predict(X_eval_scaled)
            if raw_preds.shape != (len(eval_rows),):
                raise ValueError(
                    f"Model {model.model_config.model_name!r} returned shape {raw_preds.shape}, "
                    f"expected ({len(eval_rows)},)"
                )

            fold_preds: list[ValidationPrediction] = []
            for row, raw_val in zip(eval_rows, raw_preds, strict=True):
                fold_preds.append(
                    ValidationPrediction(
                        fold_index=fold.fold_index,
                        instrument_id=row.instrument_id,
                        observation_date=row.observation_date,
                        realization_date=row.realization_date,
                        actual_return=row.target_value,
                        predicted_return=_float_to_optional_decimal(float(raw_val)),
                        regime_label=regime_labels.get((row.instrument_id, row.observation_date)),
                    )
                )

            fold_reg = compute_regression_metrics(fold_preds)
            fold_cs = compute_cross_sectional_metrics(
                fold_preds, min_cross_section_size=min_cross_section_size
            )
            fold_results.append(
                FoldValidationResult(
                    fold_index=fold.fold_index,
                    boundary=fold.boundary,
                    train_sample_count=len(fold.train_rows),
                    validation_sample_count=len(eval_rows),
                    scaler_means=tuple(float(x) for x in scaler.means),
                    scaler_scales=tuple(float(x) for x in scaler.scales),
                    fitted_parameters=fitted_model.fitted_parameters,
                    predictions=tuple(fold_preds),
                    regression_metrics=fold_reg,
                    cross_sectional_metrics=fold_cs,
                )
            )

        agg_preds, dropped_duplicates = self._resolve_overlapping_predictions(
            fold_results, overlap_policy=overlap_policy
        )
        agg_reg = compute_regression_metrics(agg_preds)
        agg_cs = compute_cross_sectional_metrics(
            agg_preds, min_cross_section_size=min_cross_section_size
        )

        regime_evals: list[RegimeEvaluation] = []
        if regime_def is not None:
            by_regime: dict[str, list[ValidationPrediction]] = {}
            for pred in agg_preds:
                if pred.regime_label is not None:
                    by_regime.setdefault(pred.regime_label, []).append(pred)
            for label in sorted(by_regime.keys()):
                subset = by_regime[label]
                regime_evals.append(
                    RegimeEvaluation(
                        regime_label=label,
                        regression_metrics=compute_regression_metrics(subset),
                        cross_sectional_metrics=compute_cross_sectional_metrics(
                            subset, min_cross_section_size=min_cross_section_size
                        ),
                    )
                )

        evaluated_inst_ids = tuple(
            sorted({p.instrument_id for p in agg_preds if p.predicted_return is not None})
        )
        return ValidationExperimentReport(
            experiment_id=resolved_experiment_id,
            created_at=resolved_created_at,
            model_config=model.model_config,
            feature_names=panel.feature_names,
            feature_definitions=panel.feature_definitions,
            target_definition=panel.target_definition,
            universe=panel.universe,
            instrument_ids=panel.instrument_ids,
            dataset_start_date=panel.rows[0].observation_date,
            dataset_end_date=panel.rows[-1].observation_date,
            walk_forward_config=walk_forward_config,
            evaluation_partition=evaluation_partition,
            overlap_policy=overlap_policy,
            preprocessing_config=(
                ("scaler", "StandardScaler"),
                ("ddof", "0"),
                ("fit_scope", "per_fold_train_only"),
            ),
            regime_definition=regime_def,
            software_versions=_software_version_metadata(),
            folds_attempted=wf_result.folds_attempted,
            folds_skipped=wf_result.folds_skipped,
            skipped_fold_records=wf_result.skipped_fold_records,
            fold_results=tuple(fold_results),
            out_of_sample_predictions=agg_preds,
            duplicate_oos_observations_dropped=dropped_duplicates,
            aggregate_regression_metrics=agg_reg,
            aggregate_cross_sectional_metrics=agg_cs,
            regime_evaluations=tuple(regime_evals),
            evaluated_instrument_ids=evaluated_inst_ids,
        )

    def evaluate_suite(
        self,
        panel: PanelFeatureMatrix,
        walk_forward_config: WalkForwardConfig,
        models: Sequence[ReturnModel],
        *,
        evaluation_partition: EvaluationPartition = "val",
        overlap_policy: OverlapPolicy = "earliest_fold",
        min_cross_section_size: int = 3,
        regime_classifier: RegimeClassifier | None = None,
        created_at: datetime | None = None,
    ) -> dict[str, ValidationExperimentReport]:
        """Run deterministic validation across multiple baseline models over the same panel."""
        if isinstance(models, (str, bytes)) or not isinstance(models, Sequence):
            raise TypeError("models must be a sequence of ReturnModel")
        if not models:
            raise ValueError("models sequence cannot be empty")
        reports: dict[str, ValidationExperimentReport] = {}
        shared_ts = created_at if created_at is not None else datetime.now(UTC)
        for model in models:
            name = model.model_config.model_name
            if name in reports:
                raise ValueError(f"Duplicate model_name in baseline suite: {name!r}")
            reports[name] = self.validate_model(
                panel=panel,
                walk_forward_config=walk_forward_config,
                model=model,
                evaluation_partition=evaluation_partition,
                overlap_policy=overlap_policy,
                min_cross_section_size=min_cross_section_size,
                regime_classifier=regime_classifier,
                created_at=shared_ts,
            )
        return reports

    @staticmethod
    def _resolve_overlapping_predictions(
        fold_results: Sequence[FoldValidationResult],
        *,
        overlap_policy: OverlapPolicy,
    ) -> tuple[tuple[ValidationPrediction, ...], int]:
        by_key: dict[tuple[UUID, date], ValidationPrediction] = {}
        duplicates = 0
        for fold in fold_results:
            for pred in fold.predictions:
                key = (pred.instrument_id, pred.observation_date)
                if key not in by_key:
                    by_key[key] = pred
                else:
                    duplicates += 1
                    if overlap_policy == "error":
                        raise ValueError(
                            f"Overlapping out-of-sample observation {key} encountered in fold "
                            f"{pred.fold_index} (already evaluated in fold {by_key[key].fold_index}); "
                            "set overlap_policy='earliest_fold' or 'latest_fold' or increase step_size."
                        )
                    if overlap_policy == "latest_fold":
                        by_key[key] = pred

        ordered = tuple(
            sorted(by_key.values(), key=lambda p: (p.observation_date, p.instrument_id))
        )
        return ordered, duplicates
