"""Matched model comparisons over the predictions produced by M3."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from math import fsum
from statistics import median, quantiles
from typing import Literal

from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.research import (
    FoldMetricDistribution,
    ObservationKey,
    PairedFold,
    PairedPerformance,
    PredictionCoverage,
    RegimeRobustness,
    ResearchComparison,
    ResearchConfig,
    TemporalRobustness,
)
from app.domain.prediction.validation import ValidationExperimentReport, ValidationPrediction
from app.services.prediction.metrics import (
    compute_cross_sectional_metrics,
    compute_regression_metrics,
)
from app.services.prediction.research_uncertainty import paired_uncertainty

_Pair = tuple[ValidationPrediction | None, ValidationPrediction | None]


def date_grid(
    panel: PanelFeatureMatrix, sessions: tuple[date, ...] | None = None
) -> tuple[tuple[date, ...], int]:
    # Include observed realization dates, including dates absent from the feature panel.
    grid = tuple(sorted(set(panel.observation_dates) | set(panel.realization_dates)))
    if sessions is not None and grid:
        if not set(grid).issubset(sessions):
            raise ValueError("Observations and realizations must be verified sessions")
        grid = tuple(day for day in sessions if grid[0] <= day <= grid[-1])
    positions = {day: index for index, day in enumerate(grid)}
    longest_span = max(
        (positions[row.realization_date] - positions[row.observation_date] for row in panel.rows),
        default=0,
    )
    return grid, max(panel.target_definition.horizon_bars, longest_span)


def _align(
    model: Sequence[ValidationPrediction], reference: Sequence[ValidationPrediction]
) -> list[_Pair]:
    def index(rows: Sequence[ValidationPrediction]) -> dict[ObservationKey, ValidationPrediction]:
        keyed = {(row.observation_date, row.instrument_id): row for row in rows}
        if len(keyed) != len(rows):
            raise ValueError("Duplicate prediction observation key")
        return keyed

    left, right = index(model), index(reference)
    pairs = []
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        if (
            a is not None
            and b is not None
            and (
                a.actual_return != b.actual_return
                or a.realization_date != b.realization_date
                or a.regime_label != b.regime_label
                or a.fold_index != b.fold_index
            )
        ):
            raise ValueError(f"Conflicting target, fold or regime metadata at {key}")
        pairs.append((a, b))
    return pairs


def _difference(left: float | None, right: float | None) -> float | None:
    return left - right if left is not None and right is not None else None


def _improvement(left: float | None, right: float | None) -> float | None:
    return 1 - left / right if left is not None and right else None


def _sse(rows: Sequence[ValidationPrediction]) -> float:
    return fsum(
        (float(row.predicted_return) - float(row.actual_return)) ** 2
        for row in rows
        if row.predicted_return is not None
    )


def _measure(
    pairs: Sequence[_Pair], config: ResearchConfig
) -> tuple[
    PairedPerformance, list[ValidationPrediction], list[ValidationPrediction], dict[date, float]
]:
    model, reference = [], []
    model_count = reference_count = 0
    model_ids, reference_ids, all_ids, all_dates = set(), set(), set(), set()
    for left, right in pairs:
        source = left or right
        assert source is not None
        all_ids.add(source.instrument_id)
        all_dates.add(source.observation_date)
        left = left if left is not None and left.predicted_return is not None else None
        right = right if right is not None and right.predicted_return is not None else None
        if left is not None:
            model_count += 1
            model_ids.add(left.instrument_id)
        if right is not None:
            reference_count += 1
            reference_ids.add(right.instrument_id)
        if left is not None and right is not None:
            model.append(left)
            reference.append(right)
    model_metrics = compute_regression_metrics(model)
    reference_metrics = compute_regression_metrics(reference)
    model_ic = compute_cross_sectional_metrics(
        model, min_cross_section_size=config.min_cross_section_size
    )
    reference_ic = compute_cross_sectional_metrics(
        reference, min_cross_section_size=config.min_cross_section_size
    )
    ic_differences = {
        a.observation_date: a.rank_ic - b.rank_ic
        for a, b in zip(model_ic.daily_rank_ics, reference_ic.daily_rank_ics, strict=True)
        if a.rank_ic is not None and b.rank_ic is not None
    }
    return (
        PairedPerformance(
            coverage=PredictionCoverage(len(pairs), model_count, reference_count, len(model)),
            observation_dates=len(all_dates),
            paired_dates=len({row.observation_date for row in model}),
            total_instruments=len(all_ids),
            model_instruments=len(model_ids),
            reference_instruments=len(reference_ids),
            paired_instruments=len({row.instrument_id for row in model}),
            model_metrics=model_metrics,
            reference_metrics=reference_metrics,
            mae_difference=_difference(model_metrics.mae, reference_metrics.mae),
            rmse_difference=_difference(model_metrics.rmse, reference_metrics.rmse),
            relative_mae_improvement=_improvement(model_metrics.mae, reference_metrics.mae),
            relative_rmse_improvement=_improvement(model_metrics.rmse, reference_metrics.rmse),
            reference_relative_r2_oos=_improvement(_sse(model), _sse(reference)),
            directional_accuracy_difference=_difference(
                model_metrics.directional_accuracy, reference_metrics.directional_accuracy
            ),
            model_rank_ic=model_ic.mean_rank_ic,
            reference_rank_ic=reference_ic.mean_rank_ic,
            model_rank_ic_dates=model_ic.eligible_date_count,
            reference_rank_ic_dates=reference_ic.eligible_date_count,
            common_rank_ic_dates=len(ic_differences),
            rank_ic_difference=fsum(ic_differences.values()) / len(ic_differences)
            if ic_differences
            else None,
        ),
        model,
        reference,
        ic_differences,
    )


def _temporal(
    model: ValidationExperimentReport, reference: ValidationExperimentReport, config: ResearchConfig
) -> TemporalRobustness:
    left_folds = {fold.fold_index: fold for fold in model.fold_results}
    right_folds = {fold.fold_index: fold for fold in reference.fold_results}
    folds = []
    comparable = []
    for index in sorted(left_folds.keys() | right_folds.keys()):
        left, right = left_folds.get(index), right_folds.get(index)
        if left is not None and right is not None and left.boundary != right.boundary:
            raise ValueError(f"Conflicting boundaries for fold {index}")
        source = left if left is not None else right
        assert source is not None
        pairs = _align(left.predictions if left else (), right.predictions if right else ())
        metrics, _, _, _ = _measure(pairs, config)
        fold = PairedFold(index, source.boundary, metrics)
        folds.append(fold)
        if metrics.mae_difference is not None:
            comparable.append((metrics.mae_difference, fold))

    differences = [value for value, _ in comparable]
    enough = len(differences) >= 2
    return TemporalRobustness(
        folds=tuple(folds),
        comparable_folds=len(comparable),
        status="measured" if enough else "insufficient_folds",
        distributions=(
            _distribution("mae_difference", [fold.performance.mae_difference for fold in folds]),
            _distribution("rmse_difference", [fold.performance.rmse_difference for fold in folds]),
            _distribution(
                "reference_relative_r2_oos",
                [fold.performance.reference_relative_r2_oos for fold in folds],
            ),
            _distribution(
                "directional_accuracy_difference",
                [fold.performance.directional_accuracy_difference for fold in folds],
            ),
            _distribution(
                "rank_ic_difference", [fold.performance.rank_ic_difference for fold in folds]
            ),
        ),
        fraction_outperforming=sum(delta < 0 for delta in differences) / len(differences)
        if differences
        else None,
        best_fold=min(comparable, key=lambda item: item[0])[1] if comparable else None,
        worst_fold=max(comparable, key=lambda item: item[0])[1] if comparable else None,
    )


def _distribution(metric: str, samples: list[float | None]) -> FoldMetricDistribution:
    eligible = [value for value in samples if value is not None]
    quartiles = quantiles(eligible, n=4, method="inclusive") if len(eligible) >= 2 else None
    return FoldMetricDistribution(
        metric,
        len(eligible),
        median(eligible) if eligible else None,
        quartiles[2] - quartiles[0] if quartiles else None,
    )


def compare_reports(
    model: ValidationExperimentReport,
    reference: ValidationExperimentReport,
    config: ResearchConfig,
    grid: tuple[date, ...],
    minimum_block: int,
) -> ResearchComparison:
    if (
        model.target_definition != reference.target_definition
        or model.universe != reference.universe
        or model.instrument_ids != reference.instrument_ids
        or model.dataset_start_date != reference.dataset_start_date
        or model.dataset_end_date != reference.dataset_end_date
        or model.walk_forward_config != reference.walk_forward_config
        or model.evaluation_partition != reference.evaluation_partition
        or model.overlap_policy != reference.overlap_policy
        or model.regime_definition != reference.regime_definition
    ):
        raise ValueError(
            "Paired experiments must share target, universe, dates and evaluation policy"
        )
    pairs = _align(model.out_of_sample_predictions, reference.out_of_sample_predictions)
    aggregate, left, right, ic_differences = _measure(pairs, config)
    regimes = []
    if model.regime_definition is not None:
        by_regime: dict[str | None, list[_Pair]] = defaultdict(list)
        for pair in pairs:
            row = pair[0] or pair[1]
            assert row is not None
            by_regime[row.regime_label].append(pair)
        for label in sorted(by_regime, key=lambda label: label or ""):
            performance, _, _, _ = _measure(by_regime[label], config)
            regime_status: Literal["unclassified", "measured", "insufficient_dates"] = (
                "unclassified"
                if label is None
                else "measured"
                if performance.paired_dates >= config.min_regime_dates
                else "insufficient_dates"
            )
            regimes.append(RegimeRobustness(label, regime_status, performance))

    uncertainty = None
    if config.bootstrap is not None:
        block = config.bootstrap.block_length or minimum_block
        dates = [row.observation_date for pair in pairs for row in pair if row is not None]
        calendar = (
            grid[bisect_left(grid, min(dates)) : bisect_right(grid, max(dates))] if dates else ()
        )
        uncertainty = paired_uncertainty(
            left, right, ic_differences, calendar, block, config.bootstrap
        )
    return ResearchComparison(
        model.model_config.model_name,
        reference.model_config.model_name,
        aggregate,
        _temporal(model, reference, config),
        tuple(regimes),
        uncertainty,
    )
