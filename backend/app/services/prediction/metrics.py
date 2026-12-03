"""Deterministic regression and cross-sectional return prediction metrics (M3)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from uuid import UUID

import numpy as np

from app.domain.prediction.validation import (
    CrossSectionalMetrics,
    DailyRankIC,
    RegressionMetrics,
    ValidationPrediction,
)


def _rank_average_ties(values: np.ndarray) -> np.ndarray:
    """Compute 1-based fractional ranks with exact averaging on ties."""
    n = values.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    """Return exact tie-aware Spearman rank correlation, or ``None`` if undefined."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("spearman_rank_correlation inputs must be 1D arrays")
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("spearman_rank_correlation inputs must have equal length")

    valid_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_valid = x_arr[valid_mask]
    y_valid = y_arr[valid_mask]
    if x_valid.shape[0] < 2:
        return None

    rx = _rank_average_ties(x_valid)
    ry = _rank_average_ties(y_valid)
    dx = rx - np.mean(rx, dtype=np.float64)
    dy = ry - np.mean(ry, dtype=np.float64)
    denom_sq = float(np.dot(dx, dx)) * float(np.dot(dy, dy))
    if denom_sq <= 0.0:
        return None

    corr = float(np.dot(dx, dy) / math.sqrt(denom_sq))
    return float(max(-1.0, min(1.0, corr)))


def compute_regression_metrics_from_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> RegressionMetrics:
    """Compute regression metrics from numeric arrays; undefined stats yield ``None``."""
    actual = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if actual.ndim != 1 or pred.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays")
    if actual.shape[0] != pred.shape[0]:
        raise ValueError("y_true and y_pred must have equal length")
    if not bool(np.all(np.isfinite(actual))):
        raise ValueError("y_true contains non-finite values")

    total = int(actual.shape[0])
    if total == 0:
        return RegressionMetrics(
            total_observations=0,
            evaluated_count=0,
            missing_prediction_count=0,
            coverage=None,
            mae=None,
            rmse=None,
            r2=None,
            mean_actual=None,
            mean_predicted=None,
            prediction_bias=None,
            directional_accuracy=None,
        )

    valid_mask = np.isfinite(pred)
    evaluated = int(np.sum(valid_mask))
    missing = total - evaluated
    coverage = float(evaluated / total)

    if evaluated == 0:
        return RegressionMetrics(
            total_observations=total,
            evaluated_count=0,
            missing_prediction_count=missing,
            coverage=coverage,
            mae=None,
            rmse=None,
            r2=None,
            mean_actual=None,
            mean_predicted=None,
            prediction_bias=None,
            directional_accuracy=None,
        )

    a_val = actual[valid_mask]
    p_val = pred[valid_mask]
    errors = p_val - a_val

    mae = float(np.mean(np.abs(errors), dtype=np.float64))
    rmse = float(math.sqrt(float(np.mean(errors * errors, dtype=np.float64))))
    mean_actual = float(np.mean(a_val, dtype=np.float64))
    mean_predicted = float(np.mean(p_val, dtype=np.float64))
    prediction_bias = float(mean_predicted - mean_actual)

    r2: float | None = None
    if evaluated >= 2 and not bool(np.all(a_val == a_val[0])):
        centered_actual = a_val - mean_actual
        ss_tot = float(np.dot(centered_actual, centered_actual))
        scale = max(1.0, float(np.dot(a_val, a_val)))
        if ss_tot > 1e-24 * scale:
            ss_res = float(np.dot(errors, errors))
            r2 = float(1.0 - (ss_res / ss_tot))

    signs_match = (
        ((p_val > 0.0) & (a_val > 0.0))
        | ((p_val < 0.0) & (a_val < 0.0))
        | ((p_val == 0.0) & (a_val == 0.0))
    )
    directional_accuracy = float(np.mean(signs_match, dtype=np.float64))

    return RegressionMetrics(
        total_observations=total,
        evaluated_count=evaluated,
        missing_prediction_count=missing,
        coverage=coverage,
        mae=mae,
        rmse=rmse,
        r2=r2,
        mean_actual=mean_actual,
        mean_predicted=mean_predicted,
        prediction_bias=prediction_bias,
        directional_accuracy=directional_accuracy,
    )


def compute_regression_metrics(
    predictions: Sequence[ValidationPrediction],
) -> RegressionMetrics:
    """Compute primary and secondary regression metrics over ``ValidationPrediction`` rows."""
    actuals = np.array([float(p.actual_return) for p in predictions], dtype=np.float64)
    preds = np.array(
        [
            float(p.predicted_return) if p.predicted_return is not None else math.nan
            for p in predictions
        ],
        dtype=np.float64,
    )
    return compute_regression_metrics_from_arrays(actuals, preds)


def compute_cross_sectional_metrics(
    predictions: Sequence[ValidationPrediction],
    *,
    min_cross_section_size: int = 3,
) -> CrossSectionalMetrics:
    """Compute per-date Spearman Rank IC and aggregate cross-sectional summary."""
    if isinstance(min_cross_section_size, bool) or not isinstance(min_cross_section_size, int):
        raise TypeError("min_cross_section_size must be an integer")
    if min_cross_section_size < 2:
        raise ValueError("min_cross_section_size must be >= 2")

    by_date: dict[date, list[tuple[UUID, float, float]]] = {}
    all_dates: set[date] = set()
    for row in predictions:
        all_dates.add(row.observation_date)
        if row.predicted_return is not None:
            by_date.setdefault(row.observation_date, []).append(
                (row.instrument_id, float(row.predicted_return), float(row.actual_return))
            )

    daily_ics: list[DailyRankIC] = []
    eligible_ics: list[float] = []
    eligible_instruments: set[UUID] = set()
    for obs_date in sorted(all_dates):
        pairs = by_date.get(obs_date, [])
        if len(pairs) < min_cross_section_size:
            daily_ics.append(
                DailyRankIC(
                    observation_date=obs_date,
                    instrument_count=len(pairs),
                    rank_ic=None,
                )
            )
            continue

        preds_d = np.array([p[1] for p in pairs], dtype=np.float64)
        acts_d = np.array([p[2] for p in pairs], dtype=np.float64)
        ic = spearman_rank_correlation(preds_d, acts_d)
        daily_ics.append(
            DailyRankIC(
                observation_date=obs_date,
                instrument_count=len(pairs),
                rank_ic=ic,
            )
        )
        if ic is not None:
            eligible_ics.append(ic)
            eligible_instruments.update(p[0] for p in pairs)

    mean_ic: float | None = None
    ic_std: float | None = None
    ic_ir: float | None = None
    if eligible_ics:
        ic_arr = np.array(eligible_ics, dtype=np.float64)
        mean_ic = float(np.mean(ic_arr, dtype=np.float64))
        if len(eligible_ics) >= 2:
            if bool(np.all(ic_arr == ic_arr[0])):
                ic_std = 0.0
            else:
                ic_std = float(np.std(ic_arr, ddof=1, dtype=np.float64))
                if ic_std > 1e-15 * max(1.0, abs(mean_ic)):
                    ic_ir = float(mean_ic / ic_std)

    return CrossSectionalMetrics(
        min_cross_section_size=min_cross_section_size,
        total_observation_dates=len(all_dates),
        eligible_date_count=len(eligible_ics),
        unique_instrument_count=len(eligible_instruments),
        mean_rank_ic=mean_ic,
        rank_ic_std=ic_std,
        rank_ic_ir=ic_ir,
        daily_rank_ics=tuple(daily_ics),
    )
