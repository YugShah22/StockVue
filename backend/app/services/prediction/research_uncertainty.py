"""Moving-block bootstrap over the panel's chronological date grid."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from itertools import pairwise

import numpy as np

from app.domain.prediction.research import (
    BootstrapInterval,
    DateBlockBootstrapConfig,
    PairedUncertainty,
)
from app.domain.prediction.validation import ValidationPrediction


def paired_uncertainty(
    model: Sequence[ValidationPrediction],
    reference: Sequence[ValidationPrediction],
    daily_ic_differences: Mapping[date, float],
    calendar: tuple[date, ...],
    block_length: int,
    config: DateBlockBootstrapConfig,
) -> PairedUncertainty:
    """Bootstrap additive daily sufficient statistics, keeping every date's rows together."""
    losses: dict[date, list[list[float]]] = defaultdict(list)
    for left, right in zip(model, reference, strict=True):
        assert left.predicted_return is not None and right.predicted_return is not None
        model_error = float(left.predicted_return) - float(left.actual_return)
        reference_error = float(right.predicted_return) - float(right.actual_return)
        losses[left.observation_date].append(
            [abs(model_error) - abs(reference_error), model_error**2, reference_error**2, 1]
        )

    # Keep unavailable dates in the grid so gaps do not become adjacent observations.
    daily = np.zeros((len(calendar), 6), dtype=np.float64)
    for index, day in enumerate(calendar):
        if day in losses:
            daily[index, :4] = np.sum(losses[day], axis=0)
        if day in daily_ic_differences:
            daily[index, 4:] = (daily_ic_differences[day], 1)

    error_dates, rank_dates = len(losses), len(daily_ic_differences)
    mae = rmse = _unavailable(error_dates)
    rank_ic = _unavailable(rank_dates)
    # A conservative data floor, not a significance criterion.
    min_dates = 5 * block_length
    # Without an exchange calendar, a skipped weekday may be a missing session.
    continuous = all(
        previous < current and np.busday_count(previous + timedelta(days=1), current) == 0
        for previous, current in pairwise(calendar)
    )
    if config.sessions is not None and calendar:
        continuous = calendar == tuple(
            day for day in config.sessions.scheduled if calendar[0] <= day <= calendar[-1]
        )
    errors_ready = error_dates >= min_dates
    ranks_ready = rank_dates >= min_dates
    if errors_ready and (not continuous or not np.all(daily[:, 3] > 0)):
        mae = rmse = BootstrapInterval("discontinuous_dates", error_dates)
        errors_ready = False
    if ranks_ready and (not continuous or not np.all(daily[:, 5] > 0)):
        rank_ic = BootstrapInterval("discontinuous_dates", rank_dates)
        ranks_ready = False
    if errors_ready or ranks_ready:
        sums = _moving_block_sums(daily, block_length, config)
        if errors_ready:
            valid = sums[:, 3] > 0
            denom = sums[valid, 3]
            mae = _interval(sums[valid, 0] / denom, error_dates, config)
            rmse = _interval(
                np.sqrt(sums[valid, 1] / denom) - np.sqrt(sums[valid, 2] / denom),
                error_dates,
                config,
            )
        if ranks_ready:
            valid = sums[:, 5] > 0
            rank_ic = _interval(sums[valid, 4] / sums[valid, 5], rank_dates, config)
    return PairedUncertainty(block_length, len(calendar), mae, rmse, rank_ic)


def _moving_block_sums(
    daily: np.ndarray, block_length: int, config: DateBlockBootstrapConfig
) -> np.ndarray:
    date_count, columns = daily.shape
    full_blocks, remainder = divmod(date_count, block_length)
    prefix = np.vstack((np.zeros((1, columns)), np.cumsum(daily, axis=0)))
    rng = np.random.default_rng(config.seed)
    sums = np.empty((config.resamples, columns))
    for index in range(config.resamples):
        starts = rng.integers(0, date_count - block_length + 1, size=full_blocks + bool(remainder))
        blocks = starts[:full_blocks]
        total = (prefix[blocks + block_length] - prefix[blocks]).sum(axis=0)
        if remainder:
            tail = starts[-1]
            total += prefix[tail + remainder] - prefix[tail]
        sums[index] = total
    return sums


def _unavailable(eligible_dates: int) -> BootstrapInterval:
    return BootstrapInterval(
        "insufficient_dates" if eligible_dates else "undefined", eligible_dates
    )


def _interval(
    draws: np.ndarray, eligible_dates: int, config: DateBlockBootstrapConfig
) -> BootstrapInterval:
    if len(draws) != config.resamples:
        return BootstrapInterval("insufficient_dates", eligible_dates)
    tail = (1 - config.confidence_level) / 2
    lower, upper = np.quantile(draws, (tail, 1 - tail))
    return BootstrapInterval("estimated", eligible_dates, float(lower), float(upper))
