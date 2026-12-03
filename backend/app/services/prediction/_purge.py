"""Shared purge-and-embargo logic for leakage-safe chronological splitting.

Both :class:`~app.services.prediction.dataset_splitter.DatasetSplitter` and
:class:`~app.services.prediction.walk_forward_splitter.WalkForwardSplitter`
use :func:`_apply_purge_and_embargo` to ensure a consistent purge condition
across all splitting strategies.

Purge Condition
---------------
A row at the head of a later partition is purged when::

    row.observation_date < max_prior_realization_date

Equality (``row.observation_date == max_prior_realization_date``) is **not**
purged — the target interval ``(observation_date, realization_date]`` is
half-open; equality means the observation is on the boundary but does not
overlap the prior segment's target interval.

Only rows at the **head** of the segment are purged (the first contiguous block
satisfying the condition).  A row interior to the segment with an
``observation_date`` earlier than ``max_prior_realization_date`` is not
separately removed.
"""

from __future__ import annotations

from datetime import date

from app.domain.prediction.dataset import DatasetRow


def _apply_purge_and_embargo(
    segment: tuple[DatasetRow, ...],
    max_prior_realization_date: date,
    purge_overlap: bool,
    embargo_bars: int,
) -> tuple[tuple[DatasetRow, ...], int, int]:
    """Apply target-interval purging and embargo to the head of *segment*.

    Parameters
    ----------
    segment:
        Raw chronologically ordered rows to process.
    max_prior_realization_date:
        The maximum ``realization_date`` across all rows of the preceding
        split(s).  Any row in *segment* whose ``observation_date`` is strictly
        before this date overlaps with a prior target interval.
    purge_overlap:
        When ``True``, rows whose ``observation_date`` is strictly less than
        ``max_prior_realization_date`` are removed from the head.
    embargo_bars:
        Number of additional rows to remove after purging.

    Returns
    -------
    kept : tuple[DatasetRow, ...]
        Remaining rows after purging and embargo.
    purged_count : int
        Number of rows removed by purging.
    embargoed_count : int
        Number of rows removed by embargo (after purging, counted separately).
    """
    purged_count = 0
    embargoed_count = 0

    remaining = segment

    if purge_overlap:
        cut = 0
        for row in remaining:
            # Strictly less-than: target interval (observation_date, realization_date] is half-open.
            # Equality (row.observation_date == max_prior_realization_date) is NOT an overlap.
            if row.observation_date < max_prior_realization_date:
                cut += 1
            else:
                break
        purged_count = cut
        remaining = remaining[cut:]

    if embargo_bars > 0 and remaining:
        embargo_cut = min(embargo_bars, len(remaining))
        embargoed_count = embargo_cut
        remaining = remaining[embargo_cut:]

    return remaining, purged_count, embargoed_count


def _apply_purge_and_embargo_by_date(
    segment: tuple[DatasetRow, ...],
    max_prior_realization_date: date,
    purge_overlap: bool,
    embargo_bars: int,
) -> tuple[tuple[DatasetRow, ...], int, int]:
    """Apply date-aligned purging and embargo across multi-instrument panel rows.

    Unlike single-instrument :func:`_apply_purge_and_embargo`, embargo counts distinct
    cross-sectional observation dates rather than individual stock-rows so an
    embargo cannot split a trading day partway across constituents.
    """
    purged_count = 0
    embargoed_count = 0
    remaining = segment

    if purge_overlap and remaining:
        cut = 0
        for row in remaining:
            if row.observation_date < max_prior_realization_date:
                cut += 1
            else:
                break
        purged_count = cut
        remaining = remaining[cut:]

    if embargo_bars > 0 and remaining:
        seen_dates: list[date] = []
        last_seen: date | None = None
        cut_idx = len(remaining)
        for idx, row in enumerate(remaining):
            if row.observation_date != last_seen:
                if len(seen_dates) >= embargo_bars:
                    cut_idx = idx
                    break
                seen_dates.append(row.observation_date)
                last_seen = row.observation_date
        embargoed_count = cut_idx
        remaining = remaining[cut_idx:]

    return remaining, purged_count, embargoed_count
