"""Point-in-time index universe filtering abstractions for dataset construction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from uuid import UUID

from app.core.exceptions import DataNotFoundError
from app.domain.entities.index_constituent import normalize_index_code
from app.domain.enums.index_code import IndexCode
from app.domain.repositories.index_constituent_repository import IndexConstituentRepository


@dataclass(frozen=True)
class UniverseFilter:
    """Explicit point-in-time index membership constraint for dataset construction.

    Attributes:
        index_code: Target index identifier (for example ``IndexCode.NIFTY_50``).
        knowledge_cutoff: Optional timezone-aware cutoff constraining visible
            membership assertions to ``recorded_at <= knowledge_cutoff``.
    """

    index_code: IndexCode
    knowledge_cutoff: datetime | None = None

    def __post_init__(self) -> None:
        normalized = normalize_index_code(self.index_code)
        object.__setattr__(self, "index_code", normalized)

        if self.knowledge_cutoff is not None:
            if not isinstance(self.knowledge_cutoff, datetime):
                raise TypeError(
                    f"knowledge_cutoff must be a datetime instance, got {type(self.knowledge_cutoff).__name__}"
                )
            if self.knowledge_cutoff.tzinfo is None:
                raise ValueError("knowledge_cutoff must be a timezone-aware datetime")


def coerce_universe_filter(universe: UniverseFilter | IndexCode | str) -> UniverseFilter:
    """Coerce an ``IndexCode`` or string identifier into a ``UniverseFilter``."""
    if isinstance(universe, UniverseFilter):
        return universe
    return UniverseFilter(index_code=normalize_index_code(universe))


class UniverseSelector:
    """Evaluates point-in-time historical index constituent eligibility.

    Designed for both single-instrument dataset construction and future
    multi-instrument cross-sectional panel datasets without embedding
    membership logic inside ``DatasetBuilder``.
    """

    def __init__(self, index_constituent_repository: IndexConstituentRepository) -> None:
        if not isinstance(index_constituent_repository, IndexConstituentRepository):
            raise TypeError(
                "index_constituent_repository must be an IndexConstituentRepository instance, "
                f"got {type(index_constituent_repository).__name__}"
            )
        self._repository = index_constituent_repository

    @property
    def repository(self) -> IndexConstituentRepository:
        return self._repository

    def ensure_history_available(
        self, universe: UniverseFilter | IndexCode | str
    ) -> UniverseFilter:
        resolved = coerce_universe_filter(universe)
        if not self._repository.has_any_history(
            resolved.index_code,
            knowledge_cutoff=resolved.knowledge_cutoff,
        ):
            cutoff_detail = (
                f" at knowledge_cutoff={resolved.knowledge_cutoff.isoformat()}"
                if resolved.knowledge_cutoff is not None
                else ""
            )
            raise DataNotFoundError(
                f"No constituent membership history exists for index "
                f"{resolved.index_code.value!r}{cutoff_detail}. "
                "Ingest verified historical constituent records before constructing "
                "universe-filtered datasets."
            )
        return resolved

    def filter_observation_dates(
        self,
        instrument_id: UUID,
        observation_dates: Sequence[date],
        universe: UniverseFilter | IndexCode | str,
    ) -> list[date]:
        """Return the subset of ``observation_dates`` where ``instrument_id`` was an active member."""
        resolved = self.ensure_history_available(universe)
        periods = self._repository.get_for_instrument(
            resolved.index_code,
            instrument_id,
            include_superseded=(resolved.knowledge_cutoff is not None),
        )
        return [
            obs_date
            for obs_date in observation_dates
            if any(p.is_active_as_of(obs_date, resolved.knowledge_cutoff) for p in periods)
        ]

    def get_members_as_of(
        self,
        market_date: date,
        universe: UniverseFilter | IndexCode | str,
    ) -> tuple[UUID, ...]:
        """Return deterministic sorted active constituent instrument IDs on ``market_date``."""
        resolved = self.ensure_history_available(universe)
        active = self._repository.get_constituents_as_of(
            resolved.index_code,
            market_date,
            knowledge_cutoff=resolved.knowledge_cutoff,
        )
        return tuple(sorted({c.instrument_id for c in active}))

    def get_candidate_members(
        self,
        start_date: date,
        end_date: date,
        universe: UniverseFilter | IndexCode | str,
    ) -> tuple[UUID, ...]:
        """Return sorted unique constituent IDs with any membership interval overlapping ``[start_date, end_date]``."""
        if isinstance(start_date, datetime) or not isinstance(start_date, date):
            raise TypeError(f"start_date must be a date instance, got {type(start_date).__name__}")
        if isinstance(end_date, datetime) or not isinstance(end_date, date):
            raise TypeError(f"end_date must be a date instance, got {type(end_date).__name__}")
        if start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        resolved = self.ensure_history_available(universe)
        changes = self._repository.get_membership_changes(
            resolved.index_code,
            start_date,
            end_date,
            knowledge_cutoff=resolved.knowledge_cutoff,
        )
        # Keep only half-open intervals [effective_from, effective_to) that actually overlap [start_date, end_date]
        overlapping = [
            c.instrument_id
            for c in changes
            if c.effective_from <= end_date
            and (c.effective_to is None or c.effective_to > start_date)
        ]
        return tuple(sorted(set(overlapping)))
