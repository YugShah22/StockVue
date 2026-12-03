"""Domain repository interface for historical index constituent membership."""

from abc import ABC, abstractmethod
from datetime import date, datetime
from uuid import UUID

from app.domain.entities.index_constituent import IndexConstituent
from app.domain.enums.index_code import IndexCode


class IndexConstituentRepository(ABC):
    @abstractmethod
    def add(self, constituent: IndexConstituent) -> None:
        """Persist a new index constituent membership period."""
        raise NotImplementedError

    @abstractmethod
    def get_by_id(self, constituent_id: UUID) -> IndexConstituent | None:
        """Retrieve a specific membership assertion by ID."""
        raise NotImplementedError

    @abstractmethod
    def get_for_instrument(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        *,
        include_superseded: bool = False,
    ) -> list[IndexConstituent]:
        """Retrieve membership periods for an instrument within an index."""
        raise NotImplementedError

    @abstractmethod
    def get_constituents_as_of(
        self,
        index_code: IndexCode,
        market_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        """Retrieve all constituents active on ``market_date`` under ``[effective_from, effective_to)``."""
        raise NotImplementedError

    @abstractmethod
    def get_membership_changes(
        self,
        index_code: IndexCode,
        start_date: date,
        end_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        """Retrieve membership periods overlapping or transitioning within ``[start_date, end_date]``."""
        raise NotImplementedError

    @abstractmethod
    def has_any_history(
        self,
        index_code: IndexCode,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> bool:
        """Return True iff at least one visible membership assertion exists for the index."""
        raise NotImplementedError

    @abstractmethod
    def has_overlap(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        effective_from: date,
        effective_to: date | None = None,
        *,
        exclude_constituent_id: UUID | None = None,
    ) -> bool:
        """Return True iff an active period overlaps ``[effective_from, effective_to)``."""
        raise NotImplementedError

    @abstractmethod
    def supersede_and_add(
        self,
        prior_constituent_id: UUID,
        replacement: IndexConstituent,
        superseded_at: datetime,
    ) -> None:
        """Atomically supersede an existing assertion and persist its replacement."""
        raise NotImplementedError
