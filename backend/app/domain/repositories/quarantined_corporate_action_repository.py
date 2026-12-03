"""Repository interface for quarantined corporate actions."""

from abc import ABC, abstractmethod
from datetime import date
from uuid import UUID

from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction


class QuarantinedCorporateActionRepository(ABC):
    @abstractmethod
    def get_by_id(self, quarantine_id: UUID) -> QuarantinedCorporateAction | None:
        raise NotImplementedError

    @abstractmethod
    def get_by_instrument(
        self,
        instrument_id: UUID,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[QuarantinedCorporateAction]:
        raise NotImplementedError

    @abstractmethod
    def save(self, action: QuarantinedCorporateAction) -> None:
        raise NotImplementedError

