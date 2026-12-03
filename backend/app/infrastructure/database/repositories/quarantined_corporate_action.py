"""PostgreSQL repository implementation for quarantined corporate actions."""

from datetime import date
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.repositories.quarantined_corporate_action_repository import (
    QuarantinedCorporateActionRepository,
)
from app.infrastructure.database.models.quarantined_corporate_action import (
    QuarantinedCorporateActionModel,
)


class PostgresQuarantinedCorporateActionRepository(QuarantinedCorporateActionRepository):
    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_id(self, quarantine_id: UUID) -> QuarantinedCorporateAction | None:
        model = self.session.get(QuarantinedCorporateActionModel, quarantine_id)
        if model is None:
            return None
        return self._to_domain(model)

    def get_by_instrument(
        self,
        instrument_id: UUID,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[QuarantinedCorporateAction]:
        statement = select(QuarantinedCorporateActionModel).where(
            QuarantinedCorporateActionModel.instrument_id == instrument_id
        )

        if start_date is not None:
            statement = statement.where(
                QuarantinedCorporateActionModel.execution_date >= start_date
            )

        if end_date is not None:
            statement = statement.where(QuarantinedCorporateActionModel.execution_date <= end_date)

        statement = statement.order_by(
            QuarantinedCorporateActionModel.execution_date.asc(),
            QuarantinedCorporateActionModel.raw_action_type.asc(),
        )
        models = self.session.scalars(statement).all()
        return [self._to_domain(model) for model in models]

    def save(self, action: QuarantinedCorporateAction) -> None:
        model = self.session.get(QuarantinedCorporateActionModel, action.quarantine_id)

        if model is None:
            model = QuarantinedCorporateActionModel(
                quarantine_id=action.quarantine_id,
                instrument_id=action.instrument_id,
                raw_action_type=action.raw_action_type,
                execution_date=action.execution_date,
                reason=action.reason,
                raw_value=action.raw_value,
                currency=action.currency,
                description=action.description,
                provider=action.provider,
                quarantined_at=action.quarantined_at,
            )
            self.session.add(model)
        else:
            model.instrument_id = action.instrument_id
            model.raw_action_type = action.raw_action_type
            model.execution_date = action.execution_date
            model.reason = action.reason
            model.raw_value = action.raw_value
            model.currency = action.currency
            model.description = action.description
            model.provider = action.provider
            model.quarantined_at = action.quarantined_at

        self.session.flush()

    @staticmethod
    def _to_domain(model: QuarantinedCorporateActionModel) -> QuarantinedCorporateAction:
        return QuarantinedCorporateAction(
            quarantine_id=model.quarantine_id,
            instrument_id=model.instrument_id,
            raw_action_type=model.raw_action_type,
            execution_date=model.execution_date,
            reason=model.reason,
            raw_value=model.raw_value,
            currency=model.currency,
            description=model.description,
            provider=model.provider,
            quarantined_at=model.quarantined_at,
        )

