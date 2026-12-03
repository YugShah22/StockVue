from datetime import date
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.domain.entities.corporate_action import CorporateAction
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.price_basis import PriceBasis
from app.domain.repositories.corporate_action_repository import (
    CorporateActionRepository,
)
from app.infrastructure.database.models.corporate_action import (
    CorporateActionModel,
)


class PostgresCorporateActionRepository(CorporateActionRepository):
    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_id(
        self,
        corporate_action_id: UUID,
    ) -> CorporateAction | None:
        model = self.session.get(
            CorporateActionModel,
            corporate_action_id,
        )

        if model is None:
            return None

        return self._to_domain(model)

    def get_by_instrument(
        self,
        instrument_id: UUID,
        start_date: date | None = None,
        end_date: date | None = None,
        action_type: CorporateActionType | None = None,
    ) -> list[CorporateAction]:
        statement = select(CorporateActionModel).where(
            CorporateActionModel.instrument_id == instrument_id
        )

        if start_date is not None:
            statement = statement.where(CorporateActionModel.execution_date >= start_date)

        if end_date is not None:
            statement = statement.where(CorporateActionModel.execution_date <= end_date)

        if action_type is not None:
            statement = statement.where(CorporateActionModel.action_type == action_type.value)

        statement = statement.order_by(
            CorporateActionModel.execution_date.asc(),
            CorporateActionModel.action_type.asc(),
        )

        models = self.session.scalars(statement).all()

        return [self._to_domain(model) for model in models]

    def get_by_instrument_and_date(
        self,
        instrument_id: UUID,
        execution_date: date,
        action_type: CorporateActionType | None = None,
    ) -> list[CorporateAction]:
        statement = select(CorporateActionModel).where(
            CorporateActionModel.instrument_id == instrument_id,
            CorporateActionModel.execution_date == execution_date,
        )

        if action_type is not None:
            statement = statement.where(CorporateActionModel.action_type == action_type.value)

        statement = statement.order_by(
            CorporateActionModel.action_type.asc(),
        )

        models = self.session.scalars(statement).all()

        return [self._to_domain(model) for model in models]

    def save(self, action: CorporateAction) -> None:
        model = self.session.get(
            CorporateActionModel,
            action.corporate_action_id,
        )

        if model is None:
            model = CorporateActionModel(
                corporate_action_id=action.corporate_action_id,
                instrument_id=action.instrument_id,
                action_type=action.action_type.value,
                execution_date=action.execution_date,
                value=action.value,
                currency=action.currency,
                description=action.description,
                price_basis=action.price_basis.value,
            )
            self.session.add(model)
        else:
            model.instrument_id = action.instrument_id
            model.action_type = action.action_type.value
            model.execution_date = action.execution_date
            model.value = action.value
            model.currency = action.currency
            model.description = action.description
            model.price_basis = action.price_basis.value

        self.session.flush()

    def count_by_price_basis(
        self,
        instrument_id: UUID | None = None,
    ) -> dict[PriceBasis, int]:
        statement = select(CorporateActionModel.price_basis, func.count()).group_by(
            CorporateActionModel.price_basis
        )
        if instrument_id is not None:
            statement = statement.where(CorporateActionModel.instrument_id == instrument_id)

        rows = self.session.execute(statement).all()
        return {PriceBasis(basis): int(count) for basis, count in rows}

    def classify_price_basis(
        self,
        instrument_id: UUID,
        verified_basis: PriceBasis,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        only_unknown: bool = True,
    ) -> int:
        if verified_basis == PriceBasis.UNKNOWN:
            raise ValueError("verified_basis must be PriceBasis.RAW or PriceBasis.SPLIT_ADJUSTED")
        if start_date is not None and end_date is not None and start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        statement = update(CorporateActionModel).where(
            CorporateActionModel.instrument_id == instrument_id
        )
        if only_unknown:
            statement = statement.where(
                CorporateActionModel.price_basis == PriceBasis.UNKNOWN.value
            )
        if start_date is not None:
            statement = statement.where(CorporateActionModel.execution_date >= start_date)
        if end_date is not None:
            statement = statement.where(CorporateActionModel.execution_date <= end_date)

        statement = statement.values(price_basis=verified_basis.value)
        result = self.session.execute(statement)
        self.session.flush()
        self.session.expire_all()
        rowcount = getattr(result, "rowcount", 0)
        return int(rowcount or 0)

    @staticmethod
    def _to_domain(model: CorporateActionModel) -> CorporateAction:
        return CorporateAction(
            corporate_action_id=model.corporate_action_id,
            instrument_id=model.instrument_id,
            action_type=CorporateActionType(model.action_type),
            execution_date=model.execution_date,
            value=model.value,
            currency=model.currency,
            description=model.description,
            price_basis=PriceBasis(model.price_basis),
        )
