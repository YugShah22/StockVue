"""PostgreSQL repository implementation for historical index constituent membership."""

from __future__ import annotations

from datetime import date, datetime
from uuid import UUID

from sqlalchemy import ColumnElement, or_, select
from sqlalchemy.orm import Session

from app.domain.entities.index_constituent import IndexConstituent
from app.domain.enums.index_code import IndexCode
from app.domain.repositories.index_constituent_repository import (
    IndexConstituentRepository,
)
from app.infrastructure.database.models.index_constituent import (
    IndexConstituentModel,
)


class PostgresIndexConstituentRepository(IndexConstituentRepository):
    """PostgreSQL implementation backed by ``index_constituents`` and bitemporal constraints."""

    def __init__(self, session: Session) -> None:
        self.session = session

    @staticmethod
    def _visibility_clauses(
        knowledge_cutoff: datetime | None,
    ) -> list[ColumnElement[bool]]:
        if knowledge_cutoff is None:
            return [IndexConstituentModel.superseded_at.is_(None)]
        if knowledge_cutoff.tzinfo is None:
            raise ValueError("knowledge_cutoff must be a timezone-aware datetime")
        return [
            IndexConstituentModel.recorded_at <= knowledge_cutoff,
            or_(
                IndexConstituentModel.superseded_at.is_(None),
                IndexConstituentModel.superseded_at > knowledge_cutoff,
            ),
        ]

    @staticmethod
    def _to_model(constituent: IndexConstituent) -> IndexConstituentModel:
        return IndexConstituentModel(
            constituent_id=constituent.constituent_id,
            index_code=constituent.index_code.value,
            instrument_id=constituent.instrument_id,
            effective_from=constituent.effective_from,
            effective_to=constituent.effective_to,
            source=constituent.source,
            source_reference=constituent.source_reference,
            recorded_at=constituent.recorded_at,
            superseded_at=constituent.superseded_at,
            superseded_by_id=constituent.superseded_by_id,
        )

    @staticmethod
    def _to_domain(model: IndexConstituentModel) -> IndexConstituent:
        return IndexConstituent(
            constituent_id=model.constituent_id,
            index_code=IndexCode(model.index_code),
            instrument_id=model.instrument_id,
            effective_from=model.effective_from,
            effective_to=model.effective_to,
            source=model.source,
            source_reference=model.source_reference,
            recorded_at=model.recorded_at,
            superseded_at=model.superseded_at,
            superseded_by_id=model.superseded_by_id,
        )

    def add(self, constituent: IndexConstituent) -> None:
        model = self._to_model(constituent)
        self.session.add(model)
        self.session.flush()

    def get_by_id(self, constituent_id: UUID) -> IndexConstituent | None:
        model = self.session.get(IndexConstituentModel, constituent_id)
        if model is None:
            return None
        return self._to_domain(model)

    def get_for_instrument(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        *,
        include_superseded: bool = False,
    ) -> list[IndexConstituent]:
        statement = select(IndexConstituentModel).where(
            IndexConstituentModel.index_code == index_code.value,
            IndexConstituentModel.instrument_id == instrument_id,
        )
        if not include_superseded:
            statement = statement.where(IndexConstituentModel.superseded_at.is_(None))
        statement = statement.order_by(
            IndexConstituentModel.effective_from.asc(),
            IndexConstituentModel.recorded_at.asc(),
        )
        models = self.session.scalars(statement).all()
        return [self._to_domain(m) for m in models]

    def get_constituents_as_of(
        self,
        index_code: IndexCode,
        market_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        statement = (
            select(IndexConstituentModel)
            .where(
                IndexConstituentModel.index_code == index_code.value,
                IndexConstituentModel.effective_from <= market_date,
                or_(
                    IndexConstituentModel.effective_to.is_(None),
                    IndexConstituentModel.effective_to > market_date,
                ),
                *self._visibility_clauses(knowledge_cutoff),
            )
            .order_by(
                IndexConstituentModel.effective_from.asc(),
                IndexConstituentModel.instrument_id.asc(),
            )
        )
        models = self.session.scalars(statement).all()
        return [self._to_domain(m) for m in models]

    def get_membership_changes(
        self,
        index_code: IndexCode,
        start_date: date,
        end_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        if start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")
        statement = (
            select(IndexConstituentModel)
            .where(
                IndexConstituentModel.index_code == index_code.value,
                IndexConstituentModel.effective_from <= end_date,
                or_(
                    IndexConstituentModel.effective_to.is_(None),
                    IndexConstituentModel.effective_to >= start_date,
                ),
                *self._visibility_clauses(knowledge_cutoff),
            )
            .order_by(
                IndexConstituentModel.effective_from.asc(),
                IndexConstituentModel.instrument_id.asc(),
                IndexConstituentModel.recorded_at.asc(),
            )
        )
        models = self.session.scalars(statement).all()
        return [self._to_domain(m) for m in models]

    def has_any_history(
        self,
        index_code: IndexCode,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> bool:
        statement = (
            select(IndexConstituentModel.constituent_id)
            .where(
                IndexConstituentModel.index_code == index_code.value,
                *self._visibility_clauses(knowledge_cutoff),
            )
            .limit(1)
        )
        return self.session.scalar(statement) is not None

    def has_overlap(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        effective_from: date,
        effective_to: date | None = None,
        *,
        exclude_constituent_id: UUID | None = None,
    ) -> bool:
        clauses: list[ColumnElement[bool]] = [
            IndexConstituentModel.index_code == index_code.value,
            IndexConstituentModel.instrument_id == instrument_id,
            IndexConstituentModel.superseded_at.is_(None),
            or_(
                IndexConstituentModel.effective_to.is_(None),
                IndexConstituentModel.effective_to > effective_from,
            ),
        ]
        if effective_to is not None:
            clauses.append(IndexConstituentModel.effective_from < effective_to)
        if exclude_constituent_id is not None:
            clauses.append(IndexConstituentModel.constituent_id != exclude_constituent_id)

        statement = select(IndexConstituentModel.constituent_id).where(*clauses).limit(1)
        return self.session.scalar(statement) is not None

    def supersede_and_add(
        self,
        prior_constituent_id: UUID,
        replacement: IndexConstituent,
        superseded_at: datetime,
    ) -> None:
        if superseded_at.tzinfo is None:
            raise ValueError("superseded_at must be a timezone-aware datetime")
        if replacement.constituent_id == prior_constituent_id:
            raise ValueError("replacement.constituent_id cannot equal prior_constituent_id")
        if replacement.is_superseded:
            raise ValueError("replacement IndexConstituent cannot already be superseded")
        if replacement.recorded_at != superseded_at:
            raise ValueError(
                f"replacement.recorded_at ({replacement.recorded_at}) must equal "
                f"superseded_at ({superseded_at}) to avoid bitemporal gaps or overlaps"
            )

        prior = self.session.get(IndexConstituentModel, prior_constituent_id)
        if prior is None:
            raise ValueError(f"IndexConstituent {prior_constituent_id} was not found")
        if prior.superseded_at is not None or prior.superseded_by_id is not None:
            raise ValueError(f"IndexConstituent {prior_constituent_id} is already superseded")
        if replacement.index_code.value != prior.index_code:
            raise ValueError(
                f"replacement.index_code ({replacement.index_code.value!r}) must match "
                f"prior.index_code ({prior.index_code!r})"
            )
        if replacement.instrument_id != prior.instrument_id:
            raise ValueError(
                f"replacement.instrument_id ({replacement.instrument_id}) must match "
                f"prior.instrument_id ({prior.instrument_id})"
            )
        if superseded_at < prior.recorded_at:
            raise ValueError(
                f"superseded_at ({superseded_at}) cannot be earlier than "
                f"prior recorded_at ({prior.recorded_at})"
            )

        # Savepoint ensures prior is never left orphaned if replacement hits DB constraint
        with self.session.begin_nested():
            prior.superseded_at = superseded_at
            prior.superseded_by_id = None
            self.session.flush()

            model = self._to_model(replacement)
            self.session.add(model)
            self.session.flush()

            prior.superseded_by_id = replacement.constituent_id
            self.session.flush()
