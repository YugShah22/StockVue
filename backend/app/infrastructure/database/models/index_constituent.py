"""SQLAlchemy ORM model for bitemporal historical index constituent membership."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import (
    DDL,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    String,
    event,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ExcludeConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.database.base import Base


class IndexConstituentModel(Base):
    __tablename__ = "index_constituents"

    constituent_id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    index_code: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    instrument_id: Mapped[UUID] = mapped_column(
        ForeignKey("instruments.instrument_id"),
        nullable=False,
    )

    effective_from: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    effective_to: Mapped[date | None] = mapped_column(
        Date,
        nullable=True,
    )

    source: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    source_reference: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    superseded_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    superseded_by_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("index_constituents.constituent_id"),
        nullable=True,
    )

    __table_args__ = (
        CheckConstraint(
            "effective_to IS NULL OR effective_to > effective_from",
            name="ck_index_constituents_effective_range",
        ),
        CheckConstraint(
            "superseded_at IS NULL OR superseded_at >= recorded_at",
            name="ck_index_constituents_bitemporal_order",
        ),
        ExcludeConstraint(
            (index_code, "="),
            (instrument_id, "="),
            (func.daterange(effective_from, effective_to, "[)"), "&&"),
            name="excl_index_constituents_no_overlap",
            using="gist",
            where=text("superseded_at IS NULL"),
        ),
        Index(
            "ix_index_constituents_as_of",
            "index_code",
            "effective_from",
            "effective_to",
            "recorded_at",
            "superseded_at",
        ),
        Index(
            "ix_index_constituents_instrument_period",
            "index_code",
            "instrument_id",
            "effective_from",
        ),
    )


_ddl_factory: Callable[[str], Any] = cast(Callable[[str], Any], DDL)

event.listen(
    IndexConstituentModel.__table__,
    "before_create",
    _ddl_factory("CREATE EXTENSION IF NOT EXISTS btree_gist").execute_if(dialect="postgresql"),
)
