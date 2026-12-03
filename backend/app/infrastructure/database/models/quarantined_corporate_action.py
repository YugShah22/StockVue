"""SQLAlchemy ORM model for quarantined unsupported corporate actions."""

from datetime import date, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import Date, DateTime, ForeignKey, Index, Numeric, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.infrastructure.database.base import Base


class QuarantinedCorporateActionModel(Base):
    __tablename__ = "quarantined_corporate_actions"

    quarantine_id: Mapped[UUID] = mapped_column(
        primary_key=True,
        default=uuid4,
    )

    instrument_id: Mapped[UUID] = mapped_column(
        ForeignKey("instruments.instrument_id"),
        nullable=False,
    )

    raw_action_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    execution_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    reason: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    raw_value: Mapped[Decimal | None] = mapped_column(
        Numeric(24, 6),
        nullable=True,
    )

    currency: Mapped[str | None] = mapped_column(
        String(10),
        nullable=True,
    )

    description: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True,
    )

    provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default="",
        server_default="",
    )

    quarantined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    __table_args__ = (
        Index(
            "ix_quarantined_corporate_actions_instrument_date",
            "instrument_id",
            "execution_date",
        ),
    )

