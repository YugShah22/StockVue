"""Domain entity for unsupported or suspect corporate actions placed in quarantine."""

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID, uuid4


@dataclass
class QuarantinedCorporateAction:
    """Audit record for an unsupported corporate action (e.g. demerger, rights issue).

    Unsupported corporate events must never be coerced into stock splits or silently
    ignored because unadjusted structural events distort historical prices and returns.
    """

    instrument_id: UUID
    raw_action_type: str
    execution_date: date
    reason: str
    raw_value: Decimal | None = None
    currency: str | None = None
    description: str | None = None
    provider: str = ""
    quarantined_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    quarantine_id: UUID = field(default_factory=uuid4)

    def __post_init__(self) -> None:
        self.raw_action_type = self.raw_action_type.strip().lower()
        if not self.raw_action_type:
            raise ValueError("raw_action_type cannot be empty")

        self.reason = self.reason.strip()
        if not self.reason:
            raise ValueError("Quarantine reason cannot be empty")

        if self.raw_value is not None:
            if not isinstance(self.raw_value, Decimal):
                raise TypeError(
                    f"raw_value must be a Decimal or None, got {type(self.raw_value).__name__}"
                )
            if not self.raw_value.is_finite():
                raise ValueError(f"raw_value must be a finite Decimal, got {self.raw_value}")

        if self.currency is not None:
            self.currency = self.currency.strip().upper() or None

        if self.description is not None:
            self.description = self.description.strip() or None

        self.provider = self.provider.strip()

        if self.quarantined_at.tzinfo is None:
            raise ValueError("quarantined_at must be timezone-aware")

