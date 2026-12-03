"""Corporate actions provider contract and bonus-to-split normalization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Protocol
from uuid import UUID

from app.domain.enums.price_basis import PriceBasis


def normalize_bonus_to_split_ratio(
    bonus_shares: Decimal,
    existing_shares: Decimal,
) -> Decimal:
    """Convert an Indian equity bonus issue ratio (bonus : existing) to a split factor.

    Examples:
        - 1:1 bonus (1 bonus share for 1 existing) -> (1 + 1) / 1 = Decimal("2")
        - 1:2 bonus (1 bonus share for 2 existing) -> (2 + 1) / 2 = Decimal("1.5")
        - 2:1 bonus (2 bonus shares for 1 existing) -> (1 + 2) / 1 = Decimal("3")
    """
    if not isinstance(bonus_shares, Decimal) or not isinstance(existing_shares, Decimal):
        raise TypeError("bonus_shares and existing_shares must be Decimal instances")
    if not bonus_shares.is_finite() or bonus_shares <= Decimal("0"):
        raise ValueError(f"bonus_shares must be a finite positive Decimal, got {bonus_shares}")
    if not existing_shares.is_finite() or existing_shares <= Decimal("0"):
        raise ValueError(
            f"existing_shares must be a finite positive Decimal, got {existing_shares}"
        )

    return (existing_shares + bonus_shares) / existing_shares


@dataclass(frozen=True)
class RawCorporateActionEvent:
    """Raw provider-level corporate event prior to domain normalization or quarantine."""

    instrument_id: UUID
    raw_type: str
    execution_date: date
    value: Decimal | None = None
    bonus_shares: Decimal | None = None
    existing_shares: Decimal | None = None
    currency: str | None = None
    description: str | None = None
    price_basis: PriceBasis = PriceBasis.RAW


class CorporateActionsProvider(Protocol):
    def get_corporate_actions(
        self,
        instrument_id: UUID,
        start_date: date,
        end_date: date,
    ) -> list[RawCorporateActionEvent]: ...
