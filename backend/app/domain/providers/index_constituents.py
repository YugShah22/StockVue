"""Domain provider contract for historical index constituent change events."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from app.domain.enums.index_code import IndexCode, IndexMembershipAction


@dataclass(frozen=True)
class IndexMembershipEvent:
    """Raw normalized index membership transition event returned by a provider."""

    index_code: IndexCode | str
    symbol: str
    action: IndexMembershipAction | str
    effective_date: date
    source: str
    exchange_code: str = "NSE"
    isin: str | None = None
    recorded_at: datetime | None = None
    source_reference: str | None = None
    notes: str | None = None


class IndexConstituentsProvider(Protocol):
    def get_membership_events(
        self,
        index_code: IndexCode | str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[IndexMembershipEvent]: ...
