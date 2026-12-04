"""Historical equity index constituent membership domain entity."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from uuid import UUID, uuid4

from app.domain.enums.index_code import IndexCode


def normalize_index_code(value: IndexCode | str) -> IndexCode:
    """Validate and coerce an index identifier to a supported ``IndexCode``."""
    if isinstance(value, IndexCode):
        return value
    if isinstance(value, str):
        cleaned = value.strip().upper()
        try:
            return IndexCode(cleaned)
        except ValueError:
            allowed = [code.value for code in IndexCode]
            raise ValueError(
                f"Unsupported index_code: {value!r}. Supported indices: {allowed}"
            ) from None
    raise TypeError(f"index_code must be an IndexCode or str, got {type(value).__name__}")


@dataclass
class IndexConstituent:
    """Represents membership of an instrument in an index over ``[effective_from, effective_to)``.

    Time axes:
        - Market-effective interval: ``[effective_from, effective_to)`` (half-open).
          Active on market date ``D`` iff ``effective_from <= D`` and
          ``(effective_to is None or D < effective_to)``.
        - Bitemporal knowledge provenance: ``recorded_at`` records when StockVue
          learned/recorded the assertion; ``superseded_at`` (optional) records
          when a later historical correction or period closure replaced it
          without destroying prior simulation history.
    """

    index_code: IndexCode
    instrument_id: UUID
    effective_from: date
    source: str
    recorded_at: datetime
    effective_to: date | None = None
    source_reference: str | None = None
    constituent_id: UUID = field(default_factory=uuid4)
    superseded_at: datetime | None = None
    superseded_by_id: UUID | None = None

    def __post_init__(self) -> None:
        self.index_code = normalize_index_code(self.index_code)

        if not isinstance(self.instrument_id, UUID):
            raise TypeError(
                f"instrument_id must be a UUID instance, got {type(self.instrument_id).__name__}"
            )
        if not isinstance(self.constituent_id, UUID):
            raise TypeError(
                f"constituent_id must be a UUID instance, got {type(self.constituent_id).__name__}"
            )

        if isinstance(self.effective_from, datetime):
            raise TypeError("effective_from must be a date, not a datetime")
        if not isinstance(self.effective_from, date):
            raise TypeError(
                f"effective_from must be a date instance, got {type(self.effective_from).__name__}"
            )

        if self.effective_to is not None:
            if isinstance(self.effective_to, datetime):
                raise TypeError("effective_to must be a date, not a datetime")
            if not isinstance(self.effective_to, date):
                raise TypeError(
                    f"effective_to must be a date instance, got {type(self.effective_to).__name__}"
                )
            if self.effective_to <= self.effective_from:
                raise ValueError(
                    f"effective_to ({self.effective_to}) must be strictly after "
                    f"effective_from ({self.effective_from}) for half-open [from, to) semantics"
                )

        if not isinstance(self.source, str):
            raise TypeError(f"source must be a str, got {type(self.source).__name__}")
        self.source = self.source.strip()
        if not self.source:
            raise ValueError("IndexConstituent source provenance cannot be empty")

        if self.source_reference is not None:
            if not isinstance(self.source_reference, str):
                raise TypeError(
                    f"source_reference must be a str or None, got {type(self.source_reference).__name__}"
                )
            self.source_reference = self.source_reference.strip() or None

        if not isinstance(self.recorded_at, datetime):
            raise TypeError(
                f"recorded_at must be a datetime instance, got {type(self.recorded_at).__name__}"
            )
        if self.recorded_at.tzinfo is None:
            raise ValueError("recorded_at must be a timezone-aware datetime")

        if self.superseded_at is not None:
            if not isinstance(self.superseded_at, datetime):
                raise TypeError(
                    f"superseded_at must be a datetime instance, got {type(self.superseded_at).__name__}"
                )
            if self.superseded_at.tzinfo is None:
                raise ValueError("superseded_at must be a timezone-aware datetime")
            if self.superseded_at < self.recorded_at:
                raise ValueError(
                    f"superseded_at ({self.superseded_at}) cannot be earlier than "
                    f"recorded_at ({self.recorded_at})"
                )

        if self.superseded_by_id is not None and not isinstance(self.superseded_by_id, UUID):
            raise TypeError(
                f"superseded_by_id must be a UUID or None, got {type(self.superseded_by_id).__name__}"
            )
        if (self.superseded_at is None) != (self.superseded_by_id is None):
            raise ValueError(
                "superseded_at and superseded_by_id must either both be None or both be set"
            )
        if self.superseded_by_id is not None and self.superseded_by_id == self.constituent_id:
            raise ValueError(
                "IndexConstituent cannot set superseded_by_id to its own constituent_id"
            )
        if (self.superseded_at is None) != (self.superseded_by_id is None):
            raise ValueError(
                "superseded_at and superseded_by_id must either both be None or both be set"
            )
        if self.superseded_by_id is not None and self.superseded_by_id == self.constituent_id:
            raise ValueError(
                "IndexConstituent cannot set superseded_by_id to its own constituent_id"
            )

    @property
    def is_open(self) -> bool:
        return self.effective_to is None

    @property
    def is_superseded(self) -> bool:
        return self.superseded_at is not None

    def is_active_on(self, market_date: date) -> bool:
        """Evaluate market-effective half-open interval ``[effective_from, effective_to)``."""
        if isinstance(market_date, datetime):
            raise TypeError("market_date must be a date, not a datetime")
        if not isinstance(market_date, date):
            raise TypeError(
                f"market_date must be a date instance, got {type(market_date).__name__}"
            )
        return self.effective_from <= market_date and (
            self.effective_to is None or market_date < self.effective_to
        )

    def is_known_at(self, knowledge_cutoff: datetime) -> bool:
        """Evaluate whether this assertion was active knowledge at ``knowledge_cutoff``."""
        if not isinstance(knowledge_cutoff, datetime):
            raise TypeError(
                f"knowledge_cutoff must be a datetime, got {type(knowledge_cutoff).__name__}"
            )
        if knowledge_cutoff.tzinfo is None:
            raise ValueError("knowledge_cutoff must be a timezone-aware datetime")
        return self.recorded_at <= knowledge_cutoff and (
            self.superseded_at is None or self.superseded_at > knowledge_cutoff
        )

    def is_active_as_of(
        self,
        market_date: date,
        knowledge_cutoff: datetime | None = None,
    ) -> bool:
        """Evaluate both market effectiveness and bitemporal knowledge visibility."""
        if knowledge_cutoff is None:
            return not self.is_superseded and self.is_active_on(market_date)
        return self.is_known_at(knowledge_cutoff) and self.is_active_on(market_date)

    def overlaps(self, other: IndexConstituent) -> bool:
        """Return True iff two assertions represent overlapping ``[from, to)`` intervals for same key."""
        if self.index_code != other.index_code or self.instrument_id != other.instrument_id:
            return False
        return (self.effective_to is None or other.effective_from < self.effective_to) and (
            other.effective_to is None or self.effective_from < other.effective_to
        )
