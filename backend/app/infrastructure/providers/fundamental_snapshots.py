"""Read operator-authorized roster and normalized filing snapshots from disk."""

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field, HttpUrl, model_validator

from app.domain.entities.fundamental_record import FundamentalRecord
from app.domain.repositories.instrument_repository import InstrumentRepository
from app.services.fundamental_analysis import INPUTS, MARKET, Sector

Ticker = Annotated[str, Field(pattern=r"^[A-Z0-9][A-Z0-9&.-]{0,29}$")]
SecurityId = Annotated[str, Field(pattern=r"^IN[A-Z0-9]{10}$")]


class Member(BaseModel):
    symbol: Ticker
    isin: SecurityId
    name: str = Field(min_length=1)
    sector: Sector
    market_sector: str | None = None
    news_aliases: list[Annotated[str, Field(min_length=2, max_length=100)]] = Field(
        default_factory=list, max_length=6
    )


class Roster(BaseModel):
    as_of: date
    source_url: HttpUrl
    members: list[Member]

    @model_validator(mode="after")
    def validate_roster(self) -> Self:
        if len(self.members) != 50 or any(
            len({getattr(row, attr) for row in self.members}) != 50 for attr in ("symbol", "isin")
        ):
            raise ValueError("A complete roster with 50 distinct symbols and ISINs is required")
        if self.as_of > datetime.now(UTC).date():
            raise ValueError("Roster date is in the future")
        return self


class Fact(BaseModel):
    metric: str
    value: Decimal = Field(max_digits=24, decimal_places=6, allow_inf_nan=False)
    period_end: date
    basis: Literal["quarter", "annual", "market"]
    fiscal_year: int | None = Field(default=None, ge=1900)
    fiscal_quarter: int | None = Field(default=None, ge=1, le=4)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    source_url: HttpUrl
    published_at: AwareDatetime | None = None
    available_at: AwareDatetime | None = None
    eps_basis: str | None = Field(default=None, min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_fact(self) -> Self:
        if self.metric not in INPUTS:
            raise ValueError("Unknown normalized metric")
        if (self.metric in MARKET) != (self.basis == "market"):
            raise ValueError("Market inputs require market basis")
        if (self.fiscal_year is None) != (self.basis == "market") or (
            (self.fiscal_quarter is not None) != (self.basis == "quarter")
        ):
            raise ValueError("Fiscal fields do not match reporting basis")
        if self.published_at and self.available_at and self.published_at > self.available_at:
            raise ValueError("Availability precedes publication")
        for timestamp in (self.published_at, self.available_at):
            if timestamp is not None and timestamp.date() < self.period_end:
                raise ValueError("A timestamp precedes its reporting period")
        return self


class FilingSnapshot(BaseModel):
    isin: SecurityId
    observed_at: AwareDatetime
    scope: Literal["consolidated"]
    units: Literal["unscaled"]
    facts: list[Fact] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_snapshot(self) -> Self:
        if self.observed_at > datetime.now(UTC):
            raise ValueError("Snapshot observation is in the future")
        for fact in self.facts:
            if fact.period_end > self.observed_at.date() or any(
                time is not None and time > self.observed_at
                for time in (fact.published_at, fact.available_at)
            ):
                raise ValueError("Snapshot contains future information")
        return self


class SnapshotFundamentalsProvider:
    def __init__(self, instruments: InstrumentRepository, directory: Path) -> None:
        self.instruments = instruments
        self.directory = directory

    def get_fundamentals(
        self, instrument_id: UUID, start_period: date, end_period: date
    ) -> list[FundamentalRecord]:
        instrument = self.instruments.get_by_id(instrument_id)
        if instrument is None or not str(instrument.isin).isalnum():
            raise ValueError("A registered instrument with a valid ISIN is required")
        isin = str(instrument.isin)
        path = self.directory / (isin + ".json")
        snapshot = FilingSnapshot.model_validate_json(path.read_bytes())
        if snapshot.isin != isin:
            raise ValueError("Snapshot identity does not match the instrument")
        records = [
            FundamentalRecord(
                instrument_id=instrument_id,
                period_end=fact.period_end,
                metric_name=fact.metric,
                value=fact.value,
                fiscal_year=fact.fiscal_year,
                fiscal_quarter=fact.fiscal_quarter,
                currency=fact.currency,
                published_at=fact.published_at,
                available_at=fact.available_at,
                source_url=str(fact.source_url),
                observed_at=snapshot.observed_at,
                eps_basis=fact.eps_basis,
            )
            for fact in snapshot.facts
            if start_period <= fact.period_end <= end_period
        ]
        if not records:
            raise ValueError("Snapshot contains no facts in the requested period")
        return records
