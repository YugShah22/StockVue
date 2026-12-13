"""Read the current universe and persisted fundamental analysis."""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import settings
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.repositories.fundamental_record import (
    PostgresFundamentalRecordRepository,
)
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.session import get_db
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.services.fundamental_analysis import Analysis, analyze

router = APIRouter(prefix="/fundamentals", tags=["Fundamentals"])


class StockAnalysis(Analysis):
    symbol: str
    roster_as_of: date
    roster_source: str
    roster_stale: bool


class BatchAnalysis(BaseModel):
    stocks: list[StockAnalysis]
    roster_as_of: date | None = None
    roster_source: str | None = None
    roster_stale: bool | None = None
    unavailable_reason: str | None = None


def load_roster() -> Roster | None:
    if settings.FUNDAMENTAL_ROSTER is None:
        return None
    try:
        return Roster.model_validate_json(Path(settings.FUNDAMENTAL_ROSTER).read_bytes())
    except (OSError, ValueError) as exc:
        raise HTTPException(503, "The authorized Nifty 50 roster is unreadable or invalid") from exc


def stock_analysis(
    session: Session, roster: Roster, member: Member, now: datetime
) -> StockAnalysis:
    instrument = PostgresInstrumentRepository(session).get_by_symbol(
        Symbol(member.symbol), ExchangeCode("NSE")
    )
    matches = instrument is not None and str(instrument.isin) == member.isin
    facts = (
        PostgresFundamentalRecordRepository(session).get_current(instrument.instrument_id, now)
        if instrument is not None and matches
        else []
    )
    result = analyze(facts, member.sector, now)
    if not matches:
        result.missing_information.append("registered NSE instrument with matching ISIN")
    elif not facts:
        result.missing_information.append("authorized financial snapshot")
    return StockAnalysis(
        **result.model_dump(),
        symbol=member.symbol,
        roster_as_of=roster.as_of,
        roster_source=str(roster.source_url),
        roster_stale=(now.date() - roster.as_of).days > 14,
    )


@router.get("/nifty50")
def nifty50(
    session: Annotated[Session, Depends(get_db)],
    roster: Annotated[Roster | None, Depends(load_roster)],
) -> BatchAnalysis:
    if roster is None:
        return BatchAnalysis(
            stocks=[], unavailable_reason="Authorized Nifty 50 roster not configured"
        )
    now = datetime.now(UTC)
    return BatchAnalysis(
        stocks=[stock_analysis(session, roster, member, now) for member in roster.members],
        roster_as_of=roster.as_of,
        roster_source=str(roster.source_url),
        roster_stale=(now.date() - roster.as_of).days > 14,
    )


@router.get("/stocks/{symbol}")
def individual(
    symbol: str,
    session: Annotated[Session, Depends(get_db)],
    roster: Annotated[Roster | None, Depends(load_roster)],
) -> StockAnalysis:
    if roster is None:
        raise HTTPException(503, "Authorized Nifty 50 roster not configured")
    member = next((item for item in roster.members if item.symbol == symbol.strip().upper()), None)
    if member is None:
        raise HTTPException(404, "Stock is absent from the configured Nifty 50 roster")
    return stock_analysis(session, roster, member, datetime.now(UTC))
