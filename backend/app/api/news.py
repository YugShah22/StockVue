"""News and headline sentiment from local refresh snapshots."""

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.fundamentals import load_roster
from app.core.config import settings
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.infrastructure.providers.technical_snapshots import read_snapshot, stock_path
from app.services.news_sentiment import Article, NewsSnapshot, Summary, eligible, summarize

router = APIRouter(prefix="/news", tags=["News and sentiment"])


class StockNews(BaseModel):
    summary: Summary
    headlines: list[Article]


class NewsBatch(BaseModel):
    stocks: list[Summary]
    roster_as_of: date | None = None
    roster_source: str | None = None
    roster_stale: bool | None = None
    unavailable_reason: str | None = None


def snapshot_for(member: Member, now: datetime) -> NewsSnapshot:
    record = read_snapshot(
        stock_path(Path(settings.NEWS_CACHE), member.symbol, member.isin), NewsSnapshot
    )
    if (
        record is not None
        and (record.symbol, record.isin) == (member.symbol, member.isin)
        and not any(stamp and stamp > now for stamp in (record.refreshed_at, record.attempted_at))
    ):
        return record
    return NewsSnapshot(
        symbol=member.symbol, isin=member.isin, failure="Verified news snapshot unavailable"
    )


@router.get("/stocks/{symbol}")
def individual(symbol: str, roster: Annotated[Roster | None, Depends(load_roster)]) -> StockNews:
    if roster is None:
        raise HTTPException(503, "Authorized Nifty 50 roster not configured")
    member = next((row for row in roster.members if row.symbol == symbol.strip().upper()), None)
    if member is None:
        raise HTTPException(404, "Stock is absent from the configured Nifty 50 roster")
    now = datetime.now(UTC)
    record = snapshot_for(member, now)
    return StockNews(summary=summarize(record, now), headlines=eligible(record, now))


@router.get("/nifty50")
def batch(roster: Annotated[Roster | None, Depends(load_roster)]) -> NewsBatch:
    if roster is None:
        return NewsBatch(stocks=[], unavailable_reason="Authorized Nifty 50 roster not configured")
    now = datetime.now(UTC)
    return NewsBatch(
        stocks=[summarize(snapshot_for(member, now), now) for member in roster.members],
        roster_as_of=roster.as_of,
        roster_source=str(roster.source_url),
        roster_stale=(now.date() - roster.as_of).days > 14,
    )
