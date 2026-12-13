"""Read cached technical, volume and market analysis."""

from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from app.api.fundamentals import load_roster
from app.core.config import settings
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.infrastructure.providers.technical_snapshots import (
    MarketOverview,
    read_snapshot,
    stock_path,
)
from app.services.prediction.historical_readiness import IST
from app.services.technical_analysis import RelativePerformance, TechnicalReport

router = APIRouter(prefix="/technical", tags=["Technical analysis"])


class TechnicalBatch(BaseModel):
    stocks: list[TechnicalReport]
    roster_as_of: str | None = None
    roster_source: str | None = None
    roster_stale: bool | None = None
    unavailable_reason: str | None = None


def freshness(report: TechnicalReport) -> TechnicalReport:
    if (
        report.observation_date is None
        or (datetime.now(IST).date() - report.observation_date).days > 7
    ):
        report.stale = True
    if report.stale:
        for field in ("market_relative", "sector_relative"):
            comparison = getattr(report, field)
            if comparison.status == "available":
                setattr(
                    report,
                    field,
                    RelativePerformance(
                        benchmark=comparison.benchmark, reason="The cached comparison is stale"
                    ),
                )
    return report


def get_stock(member: Member) -> TechnicalReport:
    report = read_snapshot(
        stock_path(Path(settings.TECHNICAL_CACHE), member.symbol, member.isin), TechnicalReport
    )
    if report is None or report.symbol != member.symbol:
        return TechnicalReport(
            symbol=member.symbol, missing_data=["Cached verified technical analysis"]
        )
    return freshness(report)


@router.get("/stocks/{symbol}")
def stock(symbol: str, roster: Annotated[Roster | None, Depends(load_roster)]) -> TechnicalReport:
    if roster is None:
        raise HTTPException(503, "Authorized Nifty 50 roster not configured")
    member = next(
        (entry for entry in roster.members if entry.symbol == symbol.strip().upper()), None
    )
    if member is None:
        raise HTTPException(404, "Stock is absent from the configured Nifty 50 roster")
    return get_stock(member)


@router.get("/nifty50")
def batch(roster: Annotated[Roster | None, Depends(load_roster)]) -> TechnicalBatch:
    if roster is None:
        return TechnicalBatch(
            stocks=[], unavailable_reason="Authorized Nifty 50 roster not configured"
        )
    return TechnicalBatch(
        stocks=[get_stock(row) for row in roster.members],
        roster_as_of=roster.as_of.isoformat(),
        roster_source=str(roster.source_url),
        roster_stale=(datetime.now(IST).date() - roster.as_of).days > 14,
    )


@router.get("/market")
def market_overview() -> MarketOverview:
    overview = read_snapshot(Path(settings.TECHNICAL_CACHE) / "market.json", MarketOverview)
    if overview is None:
        return MarketOverview(
            market=TechnicalReport(symbol="Nifty 50", missing_data=["Cached market history"]),
            india_vix=TechnicalReport(
                symbol="India VIX", missing_data=["Cached India VIX history"]
            ),
        )
    for report in (overview.market, overview.india_vix, *overview.sectors.values()):
        freshness(report)
    return overview
