"""Reproduce the restricted M5.2 report without training models."""

import argparse
import json
from datetime import date, datetime
from pathlib import Path
from uuid import uuid4

from scripts.ingest_historical import verify_target
from scripts.recover_session import recover
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.domain.entities.market_holiday import MarketHoliday
from app.domain.enums.index_code import IndexCode
from app.domain.value_objects.exchange_code import ExchangeCode
from app.infrastructure.database.repositories.corporate_action import (
    PostgresCorporateActionRepository,
)
from app.infrastructure.database.repositories.exchange import PostgresExchangeRepository
from app.infrastructure.database.repositories.index_constituent import (
    PostgresIndexConstituentRepository,
)
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.database.repositories.market_holiday import PostgresMarketHolidayRepository
from app.infrastructure.database.repositories.quarantined_corporate_action import (
    PostgresQuarantinedCorporateActionRepository,
)
from app.services.prediction.historical_readiness import (
    IST,
    EconomicHistory,
    Security,
    SessionEvidence,
    assess,
)
from app.services.trading_calendar import TradingCalendarService

BOUNDARIES = {
    "INE214T01019": EconomicHistory(
        date(2022, 12, 5),
        date.max,
        "https://www.ltimindtree.com/annual-report-html-2023/pdf/LTIMindtree_Stats.pdf",
    )
}


def calendar_evidence(session: Session, seed: bool = False) -> SessionEvidence:
    exchange = PostgresExchangeRepository(session).get_by_code(ExchangeCode("NSE"))
    if exchange is None:
        raise ValueError("NSE exchange missing")
    repo = PostgresMarketHolidayRepository(session)
    if seed:
        for md in ("01-22", "01-26", "03-08", "03-25", "03-29", "04-11", "04-17", "03-02"):
            day = date.fromisoformat("2024-" + md)
            special = md == "03-02"
            kind = "half_day" if special else "full_day"
            ref = "NSE/MSD/60677 special session" if special else "NSE/CMTR/59722 closure"
            if md == "01-22":
                ref = "NSE/CMTR/60338 and 60340 rescheduled closure"
            existing = repo.get_by_date(exchange.exchange_id, day)
            if existing is None:
                repo.save(MarketHoliday(uuid4(), exchange.exchange_id, day, ref, kind))
            elif existing.session_type != kind:
                raise ValueError(f"Conflicting calendar entry on {day}")
    start, end = date(2024, 1, 1), date(2024, 4, 30)
    scheduled = TradingCalendarService(repo).get_trading_days(exchange.exchange_id, start, end)
    path = Path(__file__).with_name("m52_sessions.txt")
    confirmed = tuple(date.fromisoformat(line) for line in path.read_text().splitlines())
    # January 20 was a full Saturday session. The holiday model only represents short sessions.
    full_saturday = date(2024, 1, 20)
    if repo.get_by_date(exchange.exchange_id, full_saturday) is not None:
        raise ValueError("Conflicting calendar entry for the January 20 full session")
    if tuple(sorted(set(scheduled) | {full_saturday})) != confirmed:
        raise ValueError("Calendar differs from verified NSE bhavcopies. Check --seed-calendar")
    return SessionEvidence(
        start,
        end,
        confirmed,
        frozenset(confirmed),
        "NSE/CMTR/59722, 60338, 60340, NSE/MSD/60677 and NSE EQ bhavcopies (m52_sessions.txt)",
    )


def load_securities(session: Session) -> tuple[Security, ...]:
    session.execute(text("SET LOCAL TIME ZONE 'Asia/Kolkata'"))
    securities = []
    for uid, isin in session.execute(
        text(
            "SELECT DISTINCT instrument_id,isin FROM instruments JOIN index_constituents "
            "USING(instrument_id) WHERE index_code='NIFTY_50' ORDER BY isin"
        )
    ):
        securities.append(
            Security(
                uid,
                isin,
                tuple(
                    PostgresMarketBarRepository(session).get_bars(
                        uid, datetime(1900, 1, 1, tzinfo=IST), datetime(2100, 1, 1, tzinfo=IST)
                    )
                ),
                tuple(PostgresCorporateActionRepository(session).get_by_instrument(uid)),
                tuple(
                    PostgresIndexConstituentRepository(session).get_for_instrument(
                        IndexCode.NIFTY_50, uid, include_superseded=True
                    )
                ),
                len(PostgresQuarantinedCorporateActionRepository(session).get_by_instrument(uid)),
                BOUNDARIES.get(isin),
            )
        )
    return tuple(securities)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-calendar", action="store_true")
    parser.add_argument("--recover-session", action="store_true")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2024, 4, 30))
    args = parser.parse_args()
    verify_target(settings.ENVIRONMENT, settings.database_url)
    with Session(create_engine(settings.database_url)) as session:
        if session.execute(text("SELECT current_database(),current_schema()")).one() != (
            "stockvue",
            "public",
        ):
            raise ValueError("Unexpected database or schema")
        calendar = calendar_evidence(session, args.seed_calendar)
        if args.recover_session:
            session.execute(text("LOCK TABLE market_bars IN SHARE ROW EXCLUSIVE MODE"))
            recover(session, load_securities(session))
            session.commit()
        if args.seed_calendar:
            session.commit()
        report, _ = assess(load_securities(session), calendar, args.start, args.end)
        print(json.dumps(report, default=str, indent=2))


if __name__ == "__main__":
    main()
