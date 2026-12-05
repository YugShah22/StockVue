"""Run the verified M5.1 import against local development PostgreSQL."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import groupby
from pathlib import Path
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import yfinance as yf
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import Environment, settings
from app.core.exceptions import DataProviderError, ProviderAuthError, ProviderRateLimitError
from app.domain.entities.company import Company
from app.domain.entities.exchange import Exchange
from app.domain.entities.instrument import Instrument
from app.domain.entities.instrument_history import InstrumentHistory
from app.domain.entities.market_bar import MarketBar
from app.domain.entities.market_holiday import MarketHoliday
from app.domain.enums.asset_type import AssetType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.providers.index_constituents import IndexMembershipEvent
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.repositories.company import PostgresCompanyRepository
from app.infrastructure.database.repositories.corporate_action import (
    PostgresCorporateActionRepository,
)
from app.infrastructure.database.repositories.exchange import PostgresExchangeRepository
from app.infrastructure.database.repositories.index_constituent import (
    PostgresIndexConstituentRepository,
)
from app.infrastructure.database.repositories.ingestion_run import PostgresIngestionRunRepository
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.repositories.instrument_history import (
    PostgresInstrumentHistoryRepository,
)
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.database.repositories.market_holiday import PostgresMarketHolidayRepository
from app.infrastructure.database.repositories.quarantined_corporate_action import (
    PostgresQuarantinedCorporateActionRepository,
)
from app.infrastructure.providers.development.yfinance_corporate_actions import (
    YFinanceCorporateActionsProvider,
)
from app.infrastructure.providers.development.yfinance_market_data import YFinanceMarketDataProvider
from app.infrastructure.providers.index_constituents_csv import CsvIndexConstituentsProvider
from app.services.corporate_action_ingestion import CorporateActionIngestionService
from app.services.index_constituent_ingestion import IndexConstituentIngestionService
from app.services.price_ingestion import PriceIngestionService

_NSE = ExchangeCode("NSE")
_BAR_SCALE = Decimal("0.000001")
_IST = ZoneInfo("Asia/Kolkata")
_RENAME_DATE = date(2026, 2, 27)
_LTIM_ISIN = "INE214T01019"
_SECURITIES = {
    "INE070A01015": ("SHREECEM", "Shree Cement Limited"),
    "INE628A01036": ("UPL", "UPL Limited"),
    "INE361B01024": ("DIVISLAB", "Divi's Laboratories Limited"),
    _LTIM_ISIN: ("LTM", "LTM Limited"),
}
_HOLIDAYS_2025 = {
    "02-26": "Mahashivratri",
    "03-14": "Holi",
    "03-31": "Id-Ul-Fitr",
    "04-10": "Shri Mahavir Jayanti",
    "04-14": "Dr. Baba Saheb Ambedkar Jayanti",
    "04-18": "Good Friday",
    "05-01": "Maharashtra Day",
    "08-15": "Independence Day",
    "08-27": "Ganesh Chaturthi",
    "10-02": "Mahatma Gandhi Jayanti / Dussehra",
    "10-22": "Diwali Balipratipada",
    "11-05": "Prakash Gurpurb Sri Guru Nanak Dev",
    "12-25": "Christmas",
}


def verify_target(environment: Environment, database_url: str) -> None:
    url = make_url(database_url)
    if (
        environment != Environment.DEVELOPMENT
        or url.get_backend_name() != "postgresql"
        or url.host not in {"localhost", "127.0.0.1", "::1"}
        or url.database != "stockvue"
        or url.query
    ):
        raise ValueError("Historical import requires the local stockvue development database")


class HistoricalYahooPrices(YFinanceMarketDataProvider):
    """Match PostgreSQL NUMERIC scale before the service compares existing rows."""

    name = "YFinanceMarketDataProvider"

    def get_bars(
        self, instrument_id: UUID, start: datetime, end: datetime, interval: str
    ) -> list[MarketBar]:
        bars = super().get_bars(instrument_id, start, end, interval)
        if not bars:
            raise DataProviderError("No Yahoo daily bars returned for the requested period")
        return [
            replace(
                bar,
                open=bar.open.quantize(_BAR_SCALE, rounding=ROUND_HALF_UP),
                high=bar.high.quantize(_BAR_SCALE, rounding=ROUND_HALF_UP),
                low=bar.low.quantize(_BAR_SCALE, rounding=ROUND_HALF_UP),
                close=bar.close.quantize(_BAR_SCALE, rounding=ROUND_HALF_UP),
                volume=bar.volume.quantize(_BAR_SCALE, rounding=ROUND_HALF_UP),
            )
            for bar in bars
        ]


def prepare_events(events: list[IndexMembershipEvent]) -> list[IndexMembershipEvent]:
    """Require closed, ordered intervals and resolve the verified historical alias."""
    prepared = []
    open_intervals: dict[str, date] = {}
    for event in events:
        isin = event.isin
        if (
            isin is None
            or isin not in _SECURITIES
            or event.exchange_code != "NSE"
            or not event.source
            or not event.source_reference
            or event.recorded_at is None
        ):
            raise ValueError("Events require a verified NSE identity, knowledge date and source")
        symbol = _SECURITIES[isin][0]
        expected = "LTIM" if isin == _LTIM_ISIN and event.effective_date < _RENAME_DATE else symbol
        if event.symbol != expected:
            raise ValueError(f"Symbol {event.symbol} does not match verified identity {isin}")
        if event.action == "add" and isin not in open_intervals:
            open_intervals[isin] = event.effective_date
        elif (
            event.action == "remove"
            and isin in open_intervals
            and open_intervals[isin] < event.effective_date
        ):
            del open_intervals[isin]
        else:
            raise ValueError(f"Invalid membership transition for {event.symbol}")
        prepared.append(replace(event, symbol=symbol))
    if not prepared or open_intervals:
        raise ValueError("Provide verified add/remove pairs with closed membership coverage")
    return prepared


def seed_security_master(session: Session, events: list[IndexMembershipEvent]) -> list[Instrument]:
    exchanges = PostgresExchangeRepository(session)
    instruments = PostgresInstrumentRepository(session)
    companies = PostgresCompanyRepository(session)
    history = PostgresInstrumentHistoryRepository(session)
    exchange = exchanges.get_by_code(_NSE)
    if exchange is None:
        exchange = Exchange(uuid4(), _NSE, "National Stock Exchange", "India", _IST)
        exchanges.save(exchange)
    selected = []
    for isin in dict.fromkeys(event.isin for event in events):
        assert isin is not None
        ticker, name = _SECURITIES[isin]
        instrument = instruments.get_by_symbol(Symbol(ticker), _NSE)
        if instrument is None:
            company = Company(uuid4(), name, name, "India")
            companies.save(company)
            instrument = Instrument(
                uuid4(),
                company.company_id,
                ISIN(isin),
                Symbol(ticker),
                AssetType.EQUITY,
                status=InstrumentStatus.ACTIVE,
                exchange_code=_NSE,
            )
            instruments.save(instrument)
        if str(instrument.isin) != isin:
            raise ValueError(f"Security master ISIN mismatch for {ticker}")
        if isin == _LTIM_ISIN and not history.get_by_instrument_id(instrument.instrument_id):
            history.save(
                InstrumentHistory(
                    uuid4(),
                    instrument.instrument_id,
                    "LTIM",
                    exchange.exchange_id,
                    date(2023, 7, 13),
                    _RENAME_DATE - timedelta(days=1),  # Instrument history ends inclusively.
                    "NSE Indices 2023-07-04; NSE/CML/72948",
                )
            )
            history.save(
                InstrumentHistory(
                    uuid4(),
                    instrument.instrument_id,
                    "LTM",
                    exchange.exchange_id,
                    _RENAME_DATE,
                    reason="NSE/CML/72948",
                )
            )
        selected.append(instrument)

    holidays = PostgresMarketHolidayRepository(session)
    for month_day, name in _HOLIDAYS_2025.items():
        day = date.fromisoformat(f"2025-{month_day}")
        if holidays.get_by_date(exchange.exchange_id, day) is None:
            holidays.save(
                MarketHoliday(uuid4(), exchange.exchange_id, day, f"{name} (NSE/CMTR/65587)")
            )
    return selected


def ingest_market_data(session: Session, instrument_id: UUID, start: date, end: date) -> bool:
    instruments = PostgresInstrumentRepository(session)
    runs = PostgresIngestionRunRepository(session)
    prices = PriceIngestionService(
        instruments,
        PostgresMarketBarRepository(session),
        HistoricalYahooPrices(instruments),
        runs,
    )
    actions = CorporateActionIngestionService(
        instruments,
        PostgresCorporateActionRepository(session),
        YFinanceCorporateActionsProvider(instruments),
        PostgresQuarantinedCorporateActionRepository(session),
        runs,
    )
    success = True
    try:
        result = prices.ingest_bars(
            instrument_id,
            datetime.combine(start, time.min, _IST),
            datetime.combine(end + timedelta(days=1), time.min, _IST),
            "1d",
            quarantine_invalid=True,
        )
        print(
            "Prices",
            instrument_id,
            result.received_count,
            result.inserted_count,
            result.updated_count,
            result.skipped_count,
            result.quarantined_count,
        )
        success = result.received_count > 0 and result.quarantined_count == 0
    except (DataProviderError, ProviderAuthError, ProviderRateLimitError) as exc:
        print("Prices unavailable", instrument_id, type(exc).__name__)
        success = False
    session.commit()
    try:
        actions_result = actions.ingest(instrument_id, start, end)
        success = success and actions_result.quarantined_count == 0
        print(
            "Actions",
            instrument_id,
            actions_result.received_count,
            actions_result.inserted_count,
            actions_result.updated_count,
            actions_result.skipped_count,
            actions_result.quarantined_count,
        )
    except (DataProviderError, ProviderAuthError, ProviderRateLimitError) as exc:
        print("Actions unavailable", instrument_id, type(exc).__name__)
        success = False
    session.commit()
    return success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--index", required=True, choices=[IndexCode.NIFTY_50.value])
    parser.add_argument(
        "--membership", type=Path, default=Path(__file__).with_name("m5_membership.csv")
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    provider = CsvIndexConstituentsProvider(args.membership)
    events = prepare_events(provider.get_membership_events(args.index))
    print(
        f"{args.index}: {len(events)} sourced transitions, Yahoo daily data {args.start} to {args.end}"
    )
    if not args.apply:
        return 0
    verify_target(settings.ENVIRONMENT, settings.database_url)
    # Yahoo otherwise suppresses some request errors and returns empty action series.
    yf.config.debug.hide_exceptions = False
    engine = create_engine(settings.database_url, connect_args={"connect_timeout": 5})
    with Session(engine) as session:
        connection = session.connection()
        if connection.exec_driver_sql("SELECT current_database(), current_schema()").one() != (
            "stockvue",
            "public",
        ):
            raise ValueError("Unexpected database or schema")
        instruments = seed_security_master(session, events)
        service = IndexConstituentIngestionService(
            PostgresInstrumentRepository(session),
            PostgresIndexConstituentRepository(session),
            provider,
            PostgresIngestionRunRepository(session),
        )
        # Separate announcements so the ingestion service preserves each knowledge version.
        for _, batch in groupby(events, key=lambda event: event.effective_date):
            result = service.ingest(args.index, events=list(batch), strict=True)
            print(
                "Membership",
                result.inserted_count,
                result.superseded_count,
                result.skipped_count,
                result.quarantined_count,
            )
        session.commit()
        outcomes = []
        print("Summary columns: instrument, received, inserted, updated, skipped, quarantined")
        for instrument in instruments:
            print(instrument.symbol, instrument.isin, instrument.instrument_id)
            outcomes.append(
                ingest_market_data(session, instrument.instrument_id, args.start, args.end)
            )
    return int(not all(outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
