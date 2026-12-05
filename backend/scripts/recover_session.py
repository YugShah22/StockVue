"""Recover the missing special session only where NSE and stored share bases agree."""

import csv
from datetime import date, datetime, time
from decimal import Decimal
from io import BytesIO
from urllib.request import urlopen
from uuid import UUID
from zipfile import ZipFile

from sqlalchemy.orm import Session

from app.domain.entities.market_bar import MarketBar
from app.domain.enums.price_basis import PriceBasis
from app.infrastructure.database.repositories.ingestion_run import PostgresIngestionRunRepository
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.providers.development.yfinance_market_data import YFinanceMarketDataProvider
from app.services.prediction.historical_readiness import IST, Security
from app.services.price_ingestion import PriceIngestionService


class SessionPrices(YFinanceMarketDataProvider):
    def __init__(self, bar: MarketBar, archive_name: str) -> None:
        self.bar = bar
        self.name = f"NSE EQ {archive_name} (factor 1)"

    def get_bars(
        self, instrument_id: UUID, start: datetime, end: datetime, interval: str
    ) -> list[MarketBar]:
        if (
            instrument_id != self.bar.instrument_id
            or not start <= self.bar.timestamp <= end
            or interval != "1d"
        ):
            raise ValueError("Unexpected recovery request")
        return [self.bar]


SPECIAL_SESSIONS = (
    (date(2024, 1, 19), date(2024, 1, 20), date(2024, 1, 23)),
    (date(2024, 3, 1), date(2024, 3, 2), date(2024, 3, 4)),
    (date(2020, 1, 31), date(2020, 2, 1), date(2020, 2, 3)),
    (date(2023, 11, 10), date(2023, 11, 12), date(2023, 11, 13)),
    (date(2024, 5, 17), date(2024, 5, 18), date(2024, 5, 21)),
)


def recover(session: Session, securities: tuple[Security, ...]) -> None:
    for previous, special, following in SPECIAL_SESSIONS:
        _recover_session(session, securities, previous, special, following)


def _archive_name(day: date) -> str:
    return f"cm{day.strftime('%d%b%Y').upper()}bhav.csv.zip"


def _recover_session(
    session: Session,
    securities: tuple[Security, ...],
    previous: date,
    special: date,
    following: date,
) -> None:
    reports = {}
    for day in (previous, special, following):
        month = day.strftime("%b").upper()
        url = (
            f"https://archives.nseindia.com/content/historical/EQUITIES/"
            f"{day.year}/{month}/{_archive_name(day)}"
        )
        with urlopen(url, timeout=15) as response, ZipFile(BytesIO(response.read())) as archive:
            rows = csv.DictReader(archive.read(archive.namelist()[0]).decode().splitlines())
            reports[day] = [r for r in rows if r["SERIES"] == "EQ"]
    for s in securities:
        # A historical-only import may end before this recovery window.
        if s.bars:
            first = min(b.timestamp.date() for b in s.bars)
            last = max(b.timestamp.date() for b in s.bars)
            if last < previous or first > following:
                continue
        if s.quarantined or any(previous <= a.execution_date <= following for a in s.actions):
            raise ValueError(f"Ambiguous adjustment window for {s.isin}")
        for day in (previous, following, special):
            (row,) = [r for r in reports[day] if r["ISIN"] == s.isin]
            if datetime.strptime(row["TIMESTAMP"], "%d-%b-%Y").date() != day:
                raise ValueError("Unexpected bhavcopy date")
            stamp = datetime.combine(day, time.min, IST)
            bar = MarketBar(
                s.instrument_id,
                stamp,
                Decimal(row["OPEN"]),
                Decimal(row["HIGH"]),
                Decimal(row["LOW"]),
                Decimal(row["CLOSE"]),
                Decimal(row["TOTTRDQTY"]),
                price_basis=PriceBasis.SPLIT_ADJUSTED,
            )
            existing = [b for b in s.bars if b.timestamp.date() == day]
            if day != special or existing:
                (stored,) = existing
                if (
                    stored.price_basis != bar.price_basis
                    or stored.volume != bar.volume
                    or any(
                        round(getattr(stored, k), 2) != getattr(bar, k)
                        for k in ("open", "high", "low", "close")
                    )
                ):
                    raise ValueError(f"NSE basis mismatch for {s.isin} on {day}")
            else:
                PriceIngestionService(
                    PostgresInstrumentRepository(session),
                    PostgresMarketBarRepository(session),
                    SessionPrices(bar, _archive_name(day)),
                    PostgresIngestionRunRepository(session),
                ).ingest_bars(s.instrument_id, stamp, stamp, "1d")
