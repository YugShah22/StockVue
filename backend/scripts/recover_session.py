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
    name = "NSE EQ cm02MAR2024bhav.csv.zip (factor 1)"

    def __init__(self, bar: MarketBar) -> None:
        self.bar = bar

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


def recover(session: Session, securities: tuple[Security, ...]) -> None:
    reports = {}
    for number in (1, 2, 4):
        url = f"https://archives.nseindia.com/content/historical/EQUITIES/2024/MAR/cm{number:02d}MAR2024bhav.csv.zip"
        with urlopen(url, timeout=15) as response, ZipFile(BytesIO(response.read())) as archive:
            rows = csv.DictReader(archive.read(archive.namelist()[0]).decode().splitlines())
            reports[number] = [r for r in rows if r["SERIES"] == "EQ"]
    for s in securities:
        if s.quarantined or any(
            date(2024, 3, 1) <= a.execution_date <= date(2024, 3, 4) for a in s.actions
        ):
            raise ValueError(f"Ambiguous adjustment window for {s.isin}")
        for number in (1, 4, 2):
            day = date(2024, 3, number)
            (row,) = [r for r in reports[number] if r["ISIN"] == s.isin]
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
            if number != 2 or existing:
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
                    SessionPrices(bar),
                    PostgresIngestionRunRepository(session),
                ).ingest_bars(s.instrument_id, stamp, stamp, "1d")
