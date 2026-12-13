"""Refresh every constituent from locally staged, authorized financial snapshots."""

import argparse
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import select

from app.core.config import settings
from app.domain.entities.company import Company
from app.domain.entities.exchange import Exchange
from app.domain.entities.instrument import Instrument
from app.domain.enums.asset_type import AssetType
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.models.instrument import InstrumentModel
from app.infrastructure.database.repositories.company import PostgresCompanyRepository
from app.infrastructure.database.repositories.exchange import PostgresExchangeRepository
from app.infrastructure.database.repositories.fundamental_record import (
    PostgresFundamentalRecordRepository,
)
from app.infrastructure.database.repositories.ingestion_run import PostgresIngestionRunRepository
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.session import SessionLocal
from app.infrastructure.providers.fundamental_snapshots import (
    Member,
    Roster,
    SnapshotFundamentalsProvider,
)
from app.services.fundamentals_ingestion import FundamentalsIngestionService

NSE = ExchangeCode("NSE")


def refresh_member(member: Member, directory: Path) -> int:
    with SessionLocal.begin() as session:
        exchanges = PostgresExchangeRepository(session)
        exchange = exchanges.get_by_code(NSE)
        if exchange is None:
            exchange = Exchange(
                uuid4(), NSE, "National Stock Exchange", "India", ZoneInfo("Asia/Kolkata")
            )
            exchanges.save(exchange)
        instruments = PostgresInstrumentRepository(session)
        instrument = instruments.get_by_symbol(Symbol(member.symbol), NSE)
        if instrument is None:
            other_listing = session.scalar(
                select(InstrumentModel.symbol).where(
                    InstrumentModel.exchange_id == exchange.exchange_id,
                    InstrumentModel.isin == member.isin,
                )
            )
            if other_listing is not None:
                raise ValueError("Resolve the existing NSE symbol change in the security master")
            company = Company(uuid4(), member.name, member.name, "India")
            PostgresCompanyRepository(session).save(company)
            instrument = Instrument(
                uuid4(),
                company.company_id,
                ISIN(member.isin),
                Symbol(member.symbol),
                AssetType.EQUITY,
                InstrumentStatus.ACTIVE,
                NSE,
            )
            instruments.save(instrument)
        if str(instrument.isin) != member.isin or instrument.asset_type != AssetType.EQUITY:
            raise ValueError("Roster identity conflicts with the security master")

    with SessionLocal() as session:
        service = FundamentalsIngestionService(
            PostgresInstrumentRepository(session),
            PostgresFundamentalRecordRepository(session),
            SnapshotFundamentalsProvider(PostgresInstrumentRepository(session), directory),
            PostgresIngestionRunRepository(session),
        )
        today = datetime.now(UTC).date()
        try:
            result = service.ingest(instrument.instrument_id, today - timedelta(days=1100), today)
        except Exception:
            if session.is_active:
                session.commit()
            raise
        session.commit()
        return result.received_count


def refresh_batch(
    roster: Roster, directory: Path, refresh: Callable[[Member, Path], int] = refresh_member
) -> int:
    failed = 0
    for member in roster.members:
        try:
            count = refresh(member, directory)
        except Exception as exc:
            # Avoid printing provider payloads or connection credentials.
            print(f"{member.symbol}: refresh failed ({type(exc).__name__})")
            failed += 1
        else:
            print(f"{member.symbol}: {count} source facts processed")
    print(f"Processed {len(roster.members)} stocks, {failed} failed")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, required=True)
    args = parser.parse_args()
    if settings.FUNDAMENTAL_ROSTER is None:
        parser.error("Configure FUNDAMENTAL_ROSTER with an authorized roster file")
    assert settings.FUNDAMENTAL_ROSTER is not None
    try:
        roster = Roster.model_validate_json(Path(settings.FUNDAMENTAL_ROSTER).read_bytes())
    except (OSError, ValueError):
        parser.error("The configured roster is unreadable or invalid")
    if (datetime.now(UTC).date() - roster.as_of).days > 14:
        parser.error("The configured roster has not been verified within 14 days")
    return int(refresh_batch(roster, args.snapshots) != 0)


if __name__ == "__main__":
    raise SystemExit(main())
