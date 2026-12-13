"""PostgreSQL integration tests for M1.4 Data Ingestion Reliability."""

from __future__ import annotations

import importlib.util
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import InstrumentNotFoundError
from app.domain.entities.company import Company
from app.domain.entities.exchange import Exchange
from app.domain.entities.fundamental_record import FundamentalRecord
from app.domain.entities.instrument import Instrument
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.asset_type import AssetType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.providers.corporate_actions import RawCorporateActionEvent
from app.domain.providers.index_constituents import IndexMembershipEvent
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.repositories.company import PostgresCompanyRepository
from app.infrastructure.database.repositories.corporate_action import (
    PostgresCorporateActionRepository,
)
from app.infrastructure.database.repositories.exchange import PostgresExchangeRepository
from app.infrastructure.database.repositories.fundamental_record import (
    PostgresFundamentalRecordRepository,
)
from app.infrastructure.database.repositories.index_constituent import (
    PostgresIndexConstituentRepository,
)
from app.infrastructure.database.repositories.ingestion_run import (
    PostgresIngestionRunRepository,
)
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.database.repositories.quarantined_corporate_action import (
    PostgresQuarantinedCorporateActionRepository,
)
from app.services.corporate_action_ingestion import CorporateActionIngestionService
from app.services.fundamentals_ingestion import FundamentalsIngestionService
from app.services.index_constituent_ingestion import IndexConstituentIngestionService
from app.services.price_ingestion import PriceIngestionService
from app.services.retry import RetryPolicy


def _setup_instrument(db_session: Session, symbol: str, isin: str) -> Instrument:
    company = Company(
        company_id=uuid4(),
        name=f"{symbol} Ltd",
        legal_name=f"{symbol} Limited",
        country="India",
    )
    exch_repo = PostgresExchangeRepository(db_session)
    exchange = exch_repo.get_by_code(ExchangeCode("NSE"))
    if exchange is None:
        exchange = Exchange(
            exchange_id=uuid4(),
            code=ExchangeCode("NSE"),
            name="National Stock Exchange",
            country="India",
            timezone=ZoneInfo("Asia/Kolkata"),
        )
        exch_repo.save(exchange)

    instrument = Instrument(
        instrument_id=uuid4(),
        company_id=company.company_id,
        isin=ISIN(isin),
        symbol=Symbol(symbol),
        asset_type=AssetType.EQUITY,
        exchange_code=exchange.code,
        status=InstrumentStatus.ACTIVE,
    )
    PostgresCompanyRepository(db_session).save(company)
    PostgresInstrumentRepository(db_session).save(instrument)
    return instrument


def _load_migration_module(filename: str) -> Any:
    mig_path = Path(__file__).resolve().parents[3] / "alembic" / "versions" / filename
    spec = importlib.util.spec_from_file_location(f"m14_mig_{mig_path.stem}", mig_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_postgres_savepoint_rollback_on_midbatch_db_error_preserves_failed_audit(
    db_session: Session,
) -> None:
    """Mid-batch DB failure must roll back partial saves cleanly AND still persist FAILED IngestionRun."""
    inst = _setup_instrument(db_session, "M14ROLL", "INE140000001")
    inst_repo = PostgresInstrumentRepository(db_session)
    fund_repo = PostgresFundamentalRecordRepository(db_session)
    run_repo = PostgresIngestionRunRepository(db_session)

    r1 = FundamentalRecord(
        instrument_id=inst.instrument_id,
        period_end=date(2026, 3, 31),
        metric_name="revenue",
        value=Decimal("1000"),
        fiscal_year=2026,
        fiscal_quarter=None,
    )
    r2 = FundamentalRecord(
        instrument_id=inst.instrument_id,
        period_end=date(2026, 3, 31),
        metric_name="net_income",
        value=Decimal("250"),
        fiscal_year=2026,
        fiscal_quarter=None,
    )
    provider = MagicMock()
    provider.name = "mock"
    provider.get_fundamentals.return_value = [r1, r2]

    # Inject a simulated DB IntegrityError on the 2nd save inside the batch
    original_save = fund_repo.save
    call_count = 0

    def failing_second_save(rec: FundamentalRecord) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise IntegrityError("simulated constraint failure", None, BaseException("db fail"))
        original_save(rec)

    svc = FundamentalsIngestionService(
        instrument_repository=inst_repo,
        fundamental_record_repository=fund_repo,
        fundamentals_provider=provider,
        ingestion_run_repository=run_repo,
    )

    with (
        patch.object(fund_repo, "save", side_effect=failing_second_save),
        pytest.raises(IntegrityError),
    ):
        svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))

    # 1. r1 was rolled back via savepoint -> zero partial rows persisted!
    assert fund_repo.get_by_instrument_and_period(inst.instrument_id, date(2026, 3, 31)) == []

    # 2. Outer session stayed healthy -> FAILED IngestionRun persisted cleanly in PostgreSQL!
    failed_run = run_repo.get_latest_run("fundamentals", inst.instrument_id)
    assert failed_run is not None
    assert failed_run.status == "FAILED"
    assert failed_run.error_message is not None

    # 3. Safe retry after interruption persists both records cleanly & idempotently
    retry_res = svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))
    assert retry_res.inserted_count == 2

    retry_again = svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))
    assert retry_again.inserted_count == 0
    assert retry_again.skipped_count == 2
    assert len(fund_repo.get_by_instrument_and_period(inst.instrument_id, date(2026, 3, 31))) == 2
    success_run = run_repo.get_latest_run("fundamentals", inst.instrument_id)
    assert success_run is not None
    assert success_run.status == "SUCCESS"


def test_postgres_mixed_partial_runs_and_null_fundamental_uniqueness(
    db_session: Session,
) -> None:
    inst = _setup_instrument(db_session, "M14MIX", "INE140000002")
    inst_repo = PostgresInstrumentRepository(db_session)
    bar_repo = PostgresMarketBarRepository(db_session)
    ca_repo = PostgresCorporateActionRepository(db_session)
    q_repo = PostgresQuarantinedCorporateActionRepository(db_session)
    fund_repo = PostgresFundamentalRecordRepository(db_session)
    idx_repo = PostgresIndexConstituentRepository(db_session)
    run_repo = PostgresIngestionRunRepository(db_session)

    # 1. PriceIngestion mixed batch (quarantine_invalid=True) + transient retry in PostgreSQL
    t0 = datetime(2026, 9, 1, 9, 15, tzinfo=UTC)
    good_bar = MarketBar(
        instrument_id=inst.instrument_id,
        timestamp=t0,
        open=Decimal("100"),
        high=Decimal("105"),
        low=Decimal("98"),
        close=Decimal("102"),
        volume=Decimal("5000"),
    )
    bad_bar = MarketBar(
        instrument_id=uuid4(),  # wrong instrument
        timestamp=datetime(2026, 9, 2, 9, 15, tzinfo=UTC),
        open=Decimal("100"),
        high=Decimal("105"),
        low=Decimal("98"),
        close=Decimal("102"),
        volume=Decimal("5000"),
    )
    bar_provider = MagicMock()
    bar_provider.name = "mock"
    bar_provider.get_bars.side_effect = [TimeoutError("timed out"), [good_bar, bad_bar]]
    delays: list[float] = []
    p_svc = PriceIngestionService(
        inst_repo,
        bar_repo,
        bar_provider,
        ingestion_run_repository=run_repo,
        retry_policy=RetryPolicy(max_attempts=3, initial_delay_seconds=0.1, max_delay_seconds=1.0),
        sleep=delays.append,
    )
    p_res = p_svc.ingest_bars(
        inst.instrument_id,
        datetime(2026, 9, 1, 0, 0, tzinfo=UTC),
        datetime(2026, 9, 5, 0, 0, tzinfo=UTC),
        "1d",
        quarantine_invalid=True,
    )
    assert delays == [0.1]
    assert p_res.inserted_count == 1
    assert p_res.quarantined_count == 1
    p_run = run_repo.get_latest_run("price", inst.instrument_id)
    assert p_run is not None
    assert p_run.status == "PARTIALLY_FAILED"
    assert p_run.quarantined_count == 1

    # 2. CorporateActionIngestion mixed batch persists PARTIALLY_FAILED in PostgreSQL
    ca_provider = MagicMock()
    ca_provider.name = "mock"
    ca_provider.get_corporate_actions.return_value = [
        RawCorporateActionEvent(
            instrument_id=inst.instrument_id,
            raw_type="split",
            execution_date=date(2026, 5, 1),
            value=Decimal("2"),
        ),
        RawCorporateActionEvent(
            instrument_id=inst.instrument_id,
            raw_type="demerger",
            execution_date=date(2026, 6, 1),
            value=Decimal("1"),
            description="Demerger",
        ),
    ]
    ca_svc = CorporateActionIngestionService(
        inst_repo,
        ca_repo,
        ca_provider,
        quarantined_action_repository=q_repo,
        ingestion_run_repository=run_repo,
    )
    ca_res = ca_svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))
    assert ca_res.inserted_count == 1
    assert ca_res.quarantined_count == 1
    ca_run = run_repo.get_latest_run("corporate_actions", inst.instrument_id)
    assert ca_run is not None
    assert ca_run.status == "PARTIALLY_FAILED"
    assert ca_run.quarantined_count == 1

    # 3. IndexConstituentIngestion mixed batch persists PARTIALLY_FAILED in PostgreSQL
    idx_svc = IndexConstituentIngestionService(
        inst_repo, idx_repo, ingestion_run_repository=run_repo
    )
    idx_res = idx_svc.ingest(
        IndexCode.NIFTY_50,
        events=[
            IndexMembershipEvent("NIFTY_50", "M14MIX", "add", date(2025, 1, 1), "NSE Archive"),
            IndexMembershipEvent(
                "NIFTY_50", "MISSING_INST", "add", date(2025, 1, 1), "NSE Archive"
            ),
        ],
    )
    assert idx_res.inserted_count == 1
    assert idx_res.quarantined_count == 1
    idx_run = run_repo.get_latest_run("index_constituents")
    assert idx_run is not None
    assert idx_run.status == "PARTIALLY_FAILED"
    assert idx_run.quarantined_count == 1

    # 4. PostgreSQL NULL-safe fundamental uniqueness blocks duplicate annual rows (fiscal_quarter=None)
    annual_1 = FundamentalRecord(
        instrument_id=inst.instrument_id,
        period_end=date(2026, 3, 31),
        metric_name="ebitda",
        value=Decimal("500"),
        fiscal_year=2026,
        fiscal_quarter=None,
    )
    annual_dup = FundamentalRecord(
        instrument_id=inst.instrument_id,
        period_end=date(2026, 3, 31),
        metric_name="ebitda",
        value=Decimal("501"),
        fiscal_year=2026,
        fiscal_quarter=None,
    )
    fund_repo.save(annual_1)
    sp = db_session.begin_nested()
    with pytest.raises(IntegrityError):
        fund_repo.save(annual_dup)
    sp.rollback()

    # 5. Fundamentals restatement advancing published_at with available_at=None persists & reloads cleanly
    t1 = datetime(2026, 4, 1, 9, 0, tzinfo=UTC)
    t2 = t1 + timedelta(days=5)
    f_provider = MagicMock()
    f_provider.name = "mock"
    f_provider.get_fundamentals.return_value = [
        FundamentalRecord(
            instrument_id=inst.instrument_id,
            period_end=date(2026, 3, 31),
            metric_name="revenue",
            value=Decimal("1000"),
            fiscal_year=2026,
            fiscal_quarter=None,
            published_at=t1,
            available_at=t1,
        )
    ]
    f_svc = FundamentalsIngestionService(
        inst_repo, fund_repo, f_provider, ingestion_run_repository=run_repo
    )
    f_svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))

    f_provider.get_fundamentals.return_value = [
        FundamentalRecord(
            instrument_id=inst.instrument_id,
            period_end=date(2026, 3, 31),
            metric_name="revenue",
            value=Decimal("1050"),
            fiscal_year=2026,
            fiscal_quarter=None,
            published_at=t2,
            available_at=None,
        )
    ]
    f_upd = f_svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))
    assert f_upd.updated_count == 1
    assert fund_repo.get_as_of(inst.instrument_id, t1, metric_name="revenue") == []
    reloaded = fund_repo.get_as_of(inst.instrument_id, t2, metric_name="revenue")
    assert len(reloaded) == 1
    assert reloaded[0].published_at == t2
    assert reloaded[0].available_at == t2

    # 6. Unknown instrument_id raises InstrumentNotFoundError cleanly without FK poisoning session
    missing_id = uuid4()
    with pytest.raises(InstrumentNotFoundError):
        p_svc.ingest_bars(
            missing_id,
            datetime(2026, 9, 1, 0, 0, tzinfo=UTC),
            datetime(2026, 9, 2, 0, 0, tzinfo=UTC),
            "1d",
        )
    with pytest.raises(InstrumentNotFoundError):
        f_svc.ingest(missing_id, date(2026, 1, 1), date(2026, 12, 31))
    with pytest.raises(InstrumentNotFoundError):
        ca_svc.ingest(missing_id, date(2026, 1, 1), date(2026, 12, 31))
    # Session remains completely healthy for subsequent DB queries
    assert inst_repo.get_by_id(inst.instrument_id) is not None


def test_alembic_m14_migration_upgrade_and_downgrade(db_engine: Engine) -> None:
    """Execute full Alembic chain + M1.4 upgrade/downgrade in an isolated PostgreSQL schema."""
    tmp_schema = f"m14_mig_{uuid4().hex[:8]}"
    revisions_pre_m14 = [
        "a4a086de3451_initial_database_schema.py",
        "8df8fbb0ba67_add_market_bars.py",
        "347812d99574_add_fundamental_records.py",
        "9d0727a166ef_use_numeric_precision_for_market_bars.py",
        "18687e148f76_add_corporate_actions.py",
        "c5b169a9b0c2_add_ingestion_runs.py",
        "d4f8b2a19c30_m12_price_basis_and_corporate_action_hardening.py",
        "e7c19f3a8b21_m13_historical_index_constituents.py",
    ]
    m14_mig = _load_migration_module("f1a9c4e20d11_m14_ingestion_reliability.py")

    with db_engine.connect() as conn:
        try:
            conn.execute(text(f"CREATE SCHEMA {tmp_schema}"))
            conn.execute(text(f"SET search_path TO {tmp_schema}, public"))

            mig_ctx = MigrationContext.configure(conn)
            with Operations.context(mig_ctx):
                for rev_file in revisions_pre_m14:
                    _load_migration_module(rev_file).upgrade()
                m14_mig.upgrade()

            raw_cols: list[Any] = list(
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = :sch AND table_name = 'ingestion_runs'"
                    ),
                    {"sch": tmp_schema},
                )
                .scalars()
                .all()
            )
            assert "quarantined_count" in [str(c) for c in raw_cols]

            raw_idx: list[Any] = list(
                conn.execute(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = :sch AND tablename = 'fundamental_records'"
                    ),
                    {"sch": tmp_schema},
                )
                .scalars()
                .all()
            )
            assert "ux_fundamental_records_natural_key" in [str(i) for i in raw_idx]

            with Operations.context(mig_ctx):
                m14_mig.downgrade()

            raw_cols_after: list[Any] = list(
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = :sch AND table_name = 'ingestion_runs'"
                    ),
                    {"sch": tmp_schema},
                )
                .scalars()
                .all()
            )
            assert "quarantined_count" not in [str(c) for c in raw_cols_after]
            conn.commit()
        finally:
            conn.rollback()
            conn.execute(text("SET search_path TO public"))
            conn.execute(text(f"DROP SCHEMA IF EXISTS {tmp_schema} CASCADE"))
            conn.commit()
