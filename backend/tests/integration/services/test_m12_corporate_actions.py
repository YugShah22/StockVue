"""PostgreSQL integration tests for M1.2 corporate-action & price-basis hardening."""

from __future__ import annotations

import importlib.util
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Engine, text
from sqlalchemy.orm import Session

from app.domain.entities.company import Company
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.exchange import Exchange
from app.domain.entities.instrument import Instrument
from app.domain.entities.market_bar import MarketBar
from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.enums.asset_type import AssetType
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.calculators.forward_return_calculator import (
    ForwardReturnCalculator,
)
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.services.adjusted_price_service import AdjustedPriceService
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.repositories.company import PostgresCompanyRepository
from app.infrastructure.database.repositories.corporate_action import (
    PostgresCorporateActionRepository,
)
from app.infrastructure.database.repositories.exchange import PostgresExchangeRepository
from app.infrastructure.database.repositories.ingestion_run import (
    PostgresIngestionRunRepository,
)
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.database.repositories.quarantined_corporate_action import (
    PostgresQuarantinedCorporateActionRepository,
)
from app.services.features.feature_calculator_registry import create_default_feature_registry
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder
from app.services.price_ingestion import PriceIngestionService
from app.services.price_provenance import PriceProvenanceService


def _setup_instrument(db_session: Session, symbol: str = "M12TEST") -> Instrument:
    company = Company(
        company_id=uuid4(),
        name=f"{symbol} Ltd",
        legal_name=f"{symbol} Limited",
        country="India",
    )
    exchange_repo = PostgresExchangeRepository(db_session)
    exchange = exchange_repo.get_by_code(ExchangeCode("NSE"))
    if exchange is None:
        exchange = Exchange(
            exchange_id=uuid4(),
            code=ExchangeCode("NSE"),
            name="National Stock Exchange",
            country="India",
            timezone=ZoneInfo("Asia/Kolkata"),
        )
        exchange_repo.save(exchange)

    instrument = Instrument(
        instrument_id=uuid4(),
        company_id=company.company_id,
        isin=ISIN("INE999999999"),
        symbol=Symbol(symbol),
        asset_type=AssetType.EQUITY,
        exchange_code=exchange.code,
        status=InstrumentStatus.ACTIVE,
    )
    PostgresCompanyRepository(db_session).save(company)
    PostgresInstrumentRepository(db_session).save(instrument)
    return instrument


def test_postgres_persists_price_basis_multiple_same_day_dividends_and_quarantine(
    db_session: Session,
) -> None:
    inst = _setup_instrument(db_session)
    bar_repo = PostgresMarketBarRepository(db_session)
    ca_repo = PostgresCorporateActionRepository(db_session)
    q_repo = PostgresQuarantinedCorporateActionRepository(db_session)

    bar = MarketBar(
        instrument_id=inst.instrument_id,
        timestamp=datetime(2026, 6, 15, 10, tzinfo=UTC),
        open=Decimal("90"),
        high=Decimal("95"),
        low=Decimal("88"),
        close=Decimal("92"),
        volume=Decimal("10000"),
        price_basis=PriceBasis.SPLIT_ADJUSTED,
    )
    bar_repo.upsert_bars([bar])
    fetched_bar = bar_repo.get_by_instrument_and_timestamp(inst.instrument_id, bar.timestamp)
    assert fetched_bar is not None
    assert fetched_bar.price_basis == PriceBasis.SPLIT_ADJUSTED

    d1 = CorporateAction(
        instrument_id=inst.instrument_id,
        action_type=CorporateActionType.DIVIDEND,
        execution_date=date(2026, 6, 15),
        value=Decimal("5"),
        currency="INR",
        description="Interim Dividend",
        price_basis=PriceBasis.SPLIT_ADJUSTED,
    )
    d2 = CorporateAction(
        instrument_id=inst.instrument_id,
        action_type=CorporateActionType.DIVIDEND,
        execution_date=date(2026, 6, 15),
        value=Decimal("10"),
        currency="INR",
        description="Special Dividend",
        price_basis=PriceBasis.SPLIT_ADJUSTED,
    )
    ca_repo.save(d1)
    ca_repo.save(d2)

    same_day = ca_repo.get_by_instrument_and_date(
        inst.instrument_id, date(2026, 6, 15), action_type=CorporateActionType.DIVIDEND
    )
    assert len(same_day) == 2
    assert sum(d.value for d in same_day) == Decimal("15.000000")

    q = QuarantinedCorporateAction(
        instrument_id=inst.instrument_id,
        raw_action_type="demerger",
        execution_date=date(2026, 7, 1),
        reason="Unsupported demerger",
        raw_value=Decimal("1"),
        provider="TestProvider",
    )
    q_repo.save(q)
    q_list = q_repo.get_by_instrument(inst.instrument_id)
    assert len(q_list) == 1
    assert q_list[0].raw_action_type == "demerger"


def _load_migration_module(filename: str) -> Any:
    mig_path = Path(__file__).resolve().parents[3] / "alembic" / "versions" / filename
    spec = importlib.util.spec_from_file_location(f"mig_{mig_path.stem}", mig_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_alembic_m12_migration_classifies_legacy_rows_as_unknown_never_raw(
    db_engine: Engine,
) -> None:
    """Execute actual Alembic migrations in an isolated PostgreSQL test schema."""
    tmp_schema = f"m12_mig_{uuid4().hex[:8]}"
    revisions_pre_m12 = [
        "a4a086de3451_initial_database_schema.py",
        "8df8fbb0ba67_add_market_bars.py",
        "9d0727a166ef_use_numeric_precision_for_market_bars.py",
        "18687e148f76_add_corporate_actions.py",
        "c5b169a9b0c2_add_ingestion_runs.py",
    ]
    m12_mig = _load_migration_module(
        "d4f8b2a19c30_m12_price_basis_and_corporate_action_hardening.py"
    )

    comp_id = uuid4()
    exch_id = uuid4()
    inst_id = uuid4()
    bar_id_1 = uuid4()
    bar_id_2 = uuid4()
    ca_id_div = uuid4()

    with db_engine.connect() as conn:
        try:
            conn.execute(text(f"CREATE SCHEMA {tmp_schema}"))
            conn.execute(text(f"SET search_path TO {tmp_schema}"))

            mig_ctx = MigrationContext.configure(conn)
            with Operations.context(mig_ctx):
                for rev_file in revisions_pre_m12:
                    _load_migration_module(rev_file).upgrade()

            # Insert pre-M1.2 legacy rows (before price_basis column existed)
            conn.execute(
                text(
                    "INSERT INTO companies (company_id, name, legal_name, country) "
                    "VALUES (:cid, 'Legacy Co', 'Legacy Company Ltd', 'India')"
                ),
                {"cid": comp_id},
            )
            conn.execute(
                text(
                    "INSERT INTO exchanges (exchange_id, code, name, country, timezone) "
                    "VALUES (:eid, 'NSE', 'National Stock Exchange', 'India', 'Asia/Kolkata')"
                ),
                {"eid": exch_id},
            )
            conn.execute(
                text(
                    "INSERT INTO instruments "
                    "(instrument_id, company_id, isin, symbol, asset_type, exchange_id, status, is_primary_listing) "
                    "VALUES (:iid, :cid, 'INE111111111', 'LEGACY', 'equity', :eid, 'active', TRUE)"
                ),
                {"iid": inst_id, "cid": comp_id, "eid": exch_id},
            )
            conn.execute(
                text(
                    "INSERT INTO market_bars "
                    "(market_bar_id, instrument_id, timestamp, open, high, low, close, volume) "
                    "VALUES "
                    "(:b1, :iid, '2022-07-27 09:15:00+00', 95.94, 96.0, 95.0, 95.94, 10000), "
                    "(:b2, :iid, '2022-07-28 09:15:00+00', 96.0, 98.0, 95.5, 97.5, 12000)"
                ),
                {"b1": bar_id_1, "b2": bar_id_2, "iid": inst_id},
            )
            conn.execute(
                text(
                    "INSERT INTO corporate_actions "
                    "(corporate_action_id, instrument_id, action_type, execution_date, value) "
                    "VALUES (:caid, :iid, 'dividend', '2022-06-15', 5.100000)"
                ),
                {"caid": ca_id_div, "iid": inst_id},
            )

            # Run M1.2 upgrade in the isolated schema
            with Operations.context(mig_ctx):
                m12_mig.upgrade()

            raw_bar_bases: list[Any] = list(
                conn.execute(
                    text("SELECT price_basis FROM market_bars WHERE instrument_id = :iid"),
                    {"iid": inst_id},
                )
                .scalars()
                .all()
            )
            bar_bases = [str(v) for v in raw_bar_bases]
            raw_ca_bases: list[Any] = list(
                conn.execute(
                    text("SELECT price_basis FROM corporate_actions WHERE instrument_id = :iid"),
                    {"iid": inst_id},
                )
                .scalars()
                .all()
            )
            ca_bases = [str(v) for v in raw_ca_bases]

            assert bar_bases == ["unknown", "unknown"]
            assert ca_bases == ["unknown"]
            assert "raw" not in bar_bases
            assert "raw" not in ca_bases

            # Unclassified direct SQL insert must also default to 'unknown', not 'raw'
            bar_id_3 = uuid4()
            conn.execute(
                text(
                    "INSERT INTO market_bars "
                    "(market_bar_id, instrument_id, timestamp, open, high, low, close, volume) "
                    "VALUES (:b3, :iid, '2022-07-29 09:15:00+00', 97.5, 99.0, 97.0, 98.5, 11000)"
                ),
                {"b3": bar_id_3, "iid": inst_id},
            )
            b3_basis = str(
                conn.execute(
                    text("SELECT price_basis FROM market_bars WHERE market_bar_id = :b3"),
                    {"b3": bar_id_3},
                ).scalar_one()
            )
            assert b3_basis == "unknown"

            # Verify round-trip downgrade cleanly restores pre-M1.2 schema
            with Operations.context(mig_ctx):
                m12_mig.downgrade()
            raw_cols: list[Any] = list(
                conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = :sch AND table_name = 'market_bars'"
                    ),
                    {"sch": tmp_schema},
                )
                .scalars()
                .all()
            )
            cols = [str(v) for v in raw_cols]
            assert "price_basis" not in cols
            conn.commit()
        finally:
            conn.rollback()
            conn.execute(text("SET search_path TO public"))
            conn.execute(text(f"DROP SCHEMA IF EXISTS {tmp_schema} CASCADE"))
            conn.commit()


def test_legacy_unknown_bars_fail_closed_until_reingested_or_classified(
    db_session: Session,
) -> None:
    inst = _setup_instrument(db_session, symbol="M12LEG")
    inst_repo = PostgresInstrumentRepository(db_session)
    bar_repo = PostgresMarketBarRepository(db_session)
    ca_repo = PostgresCorporateActionRepository(db_session)
    run_repo = PostgresIngestionRunRepository(db_session)

    t0 = datetime(2022, 7, 26, 9, 15, tzinfo=UTC)
    t1 = datetime(2022, 7, 27, 9, 15, tzinfo=UTC)
    t2 = datetime(2022, 7, 28, 9, 15, tzinfo=UTC)  # 10:1 split date

    legacy_bars = [
        MarketBar(
            instrument_id=inst.instrument_id,
            timestamp=t0,
            open=Decimal("95"),
            high=Decimal("96"),
            low=Decimal("94"),
            close=Decimal("95"),
            volume=Decimal("10000"),
            price_basis=PriceBasis.UNKNOWN,
        ),
        MarketBar(
            instrument_id=inst.instrument_id,
            timestamp=t1,
            open=Decimal("95.94"),
            high=Decimal("96.50"),
            low=Decimal("95.00"),
            close=Decimal("95.94"),
            volume=Decimal("10000"),
            price_basis=PriceBasis.UNKNOWN,
        ),
        MarketBar(
            instrument_id=inst.instrument_id,
            timestamp=t2,
            open=Decimal("96.00"),
            high=Decimal("98.00"),
            low=Decimal("95.50"),
            close=Decimal("95.94"),
            volume=Decimal("10000"),
            price_basis=PriceBasis.UNKNOWN,
        ),
    ]
    bar_repo.upsert_bars(legacy_bars)

    split = CorporateAction(
        instrument_id=inst.instrument_id,
        action_type=CorporateActionType.SPLIT,
        execution_date=date(2022, 7, 28),
        value=Decimal("10"),
        price_basis=PriceBasis.UNKNOWN,
    )
    ca_repo.save(split)

    loaded_bars = bar_repo.get_bars(inst.instrument_id, t0, t2)
    assert [b.price_basis for b in loaded_bars] == [
        PriceBasis.UNKNOWN,
        PriceBasis.UNKNOWN,
        PriceBasis.UNKNOWN,
    ]

    engine = FeatureEngine(create_default_feature_registry())
    builder = DatasetBuilder(feature_engine=engine, corporate_action_repository=ca_repo)
    features = [FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d", {"window": 1})]
    target = TargetDefinition("forward_return", horizon_bars=1)

    with pytest.raises(ValueError, match="unknown"):
        AdjustedPriceService.adjust(loaded_bars, [split])
    with pytest.raises(ValueError, match="unknown"):
        builder.build_dataset(inst.instrument_id, loaded_bars, features, target)
    with pytest.raises(ValueError, match="unknown"):
        builder.build_inference_dataset(inst.instrument_id, loaded_bars, features)
    with pytest.raises(ValueError, match="unknown"):
        ForwardReturnCalculator().calculate(
            target, inst.instrument_id, loaded_bars, t1.date(), [split]
        )

    prov_service = PriceProvenanceService(
        instrument_repository=inst_repo,
        market_bar_repository=bar_repo,
        corporate_action_repository=ca_repo,
        ingestion_run_repository=run_repo,
    )
    summary_before = prov_service.get_bar_provenance_summary(inst.instrument_id)
    assert summary_before.unknown_count == 3
    assert summary_before.raw_count == 0
    assert summary_before.has_unknown is True

    # Resolution Option 1: Re-ingest bar t2 from verified Yahoo SPLIT_ADJUSTED source
    provider = MagicMock()
    provider.get_bars.return_value = [
        MarketBar(
            instrument_id=inst.instrument_id,
            timestamp=t2,
            open=Decimal("96.00"),
            high=Decimal("98.00"),
            low=Decimal("95.50"),
            close=Decimal("95.94"),
            volume=Decimal("10000"),
            price_basis=PriceBasis.SPLIT_ADJUSTED,
        )
    ]
    reingest_svc = PriceIngestionService(inst_repo, bar_repo, provider)
    reingest_res = reingest_svc.ingest_bars(inst.instrument_id, t2, t2, "1d")
    assert reingest_res.updated_count == 1

    # Resolution Option 2: Explicitly classify remaining verified UNKNOWN bars (t0, t1) as SPLIT_ADJUSTED
    cls_res = prov_service.classify_legacy_bars(
        inst.instrument_id,
        PriceBasis.SPLIT_ADJUSTED,
        verification_source="audit:yfinance_legacy_backfill",
        only_unknown=True,
    )
    assert cls_res.updated_count == 2  # t2 was already SPLIT_ADJUSTED so only t0 and t1 updated
    assert cls_res.remaining_unknown_count == 0

    resolved_bars = bar_repo.get_bars(inst.instrument_id, t0, t2)
    assert all(b.price_basis == PriceBasis.SPLIT_ADJUSTED for b in resolved_bars)

    # DatasetBuilder & ForwardReturnCalculator now work WITHOUT double-adjusting the 10:1 split!
    matrix = builder.build_dataset(inst.instrument_id, resolved_bars, features, target)
    assert len(matrix.rows) == 1
    assert matrix.rows[0].observation_date == t1.date()
    assert matrix.rows[0].target_value == Decimal("0")  # 95.94 -> 95.94, not 9.594 -> 95.94!

    latest_run = run_repo.get_latest_run("price_provenance_classification", inst.instrument_id)
    assert latest_run is not None
    assert latest_run.provider == "audit:yfinance_legacy_backfill"
    assert latest_run.updated_count == 2
