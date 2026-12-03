"""PostgreSQL integration tests for M1.3 Historical Nifty 50 Constituent Universe."""

from __future__ import annotations

import importlib.util
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import DataQualityError
from app.domain.entities.company import Company
from app.domain.entities.exchange import Exchange
from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.instrument import Instrument
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.asset_type import AssetType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.domain.providers.index_constituents import IndexMembershipEvent
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.repositories.company import PostgresCompanyRepository
from app.infrastructure.database.repositories.exchange import PostgresExchangeRepository
from app.infrastructure.database.repositories.index_constituent import (
    PostgresIndexConstituentRepository,
)
from app.infrastructure.database.repositories.ingestion_run import (
    PostgresIngestionRunRepository,
)
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.providers.index_constituents_csv import CsvIndexConstituentsProvider
from app.services.features.feature_calculator_registry import create_default_feature_registry
from app.services.features.feature_engine import FeatureEngine
from app.services.index_constituent_ingestion import IndexConstituentIngestionService
from app.services.prediction.dataset_builder import DatasetBuilder


def _create_nse_instrument(db_session: Session, symbol: str, isin: str) -> Instrument:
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
    spec = importlib.util.spec_from_file_location(f"m13_mig_{mig_path.stem}", mig_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_postgres_index_constituents_as_of_cutoff_and_overlap_constraint(
    db_session: Session,
) -> None:
    inst_a = _create_nse_instrument(db_session, "M13A", "INE100000001")
    inst_b = _create_nse_instrument(db_session, "M13B", "INE100000002")
    repo = PostgresIndexConstituentRepository(db_session)

    t1 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 3, 1, 0, 0, tzinfo=UTC)

    # Inst A: period 1 [2015-01-01, 2020-03-20), re-entry [2023-09-29, None)
    p1 = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_a.instrument_id,
        effective_from=date(2015, 1, 1),
        effective_to=date(2020, 3, 20),
        source="NSE Archive",
        recorded_at=t1,
    )
    p2 = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_a.instrument_id,
        effective_from=date(2023, 9, 29),
        effective_to=None,
        source="NSE Circular",
        recorded_at=t2,
    )
    pb = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_b.instrument_id,
        effective_from=date(2020, 3, 20),
        effective_to=None,
        source="NSE Circular",
        recorded_at=t1,
    )
    repo.add(p1)
    repo.add(p2)
    repo.add(pb)

    # Half-open as-of semantics: 2020-03-20 sees inst_b ONLY, not inst_a
    active_on_swap = repo.get_constituents_as_of(IndexCode.NIFTY_50, date(2020, 3, 20))
    assert [c.instrument_id for c in active_on_swap] == [inst_b.instrument_id]

    active_day_before = repo.get_constituents_as_of(IndexCode.NIFTY_50, date(2020, 3, 19))
    assert [c.instrument_id for c in active_day_before] == [inst_a.instrument_id]

    active_2024 = repo.get_constituents_as_of(IndexCode.NIFTY_50, date(2024, 6, 1))
    assert {c.instrument_id for c in active_2024} == {inst_a.instrument_id, inst_b.instrument_id}

    # Knowledge cutoff t1 hides p2 (recorded at t2)
    active_2024_at_t1 = repo.get_constituents_as_of(
        IndexCode.NIFTY_50, date(2024, 6, 1), knowledge_cutoff=t1
    )
    assert [c.instrument_id for c in active_2024_at_t1] == [inst_b.instrument_id]

    # Supersession at t3 preserves pre-correction knowledge at t2
    corrected_pb = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_b.instrument_id,
        effective_from=date(2020, 3, 20),
        effective_to=date(2024, 1, 1),
        source="NSE Errata",
        recorded_at=t3,
    )
    repo.supersede_and_add(pb.constituent_id, corrected_pb, t3)
    assert (
        len(repo.get_constituents_as_of(IndexCode.NIFTY_50, date(2024, 6, 1), knowledge_cutoff=t2))
        == 2
    )
    assert (
        len(repo.get_constituents_as_of(IndexCode.NIFTY_50, date(2024, 6, 1), knowledge_cutoff=t3))
        == 1
    )
    inst_b_history = repo.get_for_instrument(
        IndexCode.NIFTY_50, inst_b.instrument_id, include_superseded=True
    )
    assert len(inst_b_history) == 2
    assert inst_b_history[0].constituent_id == pb.constituent_id
    assert inst_b_history[0].superseded_at == t3
    assert inst_b_history[0].superseded_by_id == corrected_pb.constituent_id
    assert inst_b_history[1].constituent_id == corrected_pb.constituent_id
    assert inst_b_history[1].superseded_at is None
    assert inst_b_history[1].superseded_by_id is None

    # If replacement violates GIST overlap against another active row (e.g. inst_a p2 [2023-09-29, None)),
    # savepoint inside supersede_and_add must leave prior row p1 unsuperseded and untouched!
    t4 = datetime(2026, 4, 1, 0, 0, tzinfo=UTC)
    conflicting_replacement = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_a.instrument_id,
        effective_from=date(2015, 1, 1),
        effective_to=date(2023, 10, 1),  # Overlaps p2!
        source="Conflicting Correction",
        recorded_at=t4,
    )
    with pytest.raises(IntegrityError):
        repo.supersede_and_add(p1.constituent_id, conflicting_replacement, t4)
    p1_after_failed_supersede = repo.get_by_id(p1.constituent_id)
    assert p1_after_failed_supersede is not None
    assert p1_after_failed_supersede.superseded_at is None
    assert p1_after_failed_supersede.superseded_by_id is None

    # Database GIST exclusion constraint must reject overlapping active periods!
    overlapping = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_a.instrument_id,
        effective_from=date(2020, 3, 19),  # Overlaps p1 [2015-01-01, 2020-03-20)
        effective_to=date(2020, 4, 1),
        source="Conflicting Source",
        recorded_at=t3,
    )
    sp = db_session.begin_nested()
    with pytest.raises(IntegrityError):
        repo.add(overlapping)
    sp.rollback()

    # Exact range query
    changes = repo.get_membership_changes(IndexCode.NIFTY_50, date(2023, 1, 1), date(2024, 1, 1))
    assert len(changes) == 2


def test_alembic_m13_migration_upgrade_downgrade_and_overlap_constraint(
    db_engine: Engine,
) -> None:
    """Execute pre-M1.3 revisions + M1.3 upgrade/downgrade in an isolated PostgreSQL schema."""
    tmp_schema = f"m13_mig_{uuid4().hex[:8]}"
    revisions_pre_m13 = [
        "a4a086de3451_initial_database_schema.py",
        "8df8fbb0ba67_add_market_bars.py",
        "9d0727a166ef_use_numeric_precision_for_market_bars.py",
        "18687e148f76_add_corporate_actions.py",
        "c5b169a9b0c2_add_ingestion_runs.py",
        "d4f8b2a19c30_m12_price_basis_and_corporate_action_hardening.py",
    ]
    m13_mig = _load_migration_module("e7c19f3a8b21_m13_historical_index_constituents.py")

    comp_id = uuid4()
    exch_id = uuid4()
    inst_id = uuid4()

    with db_engine.connect() as conn:
        try:
            conn.execute(text(f"CREATE SCHEMA {tmp_schema}"))
            conn.execute(text(f"SET search_path TO {tmp_schema}, public"))

            mig_ctx = MigrationContext.configure(conn)
            with Operations.context(mig_ctx):
                for rev_file in revisions_pre_m13:
                    _load_migration_module(rev_file).upgrade()
                m13_mig.upgrade()

            conn.execute(
                text(
                    "INSERT INTO companies (company_id, name, legal_name, country) "
                    "VALUES (:cid, 'Mig Co', 'Mig Company Ltd', 'India')"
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
                    "VALUES (:iid, :cid, 'INE222222222', 'MIGTST', 'equity', :eid, 'active', TRUE)"
                ),
                {"iid": inst_id, "cid": comp_id, "eid": exch_id},
            )

            # Insert valid period
            conn.execute(
                text(
                    "INSERT INTO index_constituents "
                    "(constituent_id, index_code, instrument_id, effective_from, effective_to, source, recorded_at) "
                    "VALUES (:id1, 'NIFTY_50', :iid, '2018-01-01', '2020-01-01', 'NSE', '2026-01-01T00:00:00+00')"
                ),
                {"id1": uuid4(), "iid": inst_id},
            )
            conn.commit()

            # Overlapping insert must fail at PostgreSQL constraint level
            with pytest.raises(IntegrityError):
                conn.execute(
                    text(
                        "INSERT INTO index_constituents "
                        "(constituent_id, index_code, instrument_id, effective_from, effective_to, source, recorded_at) "
                        "VALUES (:id2, 'NIFTY_50', :iid, '2019-12-31', '2021-01-01', 'NSE', '2026-01-01T00:00:00+00')"
                    ),
                    {"id2": uuid4(), "iid": inst_id},
                )
            conn.rollback()

            # Re-verify downgrade removes index_constituents cleanly
            with Operations.context(mig_ctx):
                m13_mig.downgrade()
            raw_tables: list[Any] = list(
                conn.execute(
                    text(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = :sch AND table_name = 'index_constituents'"
                    ),
                    {"sch": tmp_schema},
                )
                .scalars()
                .all()
            )
            assert raw_tables == []
            conn.commit()
        finally:
            conn.rollback()
            conn.execute(text("SET search_path TO public"))
            conn.execute(text(f"DROP SCHEMA IF EXISTS {tmp_schema} CASCADE"))
            conn.commit()


def test_end_to_end_csv_ingestion_to_postgres_and_dataset_builder(
    db_session: Session,
) -> None:
    inst_a = _create_nse_instrument(db_session, "TESTA", "INE000000001")
    inst_b = _create_nse_instrument(db_session, "TESTB", "INE000000002")

    inst_repo = PostgresInstrumentRepository(db_session)
    constituent_repo = PostgresIndexConstituentRepository(db_session)
    run_repo = PostgresIngestionRunRepository(db_session)

    fixture = (
        Path(__file__).resolve().parents[2] / "fixtures" / "nifty50_sample_constituent_events.csv"
    )
    provider = CsvIndexConstituentsProvider(fixture)
    svc = IndexConstituentIngestionService(
        instrument_repository=inst_repo,
        index_constituent_repository=constituent_repo,
        constituents_provider=provider,
        ingestion_run_repository=run_repo,
    )

    res1 = svc.ingest(IndexCode.NIFTY_50)
    assert res1.inserted_count == 3
    assert res1.quarantined_count == 0

    # Idempotent repeat run
    res2 = svc.ingest(IndexCode.NIFTY_50)
    assert res2.inserted_count == 0
    assert res2.skipped_count == 4

    # DatasetBuilder backed by PostgreSQL repository filters TESTA on 2020-03-17..2020-03-21:
    # TESTA left NIFTY_50 on 2020-03-19 -> only 2020-03-17 and 2020-03-18 remain eligible!
    bars_a = [
        MarketBar(
            instrument_id=inst_a.instrument_id,
            timestamp=datetime(2020, 3, d, 10, tzinfo=UTC),
            open=Decimal("100") + Decimal(d),
            high=Decimal("102") + Decimal(d),
            low=Decimal("99") + Decimal(d),
            close=Decimal("100") + Decimal(d),
            volume=Decimal("1000"),
        )
        for d in range(16, 23)
    ]
    # Also ensure inst_b symbol isn't unused
    assert str(inst_b.symbol) == "TESTB"

    engine = FeatureEngine(create_default_feature_registry())
    builder = DatasetBuilder(feature_engine=engine, index_constituent_repository=constituent_repo)
    features = [FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d", {"window": 1})]
    target = TargetDefinition("forward_return", horizon_bars=1)

    matrix = builder.build_dataset(
        inst_a.instrument_id,
        bars_a,
        features,
        target,
        universe=UniverseFilter(IndexCode.NIFTY_50),
    )
    assert matrix.observation_dates == (date(2020, 3, 17), date(2020, 3, 18))

    inf_matrix = builder.build_inference_dataset(
        inst_a.instrument_id,
        bars_a,
        features,
        universe=IndexCode.NIFTY_50,
    )
    assert inf_matrix.observation_dates == (date(2020, 3, 17), date(2020, 3, 18))

    # Partial failure atomic guard in PostgreSQL:
    # A batch containing valid TESTC + same-day conflicting TESTB must fail explicitly with ZERO writes for TESTC!
    inst_c = _create_nse_instrument(db_session, "TESTC", "INE000000003")
    t_conflict = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
    mixed_bad_events = [
        IndexMembershipEvent("NIFTY_50", "TESTC", "add", date(2024, 1, 1), "NSE Archive"),
        IndexMembershipEvent("NIFTY_50", "TESTB", "add", date(2024, 2, 1), "NSE Archive"),
        IndexMembershipEvent("NIFTY_50", "TESTB", "remove", date(2024, 2, 1), "NSE Archive"),
    ]
    with pytest.raises(DataQualityError, match="Same-day conflicting ADD and REMOVE"):
        svc.ingest(IndexCode.NIFTY_50, events=mixed_bad_events, recorded_at=t_conflict)
    assert constituent_repo.get_for_instrument(IndexCode.NIFTY_50, inst_c.instrument_id) == []

    # Retrying TESTC cleanly after removing bad event persists once without duplicates
    retry_res = svc.ingest(
        IndexCode.NIFTY_50,
        events=[IndexMembershipEvent("NIFTY_50", "TESTC", "add", date(2024, 1, 1), "NSE Archive")],
        recorded_at=t_conflict,
    )
    assert retry_res.inserted_count == 1
    assert len(constituent_repo.get_for_instrument(IndexCode.NIFTY_50, inst_c.instrument_id)) == 1
