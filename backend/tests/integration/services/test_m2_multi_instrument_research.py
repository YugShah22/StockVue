"""PostgreSQL integration tests for M2 Multi-Instrument Research Engine."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from app.domain.entities.company import Company
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.exchange import Exchange
from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.instrument import Instrument
from app.domain.entities.market_bar import MarketBar
from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.enums.asset_type import AssetType
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.split_config import SplitConfig
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.domain.prediction.walk_forward_config import WalkForwardConfig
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
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.database.repositories.quarantined_corporate_action import (
    PostgresQuarantinedCorporateActionRepository,
)
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder
from app.services.prediction.dataset_splitter import DatasetSplitter
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter


def _create_equity(db_session: Session, symbol: str, isin: str) -> Instrument:
    comp_repo = PostgresCompanyRepository(db_session)
    exch_repo = PostgresExchangeRepository(db_session)
    inst_repo = PostgresInstrumentRepository(db_session)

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

    company = Company(
        company_id=uuid4(),
        name=f"{symbol} Ltd",
        legal_name=f"{symbol} Limited",
        country="India",
    )
    comp_repo.save(company)

    instrument = Instrument(
        instrument_id=uuid4(),
        company_id=company.company_id,
        isin=ISIN(isin),
        symbol=Symbol(symbol),
        asset_type=AssetType.EQUITY,
        exchange_code=exchange.code,
        status=InstrumentStatus.ACTIVE,
    )
    inst_repo.save(instrument)
    return instrument


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def test_postgres_multi_instrument_nifty50_pit_research_pipeline(db_session: Session) -> None:
    """End-to-end PostgreSQL PIT multi-instrument panel build, corporate actions, bitemporal cutoff, and purged splits."""
    inst_a = _create_equity(db_session, "M2STOCKA", "INE200000001")
    inst_b = _create_equity(db_session, "M2STOCKB", "INE200000002")
    inst_c = _create_equity(db_session, "M2STOCKC", "INE200000003")  # never in NIFTY_50

    bar_repo = PostgresMarketBarRepository(db_session)
    ca_repo = PostgresCorporateActionRepository(db_session)
    q_repo = PostgresQuarantinedCorporateActionRepository(db_session)
    idx_repo = PostgresIndexConstituentRepository(db_session)

    days = _trading_days(date(2025, 1, 1), 130)
    rotation_date = days[60]
    t0 = datetime(2025, 1, 1, 9, 0, tzinfo=UTC)
    t_correction = datetime(2025, 7, 1, 9, 0, tzinfo=UTC)

    # Bitemporal historical NIFTY_50 membership in PostgreSQL
    prior_a = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_a.instrument_id,
        effective_from=days[0],
        effective_to=rotation_date,
        source="NSE Archive",
        recorded_at=t0,
    )
    idx_repo.add(prior_a)
    idx_repo.add(
        IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=inst_b.instrument_id,
            effective_from=rotation_date,
            effective_to=None,
            source="NSE Archive",
            recorded_at=t0,
        )
    )
    # Later correction extends A until days[65] (visible only at knowledge_cutoff >= t_correction)
    corrected_a = IndexConstituent(
        index_code=IndexCode.NIFTY_50,
        instrument_id=inst_a.instrument_id,
        effective_from=days[0],
        effective_to=days[65],
        source="NSE Correction",
        recorded_at=t_correction,
    )
    idx_repo.supersede_and_add(prior_a.constituent_id, corrected_a, t_correction)

    # Persist RAW bars with 2:1 split on inst_b at days[70] and unknown bar on non-member inst_c
    bars_to_save: list[MarketBar] = []
    for i, d in enumerate(days):
        ts = datetime(d.year, d.month, d.day, 15, 30, tzinfo=UTC)
        px_a = Decimal("100") + Decimal(i)
        bars_to_save.append(
            MarketBar(
                instrument_id=inst_a.instrument_id,
                timestamp=ts,
                open=px_a,
                high=px_a + Decimal("1"),
                low=px_a - Decimal("1"),
                close=px_a,
                volume=Decimal("1000"),
                price_basis=PriceBasis.RAW,
            )
        )
        px_b = (
            Decimal("200") + Decimal(i) if i < 70 else (Decimal("200") + Decimal(i)) / Decimal("2")
        )
        bars_to_save.append(
            MarketBar(
                instrument_id=inst_b.instrument_id,
                timestamp=ts,
                open=px_b,
                high=px_b + Decimal("1"),
                low=px_b - Decimal("1"),
                close=px_b,
                volume=Decimal("2000" if i < 70 else "4000"),
                price_basis=PriceBasis.RAW,
            )
        )
        bars_to_save.append(
            MarketBar(
                instrument_id=inst_c.instrument_id,
                timestamp=ts,
                open=Decimal("50"),
                high=Decimal("51"),
                low=Decimal("49"),
                close=Decimal("50"),
                volume=Decimal("500"),
                price_basis=PriceBasis.UNKNOWN,  # Non-member C should be ignored by NIFTY_50 universe
            )
        )
    bar_repo.upsert_bars(bars_to_save)

    ca_repo.save(
        CorporateAction(
            instrument_id=inst_b.instrument_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=days[70],
            value=Decimal("2"),
            description="2:1 Split",
            price_basis=PriceBasis.RAW,
        )
    )
    q_repo.save(
        QuarantinedCorporateAction(
            instrument_id=inst_a.instrument_id,
            raw_action_type="rights",
            execution_date=days[35],
            reason="Rights issue quarantined",
        )
    )

    builder = DatasetBuilder(
        feature_engine=FeatureEngine(create_cross_sectional_feature_registry()),
        corporate_action_repository=ca_repo,
        quarantined_action_repository=q_repo,
        index_constituent_repository=idx_repo,
        market_bar_repository=bar_repo,
    )
    features = [
        FeatureDefinition(
            name="return",
            category=FeatureCategory.TECHNICAL,
            description="1-day return",
            parameters={"window": 1},
        ),
        FeatureDefinition(
            name="price_to_sma",
            category=FeatureCategory.TECHNICAL,
            description="Price to 5-day SMA ratio",
            parameters={"window": 5},
        ),
    ]
    target = TargetDefinition(name="forward_return", horizon_bars=20)

    # 1. Knowledge cutoff t0: A stops before days[60], B starts at days[60], C excluded
    panel_t0 = builder.build_panel_dataset(
        features=features,
        target=target,
        universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t0),
        start_date=days[0],
        end_date=days[109],
    )
    expected_sorted_ab = tuple(sorted((inst_a.instrument_id, inst_b.instrument_id)))
    assert panel_t0.active_instrument_ids == expected_sorted_ab
    assert inst_c.instrument_id not in panel_t0.instrument_ids

    a_dates_t0 = {r.observation_date for r in panel_t0.rows_for_instrument(inst_a.instrument_id)}
    b_dates_t0 = {r.observation_date for r in panel_t0.rows_for_instrument(inst_b.instrument_id)}
    assert max(a_dates_t0) < rotation_date
    assert min(b_dates_t0) == rotation_date
    # Quarantined rights event on days[35] excluded crossing windows on A
    for r in panel_t0.rows_for_instrument(inst_a.instrument_id):
        assert not (r.observation_date < days[35] <= r.realization_date)

    # 2. Knowledge cutoff t_correction reveals A's extended dates [60..64] without breaking prior rows
    panel_corr = builder.build_panel_dataset(
        features=features,
        target=target,
        universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t_correction),
        start_date=days[0],
        end_date=days[109],
    )
    a_dates_corr = {
        r.observation_date for r in panel_corr.rows_for_instrument(inst_a.instrument_id)
    }
    assert days[60] in a_dates_corr and days[64] in a_dates_corr
    assert days[65] not in a_dates_corr

    # 3. Panel Split and Walk-Forward Split against real DB-backed PanelFeatureMatrix
    split_res = DatasetSplitter().split_panel(
        panel_corr,
        SplitConfig(0.40, 0.30, 0.30, purge_overlap=True, embargo_bars=2),
    )
    assert max(r.realization_date for r in split_res.train_rows) <= min(
        r.observation_date for r in split_res.val_rows
    )
    assert max(r.realization_date for r in split_res.val_rows) <= min(
        r.observation_date for r in split_res.test_rows
    )

    wf_res = WalkForwardSplitter().split_panel(
        panel_corr,
        WalkForwardConfig(
            window_mode="expanding",
            train_window_size=25,
            val_window_size=25,
            test_window_size=25,
            step_size=10,
            purge_overlap=True,
            embargo_bars=1,
            min_train_samples=10,
        ),
    )
    assert wf_res.folds_generated >= 1
    for fold in wf_res.folds:
        assert max(r.realization_date for r in fold.train_rows) <= min(
            r.observation_date for r in fold.val_rows
        )
        assert max(r.realization_date for r in fold.val_rows) <= min(
            r.observation_date for r in fold.test_rows
        )
