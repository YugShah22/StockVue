"""PostgreSQL integration test for M3 Predictive Validation pipeline over M2 Nifty 50 panel."""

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
from app.domain.enums.asset_type import AssetType
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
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
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder
from app.services.prediction.models import (
    LinearRegressionBaselineModel,
    RidgeRegressionBaselineModel,
    TrainingMeanBaselineModel,
    ZeroReturnBaselineModel,
)
from app.services.prediction.predictive_validator import (
    PredictiveValidationService,
    TrailingReturnRegimeClassifier,
)
from app.services.prediction.research import PredictionResearchService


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


def test_postgres_m3_walk_forward_predictive_validation_pipeline(db_session: Session) -> None:
    """Build DB-backed M2 NIFTY_50 panel (horizon=20) and run full M3 baseline suite with regimes."""
    stocks = [_create_equity(db_session, f"M3VAL{idx}", f"INE30000000{idx}") for idx in range(1, 5)]
    bar_repo = PostgresMarketBarRepository(db_session)
    ca_repo = PostgresCorporateActionRepository(db_session)
    idx_repo = PostgresIndexConstituentRepository(db_session)

    days = _trading_days(date(2025, 1, 1), 150)
    t0 = datetime(2025, 1, 1, 9, 0, tzinfo=UTC)

    # All 4 stocks in NIFTY_50 (stock 4 rotates out near the end to keep PIT universe realistic)
    for idx, inst in enumerate(stocks):
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst.instrument_id,
                effective_from=days[0],
                effective_to=days[120] if idx == 3 else None,
                source="NSE Archive",
                recorded_at=t0,
            )
        )

    # Distinct price trajectories + 2:1 split on stock 0 at days[65]
    bars: list[MarketBar] = []
    for i, d in enumerate(days):
        ts = datetime(d.year, d.month, d.day, 15, 30, tzinfo=UTC)
        for s_idx, inst in enumerate(stocks):
            drift = Decimal("1.2") + Decimal("0.3") * Decimal(s_idx)
            # Mild alternating trend/pullback cycles so both trailing regimes appear naturally
            cyc = Decimal("8") if (i // 25) % 2 == 0 else Decimal("-3")
            unsplit = Decimal("120") + drift * Decimal(i) + cyc
            px = unsplit / Decimal("2") if (s_idx == 0 and i >= 65) else unsplit
            px = max(px, Decimal("20"))
            bars.append(
                MarketBar(
                    instrument_id=inst.instrument_id,
                    timestamp=ts,
                    open=px - Decimal("0.5"),
                    high=px + Decimal("1.5"),
                    low=px - Decimal("1.5"),
                    close=px,
                    volume=Decimal("5000" if not (s_idx == 0 and i >= 65) else "10000"),
                    price_basis=PriceBasis.RAW,
                )
            )
    bar_repo.upsert_bars(bars)
    ca_repo.save(
        CorporateAction(
            instrument_id=stocks[0].instrument_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=days[65],
            value=Decimal("2"),
            description="2:1 Split",
            price_basis=PriceBasis.RAW,
        )
    )

    builder = DatasetBuilder(
        feature_engine=FeatureEngine(create_cross_sectional_feature_registry()),
        corporate_action_repository=ca_repo,
        index_constituent_repository=idx_repo,
        market_bar_repository=bar_repo,
    )
    features = [
        FeatureDefinition(
            name="return",
            category=FeatureCategory.TECHNICAL,
            description="20-day return",
            parameters={"window": 20},
        ),
        FeatureDefinition(
            name="price_to_sma",
            category=FeatureCategory.TECHNICAL,
            description="Price to 10-day SMA ratio",
            parameters={"window": 10},
        ),
        FeatureDefinition(
            name="volatility",
            category=FeatureCategory.TECHNICAL,
            description="10-day volatility",
            parameters={"window": 10},
        ),
    ]
    target = TargetDefinition(name="forward_return", horizon_bars=20)

    panel = builder.build_panel_dataset(
        features=features,
        target=target,
        universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t0),
        start_date=days[0],
        end_date=days[129],
    )
    assert len(panel) > 0

    wf_cfg = WalkForwardConfig(
        window_mode="expanding",
        train_window_size=35,
        val_window_size=30,
        test_window_size=25,
        step_size=15,
        purge_overlap=True,
        embargo_bars=2,
        min_train_samples=35,
    )
    validator = PredictiveValidationService()
    reports = validator.evaluate_suite(
        panel=panel,
        walk_forward_config=wf_cfg,
        models=[
            ZeroReturnBaselineModel(),
            TrainingMeanBaselineModel(),
            LinearRegressionBaselineModel(),
            RidgeRegressionBaselineModel(alpha=1.0),
        ],
        overlap_policy="earliest_fold",
        min_cross_section_size=3,
        regime_classifier=TrailingReturnRegimeClassifier("return_window_20", threshold=0.0),
    )

    assert len(reports) == 4
    for name, report in reports.items():
        assert report.target_definition.horizon_bars == 20
        assert len(report.fold_results) >= 1
        assert report.aggregate_regression_metrics.evaluated_count == len(
            report.out_of_sample_predictions
        )
        assert report.aggregate_regression_metrics.mae is not None
        assert report.aggregate_regression_metrics.rmse is not None
        assert report.aggregate_cross_sectional_metrics.total_observation_dates > 0
        if name in ("zero_return", "train_mean"):
            # Constant predictions per cross-section have undefined Spearman Rank IC (None, never 0.0)
            assert report.aggregate_cross_sectional_metrics.mean_rank_ic is None
        else:
            assert report.aggregate_cross_sectional_metrics.eligible_date_count >= 1
        assert report.regime_definition is not None
        assert len(report.regime_evaluations) >= 1
        assert dict(report.software_versions)["numpy"]

    research = PredictionResearchService()
    classifier = TrailingReturnRegimeClassifier("return_window_20")
    comparison_report = research.run(panel, wf_cfg, regime_classifier=classifier)
    ols = next(
        item
        for item in comparison_report.experiments
        if item.model_config.model_type == "linear_regression"
    )
    assert (
        ols.out_of_sample_predictions
        == reports[ols.model_config.model_name].out_of_sample_predictions
    )
    for comparison in comparison_report.comparisons:
        assert comparison.aggregate.coverage.common_predictions == len(
            ols.out_of_sample_predictions
        )
        assert sum(regime.performance.paired_dates for regime in comparison.regimes) == (
            comparison.aggregate.paired_dates
        )
        assert comparison.aggregate.reference_rank_ic is None
    ablation = research.ablate(
        panel,
        wf_cfg,
        LinearRegressionBaselineModel(),
        exclude_groups={"trailing": ("return_window_20",)},
        regime_classifier=classifier,
    )
    assert ablation.variants[0].versus_full.aggregate.coverage.common_predictions == len(
        ols.out_of_sample_predictions
    )
