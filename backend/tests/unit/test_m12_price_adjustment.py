"""M1.2 Price Adjustment Correctness & Normalized Features Regression Tests."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pandas as pd
import pytest

from app.core.exceptions import DataProviderError, InstrumentNotFoundError
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.entities.market_bar import MarketBar
from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.calculators.forward_return_calculator import (
    ForwardReturnCalculator,
)
from app.domain.prediction.calculators.total_return_calculator import (
    TotalReturnCalculator,
)
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.providers.corporate_actions import (
    RawCorporateActionEvent,
    normalize_bonus_to_split_ratio,
)
from app.domain.repositories.corporate_action_repository import CorporateActionRepository
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository
from app.domain.repositories.quarantined_corporate_action_repository import (
    QuarantinedCorporateActionRepository,
)
from app.domain.services.adjusted_price_service import AdjustedPriceService
from app.infrastructure.database.models.corporate_action import CorporateActionModel
from app.infrastructure.database.models.market_bar import MarketBarModel
from app.infrastructure.providers.development.yfinance_corporate_actions import (
    YFinanceCorporateActionsProvider,
)
from app.infrastructure.providers.development.yfinance_market_data import (
    YFinanceMarketDataProvider,
)
from app.services.corporate_action_ingestion import CorporateActionIngestionService
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
    create_default_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder
from app.services.price_ingestion import PriceIngestionService
from app.services.price_provenance import PriceProvenanceService


def _make_bar(
    ts: datetime,
    close: Decimal,
    inst_id: UUID,
    *,
    open_: Decimal | None = None,
    high: Decimal | None = None,
    low: Decimal | None = None,
    volume: Decimal = Decimal("1000"),
    price_basis: PriceBasis = PriceBasis.RAW,
) -> MarketBar:
    o = open_ if open_ is not None else close
    hi = high if high is not None else max(o, close)
    lo = low if low is not None else min(o, close)
    return MarketBar(
        instrument_id=inst_id,
        timestamp=ts,
        open=o,
        high=hi,
        low=lo,
        close=close,
        volume=volume,
        price_basis=price_basis,
    )


class _InMemoryCorporateActionRepo(CorporateActionRepository):
    def __init__(self, initial: Sequence[CorporateAction] = ()) -> None:
        self.items: list[CorporateAction] = list(initial)

    def get_by_id(self, corporate_action_id: UUID) -> CorporateAction | None:
        return next((a for a in self.items if a.corporate_action_id == corporate_action_id), None)

    def get_by_instrument(
        self,
        instrument_id: UUID,
        start_date: date | None = None,
        end_date: date | None = None,
        action_type: CorporateActionType | None = None,
    ) -> list[CorporateAction]:
        res = [a for a in self.items if a.instrument_id == instrument_id]
        if start_date is not None:
            res = [a for a in res if a.execution_date >= start_date]
        if end_date is not None:
            res = [a for a in res if a.execution_date <= end_date]
        if action_type is not None:
            res = [a for a in res if a.action_type == action_type]
        return sorted(res, key=lambda a: (a.execution_date, a.action_type.value))

    def get_by_instrument_and_date(
        self,
        instrument_id: UUID,
        execution_date: date,
        action_type: CorporateActionType | None = None,
    ) -> list[CorporateAction]:
        return self.get_by_instrument(
            instrument_id,
            start_date=execution_date,
            end_date=execution_date,
            action_type=action_type,
        )

    def save(self, action: CorporateAction) -> None:
        idx = next(
            (
                i
                for i, a in enumerate(self.items)
                if a.corporate_action_id == action.corporate_action_id
            ),
            None,
        )
        if idx is None:
            self.items.append(action)
        else:
            self.items[idx] = action


class _InMemoryQuarantineRepo(QuarantinedCorporateActionRepository):
    def __init__(self, initial: Sequence[QuarantinedCorporateAction] = ()) -> None:
        self.items: list[QuarantinedCorporateAction] = list(initial)

    def get_by_id(self, quarantine_id: UUID) -> QuarantinedCorporateAction | None:
        return next((q for q in self.items if q.quarantine_id == quarantine_id), None)

    def get_by_instrument(
        self,
        instrument_id: UUID,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[QuarantinedCorporateAction]:
        res = [q for q in self.items if q.instrument_id == instrument_id]
        if start_date is not None:
            res = [q for q in res if q.execution_date >= start_date]
        if end_date is not None:
            res = [q for q in res if q.execution_date <= end_date]
        return sorted(res, key=lambda q: q.execution_date)

    def save(self, action: QuarantinedCorporateAction) -> None:
        idx = next(
            (i for i, q in enumerate(self.items) if q.quarantine_id == action.quarantine_id),
            None,
        )
        if idx is None:
            self.items.append(action)
        else:
            self.items[idx] = action


class _InMemoryIngestionRunRepo(IngestionRunRepository):
    def __init__(self) -> None:
        self.runs: list[IngestionRun] = []

    def get_by_id(self, run_id: UUID) -> IngestionRun | None:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def get_by_instrument(
        self,
        instrument_id: UUID,
        limit: int = 50,
    ) -> list[IngestionRun]:
        matched = [r for r in self.runs if r.instrument_id == instrument_id]
        return matched[:limit]

    def get_latest_run(
        self,
        ingestion_type: str,
        instrument_id: UUID | None = None,
    ) -> IngestionRun | None:
        matched = [
            r
            for r in self.runs
            if r.ingestion_type == ingestion_type
            and (instrument_id is None or r.instrument_id == instrument_id)
        ]
        return matched[-1] if matched else None

    def get_latest_by_type(self, ingestion_type: str) -> IngestionRun | None:
        matched = [r for r in self.runs if r.ingestion_type == ingestion_type]
        return matched[-1] if matched else None

    def save(self, run: IngestionRun) -> None:
        idx = next((i for i, r in enumerate(self.runs) if r.run_id == run.run_id), None)
        if idx is None:
            self.runs.append(run)
        else:
            self.runs[idx] = run


# ---------------------------------------------------------------------------
# 1. Yahoo Provenance & Double-Adjustment Protection
# ---------------------------------------------------------------------------


class TestYahooProvenanceAndDoubleAdjustmentProtection:
    @patch("app.infrastructure.providers.development.yfinance_market_data.yf.Ticker")
    def test_yfinance_bars_tagged_as_split_adjusted(self, mock_ticker: MagicMock) -> None:
        inst_repo = MagicMock()
        inst_id = uuid4()
        inst_repo.get_by_id.return_value = MagicMock(symbol="TATASTEEL", exchange_code="NSE")

        idx = pd.DatetimeIndex([datetime(2022, 7, 27, tzinfo=UTC)])
        df = pd.DataFrame(
            {
                "Open": [95.0],
                "High": [97.0],
                "Low": [94.0],
                "Close": [95.94],
                "Volume": [52_559_020.0],
            },
            index=idx,
        )
        mock_ticker.return_value.history.return_value = df

        provider = YFinanceMarketDataProvider(inst_repo)
        bars = provider.get_bars(
            inst_id,
            datetime(2022, 7, 26, tzinfo=UTC),
            datetime(2022, 7, 28, tzinfo=UTC),
            "1d",
        )
        latest = provider.get_latest_bar(inst_id, "1d")

        assert len(bars) == 1
        assert bars[0].price_basis == PriceBasis.SPLIT_ADJUSTED
        assert bars[0].close == Decimal("95.94")
        assert latest.price_basis == PriceBasis.SPLIT_ADJUSTED

    def test_adjusted_price_service_prevents_double_adjustment(self) -> None:
        inst_id = uuid4()
        split = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=date(2022, 7, 28),
            value=Decimal("10"),
        )
        # Yahoo already split-adjusted close on July 27 is 95.94 (not 959.40)
        yf_bar_pre = _make_bar(
            datetime(2022, 7, 27, 10, tzinfo=UTC),
            Decimal("95.94"),
            inst_id,
            volume=Decimal("52559020"),
            price_basis=PriceBasis.SPLIT_ADJUSTED,
        )
        yf_bar_post = _make_bar(
            datetime(2022, 7, 28, 10, tzinfo=UTC),
            Decimal("100.35"),
            inst_id,
            volume=Decimal("137156107"),
            price_basis=PriceBasis.SPLIT_ADJUSTED,
        )

        # Must NOT divide 95.94 by 10 again!
        adjusted = AdjustedPriceService.adjust([yf_bar_pre, yf_bar_post], [split])
        assert adjusted[0].close == Decimal("95.94")
        assert adjusted[0].volume == Decimal("52559020")
        assert adjusted[1].close == Decimal("100.35")

        # Also: calling AdjustedPriceService twice on originally RAW bars must NOT double-adjust!
        raw_pre = _make_bar(datetime(2022, 7, 27, 10, tzinfo=UTC), Decimal("959.40"), inst_id)
        raw_post = _make_bar(datetime(2022, 7, 28, 10, tzinfo=UTC), Decimal("100.35"), inst_id)
        once = AdjustedPriceService.adjust([raw_pre, raw_post], [split])
        twice = AdjustedPriceService.adjust(once, [split])
        assert once[0].close == Decimal("95.94")
        assert twice[0].close == Decimal("95.94")

    def test_adjusted_price_service_rejects_mixed_price_bases(self) -> None:
        inst_id = uuid4()
        raw_bar = _make_bar(
            datetime(2026, 1, 5, 10, tzinfo=UTC),
            Decimal("200"),
            inst_id,
            price_basis=PriceBasis.RAW,
        )
        split_adj_bar = _make_bar(
            datetime(2026, 1, 6, 10, tzinfo=UTC),
            Decimal("100"),
            inst_id,
            price_basis=PriceBasis.SPLIT_ADJUSTED,
        )
        with pytest.raises(ValueError, match="mixes incompatible MarketBar price bases"):
            AdjustedPriceService.adjust([raw_bar, split_adj_bar], [])

    def test_total_return_calculator_rejects_mismatched_dividend_and_bar_basis(self) -> None:
        inst_id = uuid4()
        yf_bars = [
            _make_bar(
                datetime(2022, 6, 14, 10, tzinfo=UTC),
                Decimal("95"),
                inst_id,
                price_basis=PriceBasis.SPLIT_ADJUSTED,
            ),
            _make_bar(
                datetime(2022, 6, 15, 10, tzinfo=UTC),
                Decimal("90"),
                inst_id,
                price_basis=PriceBasis.SPLIT_ADJUSTED,
            ),
        ]
        # Raw unsplit Rs 51 dividend mixed with split-adjusted Rs 90 bar would corrupt yield!
        raw_div = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=date(2022, 6, 15),
            value=Decimal("51"),
            price_basis=PriceBasis.RAW,
        )
        calc = TotalReturnCalculator(corporate_actions=[raw_div])
        with pytest.raises(
            ValueError,
            match="Dividend price basis .* does not match ex-date MarketBar price_basis",
        ):
            calc.calculate(TargetDefinition("total_return", 1), inst_id, yf_bars, date(2022, 6, 14))


# ---------------------------------------------------------------------------
# 2. Splits (2:1, 5:1), PIT Feature Safety, Parity & Target Distinction
# ---------------------------------------------------------------------------


class TestSplitFeatureAndTargetCorrectness:
    def test_five_for_one_split_keeps_features_and_targets_continuous(self) -> None:
        inst_id = uuid4()
        # Days 1..4 at 1000, Day 5 (Jan 5) has 5:1 split -> price drops 1000 -> 200
        # Days 6..7 at 200, 210
        closes = ["1000", "1000", "1000", "1000", "200", "200", "210"]
        bars = [
            _make_bar(
                datetime(2026, 1, 1 + i, 10, tzinfo=UTC),
                Decimal(c),
                inst_id,
                high=Decimal(c) + Decimal("10") if i < 4 else Decimal(c) + Decimal("2"),
                low=Decimal(c) - Decimal("10") if i < 4 else Decimal(c) - Decimal("2"),
                volume=Decimal("1000") if i < 4 else Decimal("5000"),
            )
            for i, c in enumerate(closes)
        ]
        split = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=date(2026, 1, 5),
            value=Decimal("5"),
        )
        repo = _InMemoryCorporateActionRepo([split])
        engine = FeatureEngine(create_cross_sectional_feature_registry())
        builder = DatasetBuilder(feature_engine=engine, corporate_action_repository=repo)

        features = [
            FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d ret", {"window": 1}),
            FeatureDefinition("sma", FeatureCategory.TECHNICAL, "3d sma", {"window": 3}),
            FeatureDefinition("price_to_sma", FeatureCategory.TECHNICAL, "p/sma", {"window": 3}),
            FeatureDefinition("atr_pct", FeatureCategory.TECHNICAL, "atr%", {"window": 3}),
        ]
        target_fwd = TargetDefinition("forward_return", horizon_bars=1)
        target_tot = TargetDefinition("total_return", horizon_bars=1)

        train_fwd = builder.build_dataset(inst_id, bars, features, target_fwd)
        train_tot = builder.build_dataset(inst_id, bars, features, target_tot)
        inf_m = builder.build_inference_dataset(inst_id, bars, features)

        # Row on Jan 4 (before split Jan 5): PIT sees pre-split prices (SMA=1000, forward_return=0)
        jan4_row = next(r for r in train_fwd.rows if r.observation_date == date(2026, 1, 4))
        assert jan4_row.feature_values[0] == Decimal("0")  # return(1)
        assert jan4_row.feature_values[1] == Decimal("1000")  # PIT SMA(3) still 1000!
        assert jan4_row.feature_values[2] == Decimal("0")  # price_to_sma(3)
        assert jan4_row.target_value == Decimal("0")  # 5:1 split creates 0 return, not -0.80

        # Row on Jan 5 (split day): adjusted history -> 0% return, SMA=200 (not 733.33!), price_to_sma=0
        jan5_row = next(r for r in train_fwd.rows if r.observation_date == date(2026, 1, 5))
        assert jan5_row.feature_values[0] == Decimal("0")
        assert jan5_row.feature_values[1] == Decimal("200")
        assert jan5_row.feature_values[2] == Decimal("0")
        assert jan5_row.target_value == Decimal("0")

        # Exact parity between build_dataset (both targets) and build_inference_dataset
        for r_fwd in train_fwd.rows:
            r_tot = next(r for r in train_tot.rows if r.observation_date == r_fwd.observation_date)
            r_inf = next(r for r in inf_m.rows if r.observation_date == r_fwd.observation_date)
            assert r_fwd.feature_values == r_tot.feature_values == r_inf.feature_values

    def test_split_and_dividend_on_exact_same_date(self) -> None:
        inst_id = uuid4()
        # Jan 5: pre-split close = 200
        # Jan 6: BOTH 2:1 split AND Rs 5 dividend (post-split/ex-div close = 95)
        bars = [
            _make_bar(datetime(2026, 1, 5, 10, tzinfo=UTC), Decimal("200"), inst_id),
            _make_bar(datetime(2026, 1, 6, 10, tzinfo=UTC), Decimal("95"), inst_id),
        ]
        split = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=date(2026, 1, 6),
            value=Decimal("2"),
        )
        dividend = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=date(2026, 1, 6),
            value=Decimal("5"),
            currency="INR",
        )

        fwd_calc = ForwardReturnCalculator(corporate_actions=[split, dividend])
        tot_calc = TotalReturnCalculator(corporate_actions=[split, dividend])

        fwd_res = fwd_calc.calculate(
            TargetDefinition("forward_return", 1), inst_id, bars, date(2026, 1, 5)
        )
        tot_res = tot_calc.calculate(
            TargetDefinition("total_return", 1), inst_id, bars, date(2026, 1, 5)
        )

        assert fwd_res is not None and tot_res is not None
        # Price return ignores dividend: 95 / (200 / 2) - 1 = -0.05
        assert fwd_res.value == Decimal("-0.05")
        # Total return reinvests Rs 5 at raw post-split close 95: (95/100) * (1 + 5/95) - 1 = 0
        assert tot_res.value == Decimal("0")

    def test_multiple_same_day_dividends_compounded_correctly(self) -> None:
        inst_id = uuid4()
        # Price drops 100 -> 85 on ex-date due to interim Rs 5 + special Rs 10 = Rs 15 total dividend
        bars = [
            _make_bar(datetime(2026, 1, 5, 10, tzinfo=UTC), Decimal("100"), inst_id),
            _make_bar(datetime(2026, 1, 6, 10, tzinfo=UTC), Decimal("85"), inst_id),
        ]
        div_interim = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=date(2026, 1, 6),
            value=Decimal("5.00"),
            currency="INR",
            description="Interim Dividend",
        )
        div_special = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=date(2026, 1, 6),
            value=Decimal("10.00"),
            currency="INR",
            description="Special Dividend",
        )

        tot_calc = TotalReturnCalculator(corporate_actions=[div_interim, div_special])
        res = tot_calc.calculate(
            TargetDefinition("total_return", 1), inst_id, bars, date(2026, 1, 5)
        )
        assert res is not None
        # (85 / 100) * (1 + 15 / 85) - 1 = 0.85 * (100 / 85) - 1 = 0
        assert res.value == Decimal("0")


# ---------------------------------------------------------------------------
# 3. Corporate Action Ingestion: Bonus Normalization & Quarantine
# ---------------------------------------------------------------------------


class TestCorporateActionIngestionService:
    def test_bonus_ratio_normalization_helper(self) -> None:
        assert normalize_bonus_to_split_ratio(Decimal("1"), Decimal("1")) == Decimal("2")
        assert normalize_bonus_to_split_ratio(Decimal("1"), Decimal("2")) == Decimal("1.5")
        assert normalize_bonus_to_split_ratio(Decimal("2"), Decimal("1")) == Decimal("3")

    def test_ingests_splits_bonus_multiple_same_day_dividends_and_quarantines_unsupported(
        self,
    ) -> None:
        inst_id = uuid4()
        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)

        ca_repo = _InMemoryCorporateActionRepo()
        q_repo = _InMemoryQuarantineRepo()
        run_repo = _InMemoryIngestionRunRepo()

        events = [
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="bonus",
                execution_date=date(2026, 2, 1),
                bonus_shares=Decimal("1"),
                existing_shares=Decimal("2"),
                description="1:2 Bonus Issue",
            ),
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="dividend",
                execution_date=date(2026, 3, 10),
                value=Decimal("5"),
                currency="INR",
                description="Interim Dividend",
            ),
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="dividend",
                execution_date=date(2026, 3, 10),
                value=Decimal("10"),
                currency="INR",
                description="Special Dividend",
            ),
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="demerger",
                execution_date=date(2026, 4, 15),
                value=Decimal("1"),
                description="Demerger of subsidiary",
            ),
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="split",  # Mislabeled by upstream provider!
                execution_date=date(2026, 5, 20),
                value=Decimal("1.2"),
                description="Rights issue adjustment factor",
            ),
        ]
        provider = MagicMock()
        provider.get_corporate_actions.return_value = events

        service = CorporateActionIngestionService(
            instrument_repository=inst_repo,
            corporate_action_repository=ca_repo,
            corporate_actions_provider=provider,
            quarantined_action_repository=q_repo,
            ingestion_run_repository=run_repo,
        )

        res1 = service.ingest(inst_id, date(2026, 1, 1), date(2026, 12, 31))
        assert res1.received_count == 5
        assert res1.inserted_count == 3  # 1 bonus->split + 2 same-day dividends
        assert res1.quarantined_count == 2  # demerger + rights issue
        assert len(ca_repo.items) == 3
        assert len(q_repo.items) == 2

        bonus_split = next(a for a in ca_repo.items if a.action_type == CorporateActionType.SPLIT)
        assert bonus_split.value == Decimal("1.5")

        same_day_divs = ca_repo.get_by_instrument_and_date(
            inst_id, date(2026, 3, 10), action_type=CorporateActionType.DIVIDEND
        )
        assert len(same_day_divs) == 2
        assert sum(d.value for d in same_day_divs) == Decimal("15")

        # Re-ingestion must be idempotent (zero duplicate inserts)
        res2 = service.ingest(inst_id, date(2026, 1, 1), date(2026, 12, 31))
        assert res2.inserted_count == 0
        assert res2.skipped_count == 3
        assert len(ca_repo.items) == 3
        assert len(q_repo.items) == 2

    @patch("app.infrastructure.providers.development.yfinance_corporate_actions.yf.Ticker")
    def test_yfinance_corporate_actions_provider_tags_split_adjusted_dividends(
        self, mock_ticker: MagicMock
    ) -> None:
        inst_repo = MagicMock()
        inst_id = uuid4()
        inst_repo.get_by_id.return_value = MagicMock(symbol="TATASTEEL", exchange_code="NSE")

        mock_ticker.return_value.splits = pd.Series(
            [10.0],
            index=pd.DatetimeIndex([datetime(2022, 7, 28, 9, 15, tzinfo=UTC)]),
        )
        mock_ticker.return_value.dividends = pd.Series(
            [5.1],
            index=pd.DatetimeIndex([datetime(2022, 6, 15, 9, 15, tzinfo=UTC)]),
        )

        provider = YFinanceCorporateActionsProvider(inst_repo)
        events = provider.get_corporate_actions(inst_id, date(2022, 1, 1), date(2022, 12, 31))

        assert len(events) == 2
        div_evt = next(e for e in events if e.raw_type == "dividend")
        assert div_evt.value == Decimal("5.1")
        assert div_evt.price_basis == PriceBasis.SPLIT_ADJUSTED
        assert div_evt.currency == "INR"


class TestDatasetBuilderQuarantineProtection:
    def test_quarantined_demerger_excludes_affected_windows_from_training_and_inference(
        self,
    ) -> None:
        inst_id = uuid4()
        # Day 5 (Jan 6) has a demerger drop 100 -> 70
        closes = ["100", "100", "100", "100", "100", "70", "70", "70", "70", "70"]
        bars = [
            _make_bar(datetime(2026, 1, 1 + i, 10, tzinfo=UTC), Decimal(c), inst_id)
            for i, c in enumerate(closes)
        ]
        demerger = QuarantinedCorporateAction(
            instrument_id=inst_id,
            raw_action_type="demerger",
            execution_date=date(2026, 1, 6),
            reason="Unsupported demerger",
        )
        q_repo = _InMemoryQuarantineRepo([demerger])
        ca_repo = _InMemoryCorporateActionRepo([])
        engine = FeatureEngine(create_default_feature_registry())
        builder = DatasetBuilder(
            feature_engine=engine,
            corporate_action_repository=ca_repo,
            quarantined_action_repository=q_repo,
        )

        features = [
            FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d ret", {"window": 1}),
        ]
        target = TargetDefinition("forward_return", horizon_bars=1)

        train_m = builder.build_dataset(inst_id, bars, features, target)
        inf_m = builder.build_inference_dataset(inst_id, bars, features)

        # Jan 5 -> Jan 6 target crosses demerger -> excluded
        # Jan 6 (obs) has 1d return crossing Jan 5 -> Jan 6 -> excluded
        # Jan 7 (obs) has clean [Jan 6, Jan 7] lookback (70 -> 70) -> retained!
        train_dates = set(train_m.observation_dates)
        inf_dates = set(inf_m.observation_dates)
        assert date(2026, 1, 5) not in train_dates
        assert date(2026, 1, 6) not in train_dates
        assert date(2026, 1, 6) not in inf_dates
        assert date(2026, 1, 7) in train_dates
        assert date(2026, 1, 7) in inf_dates


# ---------------------------------------------------------------------------
# 4. Normalized Cross-Sectional Feature Calculators
# ---------------------------------------------------------------------------


class TestNormalizedFeatureCalculators:
    def test_default_vs_cross_sectional_registry_backward_compatibility(self) -> None:
        base_reg = create_default_feature_registry()
        norm_reg = create_cross_sectional_feature_registry()
        assert len(base_reg) == 5
        assert len(norm_reg) == 9
        for name in ("price_to_sma", "atr_pct", "bollinger_pct_b", "volatility"):
            assert name in norm_reg

    def test_normalized_features_are_scale_invariant_across_stock_prices(self) -> None:
        inst_low = uuid4()
        inst_high = uuid4()
        closes = ["100", "105", "110", "108", "115"]
        bars_low = [
            _make_bar(
                datetime(2026, 1, 1 + i, 10, tzinfo=UTC),
                Decimal(c),
                inst_low,
                high=Decimal(c) + Decimal("2"),
                low=Decimal(c) - Decimal("2"),
            )
            for i, c in enumerate(closes)
        ]
        # Exact 10x higher INR price stock with identical percentage moves
        bars_high = [
            _make_bar(
                datetime(2026, 1, 1 + i, 10, tzinfo=UTC),
                Decimal(c) * Decimal("10"),
                inst_high,
                high=(Decimal(c) + Decimal("2")) * Decimal("10"),
                low=(Decimal(c) - Decimal("2")) * Decimal("10"),
            )
            for i, c in enumerate(closes)
        ]

        engine = FeatureEngine(create_cross_sectional_feature_registry())
        as_of = date(2026, 1, 5)
        ctx_low = FeatureCalculationContext(inst_low, as_of, bars_low)
        ctx_high = FeatureCalculationContext(inst_high, as_of, bars_high)

        defs = [
            FeatureDefinition("price_to_sma", FeatureCategory.TECHNICAL, "p/sma", {"window": 3}),
            FeatureDefinition("atr_pct", FeatureCategory.TECHNICAL, "atr%", {"window": 3}),
            FeatureDefinition(
                "bollinger_pct_b", FeatureCategory.TECHNICAL, "%B", {"window": 3, "k": 2}
            ),
            FeatureDefinition("volatility", FeatureCategory.TECHNICAL, "vol", {"window": 3}),
        ]
        for defn in defs:
            v_low = engine.calculate(defn, ctx_low)
            v_high = engine.calculate(defn, ctx_high)
            assert v_low is not None and v_high is not None
            assert isinstance(v_low.value, Decimal)
            assert abs(v_low.value - v_high.value) < Decimal("1e-24")


# ---------------------------------------------------------------------------
# 5. Fail-Closed Legacy Unknown Provenance & Classification Safety
# ---------------------------------------------------------------------------


class TestLegacyUnknownProvenanceFailClosed:
    def test_migration_and_orm_default_unknown_never_raw(self) -> None:
        mig_path = (
            Path(__file__).resolve().parents[2]
            / "alembic"
            / "versions"
            / "d4f8b2a19c30_m12_price_basis_and_corporate_action_hardening.py"
        )
        spec = importlib.util.spec_from_file_location("m12_mig_unit", mig_path)
        assert spec is not None and spec.loader is not None
        migration: Any = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)

        added_columns: list[tuple[str, str, object]] = []

        def fake_add_column(table_name: str, column: object) -> None:
            col_name = getattr(column, "name", "")
            server_default = getattr(column, "server_default", None)
            default_arg = getattr(server_default, "arg", None)
            added_columns.append((table_name, str(col_name), default_arg))

        with patch.object(migration.op, "add_column", side_effect=fake_add_column):
            with (
                patch.object(migration.op, "drop_constraint"),
                patch.object(migration.op, "create_index"),
                patch.object(migration.op, "create_table"),
            ):
                migration.upgrade()

        assert ("market_bars", "price_basis", "unknown") in added_columns
        assert ("corporate_actions", "price_basis", "unknown") in added_columns
        assert (
            getattr(MarketBarModel.__table__.c.price_basis.server_default, "arg", None) == "unknown"
        )
        assert (
            getattr(CorporateActionModel.__table__.c.price_basis.server_default, "arg", None)
            == "unknown"
        )

    def test_unknown_bars_fail_closed_in_adjusted_price_service_with_and_without_splits(
        self,
    ) -> None:
        inst_id = uuid4()
        bars = [
            _make_bar(
                datetime(2026, 1, 1, 10, tzinfo=UTC),
                Decimal("100"),
                inst_id,
                price_basis=PriceBasis.UNKNOWN,
            ),
            _make_bar(
                datetime(2026, 1, 2, 10, tzinfo=UTC),
                Decimal("50"),
                inst_id,
                price_basis=PriceBasis.UNKNOWN,
            ),
        ]
        split = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=date(2026, 1, 2),
            value=Decimal("2"),
        )

        # Must fail closed even when splits=[] so unknown legacy bars are never treated as RAW
        with pytest.raises(ValueError, match="unknown"):
            AdjustedPriceService.adjust(bars, [])

        with pytest.raises(ValueError, match="unknown"):
            AdjustedPriceService.adjust(bars, [split])

    def test_unknown_bars_fail_closed_in_feature_engine_and_dataset_builder(self) -> None:
        inst_id = uuid4()
        unknown_bars = [
            _make_bar(
                datetime(2026, 1, 1 + i, 10, tzinfo=UTC),
                Decimal("100") + Decimal(i),
                inst_id,
                price_basis=PriceBasis.UNKNOWN,
            )
            for i in range(6)
        ]

        engine = FeatureEngine(create_cross_sectional_feature_registry())
        for feat_name, params in [
            ("return", {"window": 1}),
            ("price_to_sma", {"window": 3}),
        ]:
            defn = FeatureDefinition(feat_name, FeatureCategory.TECHNICAL, feat_name, params)
            ctx = FeatureCalculationContext(inst_id, date(2026, 1, 6), unknown_bars)
            with pytest.raises(ValueError, match="unknown"):
                engine.calculate(defn, ctx)

        builder = DatasetBuilder(
            feature_engine=engine,
            corporate_action_repository=_InMemoryCorporateActionRepo([]),
        )
        features = [FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d", {"window": 1})]

        with pytest.raises(ValueError, match="unknown"):
            builder.build_dataset(
                inst_id,
                unknown_bars,
                features,
                TargetDefinition("forward_return", 1),
            )
        with pytest.raises(ValueError, match="unknown"):
            builder.build_dataset(
                inst_id,
                unknown_bars,
                features,
                TargetDefinition("total_return", 1),
            )
        with pytest.raises(ValueError, match="unknown"):
            builder.build_inference_dataset(inst_id, unknown_bars, features)

    def test_unknown_bars_and_dividends_fail_closed_in_return_calculators(self) -> None:
        inst_id = uuid4()
        bars_unknown_end = [
            _make_bar(
                datetime(2026, 1, 1, 10, tzinfo=UTC),
                Decimal("100"),
                inst_id,
                price_basis=PriceBasis.UNKNOWN,
            ),
            _make_bar(
                datetime(2026, 1, 2, 10, tzinfo=UTC),
                Decimal("110"),
                inst_id,
                price_basis=PriceBasis.UNKNOWN,
            ),
        ]
        fwd = ForwardReturnCalculator()
        with pytest.raises(ValueError, match="unknown"):
            fwd.calculate(
                TargetDefinition("forward_return", 1), inst_id, bars_unknown_end, date(2026, 1, 1)
            )

        # Unknown intermediate bar in horizon must also fail closed even when endpoints are RAW
        bars_unknown_mid = [
            _make_bar(
                datetime(2026, 1, 1, 10, tzinfo=UTC),
                Decimal("100"),
                inst_id,
                price_basis=PriceBasis.RAW,
            ),
            _make_bar(
                datetime(2026, 1, 2, 10, tzinfo=UTC),
                Decimal("105"),
                inst_id,
                price_basis=PriceBasis.UNKNOWN,
            ),
            _make_bar(
                datetime(2026, 1, 3, 10, tzinfo=UTC),
                Decimal("110"),
                inst_id,
                price_basis=PriceBasis.RAW,
            ),
        ]
        with pytest.raises(ValueError, match="unknown"):
            fwd.calculate(
                TargetDefinition("forward_return", 2), inst_id, bars_unknown_mid, date(2026, 1, 1)
            )

        # Two UNKNOWN (ex-bar and dividend) must NEVER cancel out as equal bases
        unknown_div = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=date(2026, 1, 2),
            value=Decimal("5"),
            currency="INR",
            price_basis=PriceBasis.UNKNOWN,
        )
        tot = TotalReturnCalculator(corporate_actions=[unknown_div])
        with pytest.raises(ValueError, match="unknown"):
            tot.calculate(
                TargetDefinition("total_return", 1), inst_id, bars_unknown_end, date(2026, 1, 1)
            )

        # Unknown dividend against RAW ex-date bar must also fail closed
        raw_bars = [
            _make_bar(
                datetime(2026, 1, 1, 10, tzinfo=UTC),
                Decimal("100"),
                inst_id,
                price_basis=PriceBasis.RAW,
            ),
            _make_bar(
                datetime(2026, 1, 2, 10, tzinfo=UTC),
                Decimal("105"),
                inst_id,
                price_basis=PriceBasis.RAW,
            ),
        ]
        with pytest.raises(ValueError, match="unknown"):
            tot.calculate(TargetDefinition("total_return", 1), inst_id, raw_bars, date(2026, 1, 1))

    def test_price_ingestion_rejects_unknown_bars_and_upgrades_legacy_on_reingest(self) -> None:
        inst_id = uuid4()
        start = datetime(2022, 7, 27, 9, 15, tzinfo=UTC)
        end = datetime(2022, 7, 28, 9, 15, tzinfo=UTC)

        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)

        # Provider emitting UNKNOWN must be rejected fail-closed
        bar_repo = MagicMock()
        bar_repo.get_bars.return_value = []
        unknown_provider = MagicMock()
        unknown_provider.get_bars.return_value = [
            _make_bar(start, Decimal("95.94"), inst_id, price_basis=PriceBasis.UNKNOWN)
        ]
        svc = PriceIngestionService(inst_repo, bar_repo, unknown_provider)
        with pytest.raises(DataProviderError, match="unknown"):
            svc.ingest_bars(inst_id, start, end, "1d")

        # Existing UNKNOWN bar with same OHLCV is updated (not skipped!) when Yahoo re-ingests SPLIT_ADJUSTED
        existing_unknown = _make_bar(
            start, Decimal("95.94"), inst_id, price_basis=PriceBasis.UNKNOWN
        )
        reingested_yf = _make_bar(
            start, Decimal("95.94"), inst_id, price_basis=PriceBasis.SPLIT_ADJUSTED
        )
        bar_repo.get_bars.return_value = [existing_unknown]
        yf_provider = MagicMock()
        yf_provider.get_bars.return_value = [reingested_yf]
        svc_reingest = PriceIngestionService(inst_repo, bar_repo, yf_provider)
        result = svc_reingest.ingest_bars(inst_id, start, end, "1d")
        assert result.updated_count == 1
        assert result.skipped_count == 0
        bar_repo.upsert_bars.assert_called_once()
        assert bar_repo.upsert_bars.call_args[0][0][0].price_basis == PriceBasis.SPLIT_ADJUSTED

    def test_corporate_action_ingestion_quarantines_unknown_dividend_and_upgrades_on_reingest(
        self,
    ) -> None:
        inst_id = uuid4()
        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)

        legacy_div = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=date(2022, 6, 15),
            value=Decimal("5.1"),
            currency="INR",
            description=None,
            price_basis=PriceBasis.UNKNOWN,
        )
        ca_repo = _InMemoryCorporateActionRepo([legacy_div])
        q_repo = _InMemoryQuarantineRepo([])
        provider = MagicMock()
        provider.get_corporate_actions.return_value = [
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="dividend",
                execution_date=date(2022, 6, 15),
                value=Decimal("5.1"),
                currency="INR",
                description="yfinance cash dividend (split-adjusted)",
                price_basis=PriceBasis.SPLIT_ADJUSTED,
            ),
            RawCorporateActionEvent(
                instrument_id=inst_id,
                raw_type="dividend",
                execution_date=date(2022, 8, 1),
                value=Decimal("2.0"),
                currency="INR",
                description="legacy unknown div",
                price_basis=PriceBasis.UNKNOWN,
            ),
        ]

        svc = CorporateActionIngestionService(inst_repo, ca_repo, provider, q_repo)
        res = svc.ingest(inst_id, date(2022, 1, 1), date(2022, 12, 31))
        assert res.updated_count == 1
        assert res.inserted_count == 0
        assert res.quarantined_count == 1
        assert len(ca_repo.items) == 1
        assert ca_repo.items[0].price_basis == PriceBasis.SPLIT_ADJUSTED
        assert len(q_repo.items) == 1
        assert "unknown" in q_repo.items[0].reason.lower()

    def test_price_provenance_service_validates_inputs_and_records_audit(self) -> None:
        inst_id = uuid4()
        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)
        bar_repo = MagicMock()
        bar_repo.classify_price_basis.return_value = 5
        bar_repo.count_by_price_basis.return_value = {PriceBasis.SPLIT_ADJUSTED: 5}
        run_repo = _InMemoryIngestionRunRepo()

        svc = PriceProvenanceService(
            instrument_repository=inst_repo,
            market_bar_repository=bar_repo,
            ingestion_run_repository=run_repo,
        )

        with pytest.raises(ValueError, match="PriceBasis.RAW or PriceBasis.SPLIT_ADJUSTED"):
            svc.classify_legacy_bars(
                inst_id, PriceBasis.UNKNOWN, verification_source="manual_audit"
            )

        with pytest.raises(ValueError, match="verification_source"):
            svc.classify_legacy_bars(inst_id, PriceBasis.RAW, verification_source="   ")

        inst_repo.get_by_id.return_value = None
        with pytest.raises(InstrumentNotFoundError):
            svc.classify_legacy_bars(inst_id, PriceBasis.RAW, verification_source="manual_audit")

        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)
        res = svc.classify_legacy_bars(
            inst_id,
            PriceBasis.SPLIT_ADJUSTED,
            verification_source="audit:yfinance_2026_verify",
        )
        assert res.updated_count == 5
        assert res.remaining_unknown_count == 0
        assert res.verified_basis == PriceBasis.SPLIT_ADJUSTED
        assert len(run_repo.runs) == 1
        assert run_repo.runs[0].ingestion_type == "price_provenance_classification"
        assert run_repo.runs[0].provider == "audit:yfinance_2026_verify"
