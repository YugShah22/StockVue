"""M2 Multi-Instrument Research Engine Unit Tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import UUID

import pytest

from app.core.exceptions import DataNotFoundError
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.market_bar import MarketBar
from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.inference_row import InferenceRow
from app.domain.prediction.panel_dataset import (
    PanelFeatureMatrix,
    PanelInferenceMatrix,
)
from app.domain.prediction.split_config import SplitConfig
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.repositories.index_constituent_repository import IndexConstituentRepository
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder
from app.services.prediction.dataset_splitter import DatasetSplitter, PanelDatasetValidator
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter


class _InMemoryIndexConstituentRepo(IndexConstituentRepository):
    def __init__(self) -> None:
        self._records: list[IndexConstituent] = []

    def add(self, constituent: IndexConstituent) -> None:
        self._records.append(constituent)

    def get_by_id(self, constituent_id: UUID) -> IndexConstituent | None:
        return next((r for r in self._records if r.constituent_id == constituent_id), None)

    def get_for_instrument(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        *,
        include_superseded: bool = False,
    ) -> list[IndexConstituent]:
        out = [
            r
            for r in self._records
            if r.index_code == index_code
            and r.instrument_id == instrument_id
            and (include_superseded or r.superseded_at is None)
        ]
        return sorted(out, key=lambda r: (r.effective_from, r.recorded_at))

    def get_constituents_as_of(
        self,
        index_code: IndexCode,
        market_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        out = [
            r
            for r in self._records
            if r.index_code == index_code and r.is_active_as_of(market_date, knowledge_cutoff)
        ]
        return sorted(out, key=lambda r: (r.effective_from, r.instrument_id))

    def get_membership_changes(
        self,
        index_code: IndexCode,
        start_date: date,
        end_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        out: list[IndexConstituent] = []
        for r in self._records:
            if r.index_code != index_code:
                continue
            if knowledge_cutoff is None:
                if r.superseded_at is not None:
                    continue
            else:
                if r.recorded_at > knowledge_cutoff or (
                    r.superseded_at is not None and r.superseded_at <= knowledge_cutoff
                ):
                    continue
            if r.effective_from <= end_date and (
                r.effective_to is None or r.effective_to >= start_date
            ):
                out.append(r)
        return sorted(out, key=lambda r: (r.effective_from, r.instrument_id, r.recorded_at))

    def has_any_history(
        self,
        index_code: IndexCode,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> bool:
        for r in self._records:
            if r.index_code != index_code:
                continue
            if knowledge_cutoff is None:
                if r.superseded_at is None:
                    return True
            else:
                if r.recorded_at <= knowledge_cutoff and (
                    r.superseded_at is None or r.superseded_at > knowledge_cutoff
                ):
                    return True
        return False

    def has_overlap(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        effective_from: date,
        effective_to: date | None = None,
        *,
        exclude_constituent_id: UUID | None = None,
    ) -> bool:
        for r in self._records:
            if (
                r.index_code == index_code
                and r.instrument_id == instrument_id
                and r.superseded_at is None
                and r.constituent_id != exclude_constituent_id
            ):
                if (effective_to is None or r.effective_from < effective_to) and (
                    r.effective_to is None or r.effective_to > effective_from
                ):
                    return True
        return False

    def supersede_and_add(
        self,
        prior_constituent_id: UUID,
        replacement: IndexConstituent,
        superseded_at: datetime,
    ) -> None:
        idx = next(
            i for i, r in enumerate(self._records) if r.constituent_id == prior_constituent_id
        )
        prior = self._records[idx]
        self._records[idx] = IndexConstituent(
            constituent_id=prior.constituent_id,
            index_code=prior.index_code,
            instrument_id=prior.instrument_id,
            effective_from=prior.effective_from,
            effective_to=prior.effective_to,
            source=prior.source,
            source_reference=prior.source_reference,
            recorded_at=prior.recorded_at,
            superseded_at=superseded_at,
            superseded_by_id=replacement.constituent_id,
        )
        self._records.append(replacement)


def _trading_days(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def _make_series(
    instrument_id: UUID,
    dates: list[date],
    *,
    start_price: Decimal = Decimal("100"),
    step: Decimal = Decimal("1"),
    price_basis: PriceBasis = PriceBasis.RAW,
) -> list[MarketBar]:
    bars: list[MarketBar] = []
    for i, d in enumerate(dates):
        close = start_price + step * Decimal(i)
        bars.append(
            MarketBar(
                instrument_id=instrument_id,
                timestamp=datetime(d.year, d.month, d.day, 15, 30, tzinfo=UTC),
                open=close - Decimal("0.5"),
                high=close + Decimal("2.0"),
                low=close - Decimal("2.0"),
                close=close,
                volume=Decimal("10000"),
                price_basis=price_basis,
            )
        )
    return bars


def _default_features() -> list[FeatureDefinition]:
    return [
        FeatureDefinition(
            name="return",
            category=FeatureCategory.TECHNICAL,
            description="1-day return",
            parameters={"window": 1},
        ),
        FeatureDefinition(
            name="sma",
            category=FeatureCategory.TECHNICAL,
            description="5-day SMA",
            parameters={"window": 5},
        ),
        FeatureDefinition(
            name="rsi",
            category=FeatureCategory.TECHNICAL,
            description="5-day RSI",
            parameters={"window": 5},
        ),
        FeatureDefinition(
            name="atr",
            category=FeatureCategory.TECHNICAL,
            description="5-day ATR",
            parameters={"window": 5},
        ),
        FeatureDefinition(
            name="bollinger_bands",
            category=FeatureCategory.TECHNICAL,
            description="5-day Bollinger",
            parameters={"window": 5},
        ),
    ]


def _default_target(horizon: int = 20) -> TargetDefinition:
    return TargetDefinition(name="forward_return", horizon_bars=horizon)


def _builder(idx_repo: IndexConstituentRepository | None = None) -> DatasetBuilder:
    engine = FeatureEngine(create_cross_sectional_feature_registry())
    return DatasetBuilder(
        feature_engine=engine,
        index_constituent_repository=idx_repo,
    )


class TestMultiInstrumentDatasetConstruction:
    def test_build_multi_instrument_panel_deterministic_and_single_instrument_compatible(
        self,
    ) -> None:
        id_a = UUID("00000000-0000-0000-0000-00000000000a")
        id_b = UUID("00000000-0000-0000-0000-00000000000b")
        days = _trading_days(date(2025, 1, 1), 60)

        bars_a = _make_series(id_a, days, start_price=Decimal("100"), step=Decimal("1.5"))
        bars_b = _make_series(id_b, days, start_price=Decimal("500"), step=Decimal("3.0"))

        features = _default_features()
        target = _default_target(horizon=20)
        builder = _builder()

        # Single-instrument baselines
        single_a = builder.build_dataset(id_a, bars_a, features, target)
        single_b = builder.build_dataset(id_b, bars_b, features, target)

        # Panel from interleaved / reversed flat bar input
        combined_bars = list(reversed(bars_b + bars_a))
        panel_1 = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=combined_bars,
            instrument_ids=[id_b, id_a],
        )
        # Re-build with explicit mapping input to prove determinism
        panel_2 = builder.build_panel_dataset(
            features=features,
            target=target,
            bars={id_a: bars_a, id_b: bars_b},
            instrument_ids=[id_a, id_b],
        )

        assert panel_1 == panel_2
        assert panel_1.instrument_ids == (id_a, id_b)
        assert len(panel_1) == len(single_a) + len(single_b)
        assert panel_1.rows_for_instrument(id_a) == single_a.rows
        assert panel_1.rows_for_instrument(id_b) == single_b.rows

        # Strictly ordered by (observation_date, instrument_id)
        order_keys = [(r.observation_date, r.instrument_id) for r in panel_1.rows]
        assert order_keys == sorted(order_keys)

        # Compatibility for unlabeled panel inference vs single-instrument inference
        inf_a = builder.build_inference_dataset(id_a, bars_a, features)
        inf_b = builder.build_inference_dataset(id_b, bars_b, features)
        panel_inf = builder.build_panel_inference_dataset(
            features=features,
            bars=combined_bars,
            instrument_ids=[id_a, id_b],
        )
        assert panel_inf.rows_for_instrument(id_a) == inf_a.rows
        assert panel_inf.rows_for_instrument(id_b) == inf_b.rows

    def test_historical_nifty50_membership_rotation_and_no_survivorship_bias(self) -> None:
        id_old = UUID("11111111-1111-1111-1111-111111111111")
        id_new = UUID("22222222-2222-2222-2222-222222222222")
        days = _trading_days(date(2025, 1, 1), 80)
        cutoff_rotation = days[40]
        rec_time = datetime(2025, 1, 1, tzinfo=UTC)

        idx_repo = _InMemoryIndexConstituentRepo()
        # Old member present at start, removed on cutoff_rotation
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_old,
                effective_from=days[0],
                effective_to=cutoff_rotation,
                source="NSE",
                recorded_at=rec_time,
            )
        )
        # New member joins strictly on cutoff_rotation (must be excluded before cutoff_rotation!)
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_new,
                effective_from=cutoff_rotation,
                effective_to=None,
                source="NSE",
                recorded_at=rec_time,
            )
        )

        bars = _make_series(id_old, days) + _make_series(id_new, days)
        builder = _builder(idx_repo)
        panel = builder.build_panel_dataset(
            features=_default_features(),
            target=_default_target(horizon=20),
            bars=bars,
            universe=IndexCode.NIFTY_50,
        )

        old_dates = {r.observation_date for r in panel.rows_for_instrument(id_old)}
        new_dates = {r.observation_date for r in panel.rows_for_instrument(id_new)}

        # Removed stock is retained for dates prior to cutoff_rotation, excluded on/after removal
        assert old_dates
        assert max(old_dates) < cutoff_rotation
        # Added stock is excluded before cutoff_rotation, included starting from cutoff_rotation
        assert new_dates
        assert min(new_dates) >= cutoff_rotation
        assert panel.universe == UniverseFilter(index_code=IndexCode.NIFTY_50)

    def test_feature_and_target_isolation_across_instruments(self) -> None:
        id_a = UUID("aaaa0000-0000-0000-0000-000000000001")
        id_b = UUID("bbbb0000-0000-0000-0000-000000000002")
        days = _trading_days(date(2025, 2, 3), 55)

        bars_a = _make_series(id_a, days, start_price=Decimal("200"), step=Decimal("2"))
        bars_b_1 = _make_series(id_b, days, start_price=Decimal("50"), step=Decimal("0.5"))
        # Drastically perturb B's prices and add a 5:1 split only on B
        bars_b_2 = _make_series(
            id_b,
            days[:25],
            start_price=Decimal("5000"),
            step=Decimal("25"),
        ) + _make_series(
            id_b,
            days[25:],
            start_price=Decimal("1125"),
            step=Decimal("5"),
        )
        split_b = CorporateAction(
            instrument_id=id_b,
            action_type=CorporateActionType.SPLIT,
            execution_date=days[25],
            value=Decimal("5"),
        )

        builder = _builder()
        features = _default_features()
        target = _default_target(horizon=20)

        panel_1 = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars_a + bars_b_1,
            instrument_ids=[id_a, id_b],
        )
        panel_2 = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars_b_2 + bars_a,
            instrument_ids=[id_a, id_b],
            corporate_actions=[split_b],
        )

        # Changing or splitting B has ZERO effect on A's features or 20-day forward returns!
        assert panel_1.rows_for_instrument(id_a) == panel_2.rows_for_instrument(id_a)

        # And on B across split day, target adjusts properly (no artificial -80% loss!)
        split_prev_row = next(
            r for r in panel_2.rows_for_instrument(id_b) if r.observation_date == days[24]
        )
        assert split_prev_row.target_value > Decimal("0")

    def test_unequal_histories_warmup_missing_features_targets_and_quarantines(self) -> None:
        id_early = UUID("00000000-0000-0000-0000-000000000101")
        id_late = UUID("00000000-0000-0000-0000-000000000102")
        days = _trading_days(date(2025, 1, 1), 100)

        bars_early = _make_series(id_early, days)
        # Late IPO only has bars[70:100] (30 bars total -> 19 SMA-20 warmup + 20-day horizon = 0 valid targets!)
        bars_late = _make_series(id_late, days[70:])

        # Add a quarantined demerger mid-series on id_early -> drops overlapping feature & target rows
        q_event = QuarantinedCorporateAction(
            instrument_id=id_early,
            raw_action_type="demerger",
            execution_date=days[35],
            reason="Unsupported demerger",
        )

        features = [
            FeatureDefinition(
                name="sma",
                category=FeatureCategory.TECHNICAL,
                description="20-day SMA",
                parameters={"window": 20},
            ),
        ]
        target = _default_target(horizon=20)
        builder = _builder()

        panel = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars_early + bars_late,
            instrument_ids=[id_early, id_late],
            quarantined_actions=[q_event],
        )

        sum_early = panel.summary_for_instrument(id_early)
        sum_late = panel.summary_for_instrument(id_late)
        assert sum_early is not None and sum_late is not None
        assert sum_early.bars_used == 100
        assert sum_early.retained_row_count > 0
        # No row retained whose window or horizon crosses quarantined date days[35]
        for r in panel.rows_for_instrument(id_early):
            assert not (r.observation_date < days[35] <= r.realization_date)

        # Late IPO had 30 bars with window=20 & horizon=20 -> insufficient for any complete sample;
        # zero rows invented/imputed with 0!
        assert sum_late.bars_used == 30
        assert sum_late.retained_row_count == 0
        assert (
            sum_late.dropped_incomplete_feature_count + sum_late.dropped_incomplete_target_count
            == 30
        )
        assert panel.rows_for_instrument(id_late) == ()
        assert panel.dropped_incomplete_feature_count > 0
        assert panel.dropped_incomplete_target_count > 0

        # Unknown price_basis fails closed rather than silently entering panel
        bad_bar = _make_series(id_late, [days[0]], price_basis=PriceBasis.UNKNOWN)
        with pytest.raises(ValueError, match="unknown"):
            builder.build_panel_dataset(
                features=features,
                target=target,
                bars=bars_early + bad_bar,
                instrument_ids=[id_early, id_late],
            )

    def test_duplicate_sample_key_and_invalid_panel_contracts_rejected(self) -> None:
        id_a = UUID("00000000-0000-0000-0000-000000000201")
        id_b = UUID("00000000-0000-0000-0000-000000000202")
        f_def = (
            FeatureDefinition(
                name="return",
                category=FeatureCategory.TECHNICAL,
                description="1-day return",
                parameters={"window": 1},
            ),
        )
        t_def = _default_target(20)
        d1 = date(2025, 3, 3)
        d2 = date(2025, 3, 4)

        r_a1 = DatasetRow(id_a, d1, date(2025, 4, 1), (Decimal("0.01"),), Decimal("0.05"))
        r_a1_dup = DatasetRow(id_a, d1, date(2025, 4, 1), (Decimal("0.02"),), Decimal("0.06"))
        r_b1 = DatasetRow(id_b, d1, date(2025, 4, 1), (Decimal("0.03"),), Decimal("0.07"))

        with pytest.raises(ValueError, match="duplicate sample key"):
            PanelFeatureMatrix(
                instrument_ids=(id_a, id_b),
                feature_names=("return_window_1",),
                feature_definitions=f_def,
                target_definition=t_def,
                rows=(r_a1, r_a1_dup),
            )

        # Out-of-order rows (instrument B before A on same date) rejected
        with pytest.raises(ValueError, match="deterministically ordered"):
            PanelFeatureMatrix(
                instrument_ids=(id_a, id_b),
                feature_names=("return_window_1",),
                feature_definitions=f_def,
                target_definition=t_def,
                rows=(r_b1, r_a1),
            )

        # Same duplicate protection on PanelInferenceMatrix
        inf1 = InferenceRow(id_a, d2, (Decimal("0.01"),))
        inf1_dup = InferenceRow(id_a, d2, (Decimal("0.09"),))
        with pytest.raises(ValueError, match="duplicate sample key"):
            PanelInferenceMatrix(
                instrument_ids=(id_a,),
                feature_names=("return_window_1",),
                feature_definitions=f_def,
                rows=(inf1, inf1_dup),
            )

        # Builder rejects duplicate instrument_ids and missing universe history
        builder = _builder(_InMemoryIndexConstituentRepo())
        with pytest.raises(ValueError, match="Duplicate instrument_ids"):
            builder.build_panel_dataset(
                features=list(f_def),
                target=t_def,
                bars=[],
                instrument_ids=[id_a, id_a],
            )
        with pytest.raises(DataNotFoundError, match="No constituent membership history"):
            builder.build_panel_dataset(
                features=list(f_def),
                target=t_def,
                bars=[],
                universe=IndexCode.NIFTY_50,
            )

    def test_knowledge_cutoff_and_bitemporal_corrections(self) -> None:
        id_a = UUID("00000000-0000-0000-0000-000000000301")
        id_b = UUID("00000000-0000-0000-0000-000000000302")
        days = _trading_days(date(2025, 1, 1), 65)

        t0 = datetime(2025, 1, 1, 9, 0, tzinfo=UTC)
        t_correction = datetime(2025, 6, 1, 9, 0, tzinfo=UTC)

        idx_repo = _InMemoryIndexConstituentRepo()
        # At t0, A is known active continuously and B is NOT recorded yet
        prior_a = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=id_a,
            effective_from=days[0],
            effective_to=None,
            source="NSE Initial",
            recorded_at=t0,
        )
        idx_repo.add(prior_a)

        # At t_correction, an audited correction closes A at days[20] and records backfill for B from days[0]
        corrected_a = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=id_a,
            effective_from=days[0],
            effective_to=days[20],
            source="NSE Correction",
            recorded_at=t_correction,
        )
        idx_repo.supersede_and_add(prior_a.constituent_id, corrected_a, t_correction)
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_b,
                effective_from=days[0],
                effective_to=None,
                source="NSE Backfill",
                recorded_at=t_correction,
            )
        )

        bars = _make_series(id_a, days) + _make_series(id_b, days)
        builder = _builder(idx_repo)
        features = _default_features()
        target = _default_target(20)

        # As of knowledge_cutoff = t0 (before correction): A active full history, B unknown!
        panel_as_of_t0 = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars,
            universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t0),
        )
        assert panel_as_of_t0.active_instrument_ids == (id_a,)
        assert panel_as_of_t0.rows_for_instrument(id_b) == ()
        assert max(r.observation_date for r in panel_as_of_t0.rows_for_instrument(id_a)) == days[44]

        # As of knowledge_cutoff = t_correction: A stops before days[20], B now visible!
        panel_as_of_corr = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars,
            universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t_correction),
        )
        assert panel_as_of_corr.active_instrument_ids == (id_a, id_b)
        assert (
            max(r.observation_date for r in panel_as_of_corr.rows_for_instrument(id_a)) < days[20]
        )

    def test_panel_splitting_and_walk_forward_purge_and_embargo(self) -> None:
        id_a = UUID("00000000-0000-0000-0000-000000000401")
        id_b = UUID("00000000-0000-0000-0000-000000000402")
        days = _trading_days(date(2025, 1, 1), 120)

        bars = _make_series(id_a, days) + _make_series(id_b, days)
        builder = _builder()
        panel = builder.build_panel_dataset(
            features=_default_features(),
            target=_default_target(horizon=20),
            bars=bars,
            instrument_ids=[id_a, id_b],
        )
        PanelDatasetValidator().validate(panel)

        # 1. Chronological SplitConfig on panel
        splitter = DatasetSplitter()
        split_cfg = SplitConfig(
            train_fraction=0.40,
            val_fraction=0.30,
            test_fraction=0.30,
            purge_overlap=True,
            embargo_bars=2,
        )
        split_res = splitter.split_panel(panel, split_cfg)

        # Every cross-sectional date group remains intact across partitions
        train_dates = {r.observation_date for r in split_res.train_rows}
        val_dates = {r.observation_date for r in split_res.val_rows}
        test_dates = {r.observation_date for r in split_res.test_rows}
        assert train_dates.isdisjoint(val_dates)
        assert val_dates.isdisjoint(test_dates)
        assert max(train_dates) < min(val_dates)
        assert max(val_dates) < min(test_dates)

        # Target-overlap purging holds across ALL instruments: min(val_dates) >= max(train.realization_date)
        max_train_real = max(r.realization_date for r in split_res.train_rows)
        max_val_real = max(max_train_real, max(r.realization_date for r in split_res.val_rows))
        assert min(val_dates) >= max_train_real
        assert min(test_dates) >= max_val_real
        assert split_res.val_rows_purged > 0
        # 2 embargoed distinct dates * 2 instruments = 4 rows embargoed per boundary
        assert split_res.val_rows_embargoed == 4
        assert split_res.test_rows_embargoed == 4

        # 2. WalkForwardSplitter.split_panel with purge and embargo
        wf_splitter = WalkForwardSplitter()
        wf_cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=25,
            val_window_size=30,
            test_window_size=30,
            step_size=10,
            purge_overlap=True,
            embargo_bars=2,
            min_train_samples=10,
        )
        wf_res = wf_splitter.split_panel(panel, wf_cfg)
        assert wf_res.folds_generated >= 1
        for fold in wf_res.folds:
            f_train_dates = {r.observation_date for r in fold.train_rows}
            f_val_dates = {r.observation_date for r in fold.val_rows}
            f_test_dates = {r.observation_date for r in fold.test_rows}
            assert f_train_dates.isdisjoint(f_val_dates)
            assert f_val_dates.isdisjoint(f_test_dates)
            f_max_train_real = max(r.realization_date for r in fold.train_rows)
            f_max_prior_real = max(f_max_train_real, max(r.realization_date for r in fold.val_rows))
            assert min(f_val_dates) >= f_max_train_real
            assert min(f_test_dates) >= f_max_prior_real
            assert fold.val_rows_purged > 0
            assert fold.val_rows_embargoed == 4

    def test_panel_purge_unequal_histories_and_staggered_realization_dates(self) -> None:
        """Unequal instrument histories & staggered realization dates still enforce global date-grouped purge & embargo."""
        id_a = UUID("00000000-0000-0000-0000-000000000501")
        id_b = UUID("00000000-0000-0000-0000-000000000502")
        id_c = UUID("00000000-0000-0000-0000-000000000503")
        days = _trading_days(date(2025, 1, 1), 125)

        # Construct unequal/staggered trading calendars:
        # - id_a trades all days[0:110]
        # - id_b has trading halts/holidays missing days[25..34] inside the horizon, pushing its realization_date LATER!
        # - id_c lists later, only present from days[35:110] (so some dates have 2 stocks, later dates have 3!)
        days_b = days[:25] + days[35:]
        bars = (
            _make_series(id_a, days, start_price=Decimal("100"))
            + _make_series(id_b, days_b, start_price=Decimal("200"))
            + _make_series(id_c, days[35:], start_price=Decimal("300"))
        )

        builder = _builder()
        panel = builder.build_panel_dataset(
            features=_default_features(),
            target=_default_target(horizon=20),
            bars=bars,
            instrument_ids=[id_a, id_b, id_c],
        )

        splitter = DatasetSplitter()
        cfg = SplitConfig(
            train_fraction=0.40,
            val_fraction=0.35,
            test_fraction=0.25,
            purge_overlap=True,
            embargo_bars=2,
        )
        res = splitter.split_panel(panel, cfg)

        # Every retained observation date keeps ALL instruments observed on that date together
        for part_rows in (res.train_rows, res.val_rows, res.test_rows):
            by_d: dict[date, list[DatasetRow]] = {}
            for r in part_rows:
                by_d.setdefault(r.observation_date, []).append(r)
            for d_val, group in by_d.items():
                assert len(group) == len(panel.rows_for_date(d_val))

        train_dates = {r.observation_date for r in res.train_rows}
        val_dates = {r.observation_date for r in res.val_rows}
        test_dates = {r.observation_date for r in res.test_rows}
        assert train_dates.isdisjoint(val_dates)
        assert val_dates.isdisjoint(test_dates)

        # Global max realization_date across ALL instruments (pushed later by id_b's missing days[25..34])
        max_train_real = max(r.realization_date for r in res.train_rows)
        assert min(val_dates) >= max_train_real
        max_prior_real = max(max_train_real, max(r.realization_date for r in res.val_rows))
        assert min(test_dates) >= max_prior_real

        # Verify embargo_bars=2 counts distinct trading dates across unequal constituent counts
        unique_dates = panel.unique_observation_dates
        train_d_count = int(len(unique_dates) * cfg.train_fraction)
        raw_val_dates = list(
            unique_dates[train_d_count : train_d_count + int(len(unique_dates) * cfg.val_fraction)]
        )
        surviving_after_purge = [d for d in raw_val_dates if d >= max_train_real]
        expected_embargoed_dates = surviving_after_purge[:2]
        expected_val_embargoed_rows = sum(
            len(panel.rows_for_date(d)) for d in expected_embargoed_dates
        )
        assert res.val_rows_embargoed == expected_val_embargoed_rows
        assert min(val_dates) > max(expected_embargoed_dates)

        # Same cross-instrument unequal-history guarantee holds in WalkForwardSplitter.split_panel
        wf = WalkForwardSplitter().split_panel(
            panel,
            WalkForwardConfig(
                window_mode="expanding",
                train_window_size=25,
                val_window_size=30,
                test_window_size=30,
                step_size=10,
                purge_overlap=True,
                embargo_bars=2,
                min_train_samples=20,
            ),
        )
        assert wf.folds_generated >= 1
        for fold in wf.folds:
            f_max_train = max(r.realization_date for r in fold.train_rows)
            f_max_prior = max(f_max_train, max(r.realization_date for r in fold.val_rows))
            assert min(r.observation_date for r in fold.val_rows) >= f_max_train
            assert min(r.observation_date for r in fold.test_rows) >= f_max_prior

    def test_historical_universe_staggered_entries_exits_and_reentry(self) -> None:
        """Staggered entry, exit, re-entry, and bitemporal cutoff enforce strict date-level membership."""
        id_a = UUID(
            "00000000-0000-0000-0000-000000000601"
        )  # enters days[0], exits days[30], re-enters days[60]
        id_b = UUID("00000000-0000-0000-0000-000000000602")  # enters days[20], exits days[75]
        id_c = UUID(
            "00000000-0000-0000-0000-000000000603"
        )  # enters days[0], exits days[40], corrected to days[35]

        days = _trading_days(date(2025, 1, 1), 110)
        t0 = datetime(2025, 1, 1, 9, 0, tzinfo=UTC)
        t_corr = datetime(2025, 8, 1, 9, 0, tzinfo=UTC)

        idx_repo = _InMemoryIndexConstituentRepo()
        # A period 1 and period 2 (re-entry)
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_a,
                effective_from=days[0],
                effective_to=days[30],
                source="NSE",
                recorded_at=t0,
            )
        )
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_a,
                effective_from=days[60],
                effective_to=None,
                source="NSE",
                recorded_at=t0,
            )
        )
        # B single middle spell
        idx_repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_b,
                effective_from=days[20],
                effective_to=days[75],
                source="NSE",
                recorded_at=t0,
            )
        )
        # C initial spell superseded later by correction
        c_prior = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=id_c,
            effective_from=days[0],
            effective_to=days[40],
            source="NSE",
            recorded_at=t0,
        )
        idx_repo.add(c_prior)
        idx_repo.supersede_and_add(
            c_prior.constituent_id,
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=id_c,
                effective_from=days[0],
                effective_to=days[35],
                source="NSE Correction",
                recorded_at=t_corr,
            ),
            t_corr,
        )

        bars = _make_series(id_a, days) + _make_series(id_b, days) + _make_series(id_c, days)
        builder = _builder(idx_repo)
        features = _default_features()
        target = _default_target(horizon=20)

        panel_t0 = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars,
            universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t0),
        )
        a_dates = {r.observation_date for r in panel_t0.rows_for_instrument(id_a)}
        b_dates = {r.observation_date for r in panel_t0.rows_for_instrument(id_b)}
        c_dates_t0 = {r.observation_date for r in panel_t0.rows_for_instrument(id_c)}

        # A: active before days[30], completely excluded during exit gap [days[30], days[60]), present again from days[60]!
        assert any(d < days[30] for d in a_dates)
        assert not any(days[30] <= d < days[60] for d in a_dates)
        assert days[60] in a_dates and max(a_dates) == days[89]

        # B: strictly inside [days[20], days[75))
        assert min(b_dates) == days[20]
        assert max(b_dates) == days[74]

        # C at t0 extends through days[39]; at t_corr stops before days[35]
        assert max(c_dates_t0) == days[39]
        panel_corr = builder.build_panel_dataset(
            features=features,
            target=target,
            bars=bars,
            universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=t_corr),
        )
        c_dates_corr = {r.observation_date for r in panel_corr.rows_for_instrument(id_c)}
        assert max(c_dates_corr) == days[34]
