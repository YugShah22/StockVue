from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from scripts.run_m61 import build_matched, causal_ranks

from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.index_code import IndexCode
from app.domain.enums.price_basis import PriceBasis
from app.domain.prediction.research import SessionEvidence
from app.services.prediction.advanced_features import (
    TECHNICAL,
    AdvancedFeatureEngine,
    session_window,
)
from app.services.prediction.historical_readiness import EconomicHistory, Security
from tests.unit.test_m3_predictive_validation import _make_synthetic_linear_panel


def price_history(uid: UUID, slope: int) -> tuple[MarketBar, ...]:
    return tuple(
        MarketBar(
            uid,
            datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i),
            price,
            price,
            price,
            price,
            Decimal(0),
            price_basis=PriceBasis.SPLIT_ADJUSTED,
        )
        for i in range(61)
        for price in (Decimal(100 + i * slope),)
    )


def test_features_under_uniform_split_scaling() -> None:
    uid = uuid4()
    bars = price_history(uid, 1)
    engine = AdvancedFeatureEngine()
    day = bars[-1].timestamp.date()
    scaled = tuple(
        replace(b, open=b.open / 10, high=b.high / 10, low=b.low / 10, close=b.close / 10)
        for b in bars
    )
    output = engine.calculate(uid, day, bars)
    for expected, actual in zip(output, engine.calculate(uid, day, scaled), strict=True):
        assert actual is not None and expected is not None
        assert abs(expected - actual) < Decimal("1e-24")
    values = dict(zip((f.name for f in TECHNICAL), output, strict=True))
    assert values["return_window_60"] == Decimal(".6")
    assert values["rsi_window_14"] == 100
    assert values["atr_pct_window_14"] == Decimal(1) / 160
    assert values["price_to_sma_window_10"] == Decimal(160) / Decimal("155.5") - 1
    assert values["drawdown_window_60"] == 0
    falling = engine.calculate(uid, day, price_history(uid, -1))
    assert falling[-1] == Decimal(40) / 99 - 1
    flat = dict(zip(values, engine.calculate(uid, day, price_history(uid, 0)), strict=True))
    assert flat["rsi_window_14"] == 50
    assert flat["bollinger_pct_b_window_20"] == Decimal(".5")
    assert flat["bollinger_bandwidth_window_20"] == 0
    zero = replace(bars[-1], open=Decimal(0), low=Decimal(0), close=Decimal(0))
    with pytest.raises(ValueError, match="Invalid instrument or OHLCV"):
        engine.calculate(uid, day, (*bars[:-1], zero))


def test_window_requires_verified_sessions_and_restarts_at_restructuring() -> None:
    bars = {b.timestamp.date(): b for b in price_history(uuid4(), 1)}
    days = tuple(bars)
    assert session_window(days, 59, 61, frozenset(days), bars, None)[1] == "warm_up"
    assert session_window(days, 60, 61, frozenset(days), bars, None)[1] is None
    assert (
        session_window(days, 60, 61, frozenset(days[1:]), bars, None)[1]
        == "missing_or_excluded_session"
    )
    bounded = EconomicHistory(days[1], date(2021, 1, 1), "issuer")
    assert session_window(days, 60, 61, frozenset(days), bars, bounded)[1] == "warm_up"
    del bars[days[20]]
    assert (
        session_window(days, 60, 61, frozenset(days), bars, None)[1]
        == "missing_or_excluded_session"
    )


def test_ranks_use_only_current_eligible_peers_and_average_ties() -> None:
    peers = []
    start = date(2020, 1, 1)
    for slope, delay in ((0, 0), (0, 0), (1, 0), (-1, 61)):
        uid = uuid4()
        membership = IndexConstituent(
            IndexCode.NIFTY_50,
            uid,
            start,
            "test",
            datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=delay),
        )
        peers.append(Security(uid, str(uid), price_history(uid, slope), (), (membership,)))
    days = tuple(b.timestamp.date() for b in peers[0].bars)
    evidence = SessionEvidence(days[0], days[-1], days, frozenset(days), "test")
    by_date = causal_ranks(tuple(peers), evidence, {days[-1]})
    for column in by_date[days[-1]]:
        assert [column.get(s.instrument_id) for s in peers] == [
            Decimal(".25"),
            Decimal(".25"),
            1,
            None,
        ]
    assert causal_ranks(tuple(peers[:2]), evidence, {days[-1]})[days[-1]] == ({}, {})


def test_holdout_rows_cannot_enter_matched_feature_builder() -> None:
    panel = _make_synthetic_linear_panel()
    d = date(2023, 1, 1)
    with pytest.raises(ValueError, match="development rows only"):
        build_matched(panel, (), SessionEvidence(d, d, (d,), frozenset({d}), "test"))
