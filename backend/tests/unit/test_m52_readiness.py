from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest

from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.index_code import IndexCode
from app.domain.enums.price_basis import PriceBasis
from app.services.prediction.historical_readiness import (
    IST,
    EconomicHistory,
    Security,
    SessionEvidence,
    assess,
)

days = tuple(date(2020, 1, 1) + timedelta(days=i) for i in range(65))
calendar = SessionEvidence(days[0], days[-1], days, frozenset(days), "synthetic")


def sample(scale: int = 1) -> Security:
    key = uuid4()
    bars = []
    for i, d in enumerate(days):
        p = Decimal((100 + i) * scale)
        bars.append(
            MarketBar(
                key,
                datetime.combine(d, time(), IST),
                p,
                p,
                p,
                p,
                Decimal(1),
                price_basis=PriceBasis.SPLIT_ADJUSTED,
            )
        )
    member = IndexConstituent(
        IndexCode.NIFTY_50,
        key,
        days[0],
        "synthetic",
        bars[0].timestamp,
        source_reference="synthetic",
    )
    return Security(key, "synthetic", tuple(bars), (), (member,))


def test_scale_and_horizon() -> None:
    report, p = assess((sample(),), calendar, days[0], days[-1])
    _, q = assess((sample(2),), calendar, days[0], days[-1])
    assert report["status"] == "PARTIALLY_READY"
    assert p and q and p.universe is None and len(p.rows) == 25
    for a, b in zip(p.rows, q.rows, strict=True):
        assert a.feature_values == pytest.approx(b.feature_values)
        assert a.target_value == b.target_value
    assert float(p.rows[0].target_value) == pytest.approx(20 / 120)


def test_history_and_knowledge() -> None:
    s = sample()
    s = replace(
        s,
        history=EconomicHistory(days[5], days[60], "synthetic"),
        membership=(replace(s.membership[0], recorded_at=s.bars[27].timestamp),),
    )
    _, p = assess((s,), calendar, days[0], days[-1])
    assert p and p.rows[0].observation_date == days[27] and p.rows[-1].realization_date == days[59]
    _, p = assess((replace(s, membership=sample_member(s)),), calendar, days[0], days[-1])
    assert p and p.rows[0].observation_date == days[25]


def sample_member(s: Security) -> tuple[IndexConstituent, ...]:
    return (replace(s.membership[0], recorded_at=s.bars[0].timestamp),)


def test_invalid_windows() -> None:
    s = sample()
    for bars in (
        s.bars[:30] + s.bars[31:],
        s.bars + s.bars[:1],
        (replace(s.bars[0], price_basis=PriceBasis.RAW),) + s.bars[1:],
    ):
        report, p = assess((replace(s, bars=bars),), calendar, days[0], days[-1])
        assert report["status"] == "BLOCKED" and p is None
    assert (
        assess(
            (s,), replace(calendar, confirmed=calendar.confirmed - {days[30]}), days[0], days[-1]
        )[1]
        is None
    )
    with pytest.raises(ValueError):
        assess((s,), calendar, days[0], days[-1], features=("sma",))


def test_invalid_prices_and_volume() -> None:
    from app.services.prediction.historical_readiness import valid_bar

    for field, value in (("low", "0"), ("high", "99"), ("volume", "-1"), ("close", "NaN")):
        bar = sample().bars[0]
        object.__setattr__(bar, field, Decimal(value))
        assert not valid_bar(bar)


def test_complete_requires_independent_roster() -> None:
    securities = tuple(replace(sample(), isin=str(i)) for i in range(50))
    day = days[30]
    report, _ = assess(securities, calendar, day, day, action_review_reference="synthetic")
    assert report["status"] == "PARTIALLY_READY"
    report, p = assess(
        securities,
        calendar,
        day,
        day,
        action_review_reference="synthetic",
        roster_reference="synthetic",
        verified_rosters={day: frozenset(s.isin for s in securities)},
    )
    assert report["full_universe_verified"] and p and len(p.rows) == 50
    assert report["status"] == "PARTIALLY_READY"
    assert report["development_dates"] == 1 and report["holdout_dates"] == 0


def test_verified_bootstrap_grid() -> None:
    from app.domain.prediction.research import DateBlockBootstrapConfig
    from app.services.prediction.research_comparison import date_grid
    from app.services.prediction.research_uncertainty import paired_uncertainty

    # Friday closure, Saturday special session, then a normal trading week.
    grid = tuple(date(2024, 3, n) for n in (7, 9, 11, 12, 13, 14, 15))
    evidence = SessionEvidence(grid[0], grid[-1], grid, frozenset(grid), "synthetic")
    config = DateBlockBootstrapConfig(sessions=evidence)
    for dates, expected in ((grid, "estimated"), (grid[:1] + grid[2:], "discontinuous_dates")):
        interval = paired_uncertainty([], [], dict.fromkeys(dates, 0.1), dates, 1, config)
        assert interval.rank_ic_difference.status == expected
    with pytest.raises(ValueError):
        DateBlockBootstrapConfig(
            sessions=replace(evidence, confirmed=evidence.confirmed - {grid[1]})
        )
    _, p = assess((sample(),), calendar, days[30], days[30])
    assert p and date_grid(p, days) == (days[30:51], 20)
    with pytest.raises(ValueError):
        date_grid(p, days[:50])
