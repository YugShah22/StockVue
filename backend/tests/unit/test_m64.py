from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from scripts import refresh_technical

from app.api.fundamentals import load_roster
from app.core.config import settings
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.price_basis import PriceBasis
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.infrastructure.providers.technical_snapshots import (
    InputManifest,
    read_snapshot,
    stock_path,
    write_snapshot,
)
from app.main import create_app
from app.services.technical_analysis import TechnicalReport, calculate, contiguous_bars, relative

START = date(2024, 1, 1)
DAYS = [START + timedelta(days=i) for i in range(80)]
UID = UUID(int=1)
CUTOFF = datetime(2024, 4, 1, tzinfo=UTC)
RAW = PriceBasis.RAW


def bars(slope: int = 1) -> list[MarketBar]:
    return [
        MarketBar(
            UID,
            datetime.combine(day, datetime.min.time(), UTC),
            Decimal(100 + slope * i),
            Decimal(101 + slope * i),
            Decimal(99 + slope * i),
            Decimal(100 + slope * i),
            Decimal(200 if i == 79 else 100),
            price_basis=RAW,
        )
        for i, day in enumerate(DAYS)
    ]


@pytest.mark.parametrize(("slope", "trend"), [(1, "bullish"), (-1, "bearish"), (0, "sideways")])
def test_indicators_and_trend(slope: int, trend: str) -> None:
    report = calculate("TEST", bars(slope), START)
    last = Decimal(100 + 79 * slope)
    assert report.trend == trend
    assert report.indicators["sma_20"] == last - Decimal("9.5") * slope
    assert report.indicators["ema_12"] == last - Decimal("5.5") * slope
    assert report.indicators["macd"] == 7 * slope
    assert report.indicators["macd_signal"] == 7 * slope
    assert report.indicators["macd_histogram"] == 0
    assert report.indicators["atr_14"] == 2
    assert report.indicators["bollinger_middle"] == report.indicators["sma_20"]
    assert report.indicators["momentum_20"] == 20 * slope
    assert report.indicators["resistance_20"] == max(bar.high for bar in bars(slope)[-20:])
    assert report.indicators["support_20"] == min(bar.low for bar in bars(slope)[-20:])
    assert report.volume.prior_20_average_shares == 100
    assert report.volume.relative_volume == 2
    assert report.volume.trend == "rising"
    assert report.volume.unusual == "high"
    assert (
        report.volume.price_confirmation
        == {
            1: "up_on_high_volume",
            -1: "down_on_high_volume",
            0: "unconfirmed",
        }[slope]
    )
    if slope == 0:
        assert report.indicators["volatility_20_pct"] == 0


def test_no_future_bars_and_no_bridge_over_missing_duplicate_or_unsafe_sessions() -> None:
    cutoff = datetime.combine(DAYS[75], datetime.min.time(), UTC)
    original = bars()
    selected = contiguous_bars(original, DAYS, cutoff, UID, RAW, set(), START)
    assert selected == original[:75]
    assert selected == contiguous_bars(original[:75], DAYS, cutoff, UID, RAW, set(), START)
    for rows, excluded in (
        (original[:70] + original[71:], set()),
        (original + [original[70]], set()),
        (
            original[:70] + [replace(original[70], price_basis=PriceBasis.UNKNOWN)] + original[71:],
            set(),
        ),
        (original, {DAYS[70]}),
    ):
        verified = contiguous_bars(rows, DAYS, cutoff, UID, RAW, excluded, START)
        assert verified == original[71:75]
        assert calculate("TEST", verified, START).trend == "insufficient_data"


def test_volume_requires_comparable_shares_and_relative_returns_align() -> None:
    series = bars()
    assert calculate("TEST", series).volume.status == "unavailable"
    assert calculate("TEST", series, DAYS[56]).volume.status == "unavailable"
    invalid = [*series[:-1], replace(series[-1], volume=Decimal("10.5"))]
    assert calculate("TEST", invalid, START).volume.status == "unavailable"
    stock = calculate("TEST", series).model_copy(update={"stale": False})
    bench = calculate("INDEX", bars(0)).model_copy(update={"stale": False})
    difference = relative(stock, bench)
    assert difference.excess_return_pct_points == (Decimal(179) / 159 - 1) * 100
    assert relative(stock, calculate("INDEX", bars()[:-1])).status == "unavailable"
    bench.return_20_start = DAYS[56]
    assert relative(stock, bench).status == "unavailable"


def test_batch_api_and_refresh_failure_preserve_cached_report(tmp_path: Path, monkeypatch) -> None:
    roster = Roster.model_validate(
        {
            "as_of": START,
            "source_url": "https://example.org/roster",
            "members": [
                {
                    "symbol": f"TEST{i}",
                    "isin": f"IN{i:010}",
                    "name": f"Test {i}",
                    "sector": "unknown",
                }
                for i in range(50)
            ],
        }
    )
    first, second = roster.members[:2]
    first_path = stock_path(tmp_path, first.symbol, first.isin)
    cached = calculate(first.symbol, bars())
    write_snapshot(first_path, cached)
    attempted = []

    def refresh_member(member: Member) -> None:
        attempted.append(member.symbol)
        if member == first:
            raise OSError

    assert refresh_technical.refresh_members(roster, refresh_member) == 1
    assert len(attempted) == 50

    manifest = InputManifest.model_validate(
        {
            "sessions": DAYS,
            "calendar_verified_at": CUTOFF,
            "calendar_source": "https://example.org/calendar",
            "stocks": {
                member.isin: {
                    "symbol": member.symbol,
                    "source_url": "https://example.org/series",
                    "verified_at": CUTOFF,
                    "start": START,
                    "through": DAYS[-1],
                    "price_basis": "raw",
                }
                for member in (first, second)
            },
        }
    )

    def analyze_series(spec, *_args, **_kwargs):
        if spec.symbol == first.symbol:
            raise OSError
        return calculate(spec.symbol, bars())

    monkeypatch.setattr(refresh_technical, "analyze_series", analyze_series)
    assert refresh_technical.refresh_all(roster, manifest, tmp_path, CUTOFF) == 49
    assert read_snapshot(first_path, TechnicalReport) == cached
    assert read_snapshot(stock_path(tmp_path, second.symbol, second.isin), TechnicalReport)
    monkeypatch.setattr(settings, "TECHNICAL_CACHE", str(tmp_path))
    app = create_app()
    app.dependency_overrides[load_roster] = lambda: roster
    with TestClient(app) as client:
        batch = client.get("/api/v1/technical/nifty50")
        assert batch.status_code == 200
        assert len(batch.json()["stocks"]) == 50
        assert client.get("/api/v1/technical/stocks/test0").json() == batch.json()["stocks"][0]
        assert batch.json()["stocks"][2]["status"] == "unavailable"
        assert client.get("/api/v1/technical/stocks/absent").status_code == 404
        market = client.get("/api/v1/technical/market")
        assert market.status_code == 200
        assert market.json()["india_vix"]["status"] == "unavailable"
