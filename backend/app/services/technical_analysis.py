"""Observed technical and volume analysis on verified, closed daily sessions."""

from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.domain.entities.market_bar import MarketBar
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.historical_readiness import IST, valid_bar

Trend = Literal["bullish", "bearish", "sideways", "insufficient_data"]
MAX_BARS = 121
ENGINE = FeatureEngine(create_cross_sectional_feature_registry())


class VolumeAnalysis(BaseModel):
    status: Literal["available", "unavailable"] = "unavailable"
    reason: str | None = "Verified comparable traded-share volume is unavailable"
    prior_20_average_shares: Decimal | None = None
    relative_volume: Decimal | None = None
    trend: Literal["rising", "falling", "flat"] | None = None
    unusual: Literal["high", "low", "normal"] | None = None
    price_confirmation: (
        Literal["up_on_high_volume", "down_on_high_volume", "unconfirmed"] | None
    ) = None


class RelativePerformance(BaseModel):
    status: Literal["available", "unavailable"] = "unavailable"
    benchmark: str | None = None
    excess_return_pct_points: Decimal | None = None
    reason: str | None = "Aligned 20-session benchmark data unavailable"


class TechnicalReport(BaseModel):
    symbol: str
    status: Literal["available", "unavailable"] = "unavailable"
    observation_date: date | None = None
    expected_session: date | None = None
    last_updated_at: datetime | None = None
    source_observed_at: datetime | None = None
    source_url: str | None = None
    calendar_source: str | None = None
    price_basis: PriceBasis | None = None
    bars_used: int = 0
    stale: bool = True
    trend: Trend = "insufficient_data"
    indicators: dict[str, Decimal | None] = Field(default_factory=dict)
    evidence: list[str] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    volume: VolumeAnalysis = Field(default_factory=VolumeAnalysis)
    market_relative: RelativePerformance = Field(default_factory=RelativePerformance)
    sector_relative: RelativePerformance = Field(default_factory=RelativePerformance)
    return_20_start: date | None = None


def contiguous_bars(
    bars: Sequence[MarketBar],
    sessions: Sequence[date],
    cutoff: datetime,
    instrument_id: UUID,
    basis: PriceBasis,
    exclusions: set[date],
    start: date,
) -> list[MarketBar]:
    if basis == PriceBasis.UNKNOWN:
        return []
    by_date: dict[date, list[MarketBar]] = {}
    closed_before = cutoff.astimezone(IST).date()
    for bar in bars:
        day = bar.timestamp.astimezone(IST).date()
        if day < closed_before and bar.timestamp <= cutoff:
            by_date.setdefault(day, []).append(bar)
    suffix: list[MarketBar] = []
    for day in reversed(sessions):
        if not start <= day < closed_before:
            continue
        candidates = by_date.get(day, [])
        valid = (
            day not in exclusions
            and len(candidates) == 1
            and candidates[0].instrument_id == instrument_id
            and candidates[0].price_basis == basis
            and valid_bar(candidates[0])
        )
        if valid:
            suffix.append(candidates[0])
            if len(suffix) == MAX_BARS:
                break
        elif suffix:
            break
    return list(reversed(suffix))


def ema(values: Sequence[Decimal], period: int) -> list[Decimal]:
    if len(values) < period:
        return []
    result = [sum(values[:period], Decimal(0)) / period]
    alpha = Decimal(2) / (period + 1)
    for value in values[period:]:
        result.append(result[-1] + alpha * (value - result[-1]))
    return result


def volume_analysis(bars: Sequence[MarketBar], shares_since: date | None) -> VolumeAnalysis:
    if (
        shares_since is None
        or len(bars) < 25
        or bars[-25].timestamp.astimezone(IST).date() < shares_since
    ):
        return VolumeAnalysis()
    values = [bar.volume for bar in bars[-25:]]
    if any(value <= 0 or value != value.to_integral_value() for value in values):
        return VolumeAnalysis(reason="Volume contains zero or nonintegral traded-share counts")
    average = sum(values[-21:-1], Decimal(0)) / 20
    relative = values[-1] / average
    recent = sum(values[-5:], Decimal(0)) / 5
    prior = sum(values[:20], Decimal(0)) / 20
    high = relative >= Decimal("1.5")
    return VolumeAnalysis(
        status="available",
        reason=None,
        prior_20_average_shares=average,
        relative_volume=relative,
        trend="rising" if recent > prior else "falling" if recent < prior else "flat",
        unusual="high" if high else "low" if relative <= Decimal("0.5") else "normal",
        price_confirmation=(
            "up_on_high_volume"
            if high and bars[-1].close > bars[-2].close
            else "down_on_high_volume"
            if high and bars[-1].close < bars[-2].close
            else "unconfirmed"
        ),
    )


def calculate(
    symbol: str, bars: Sequence[MarketBar], shares_since: date | None = None
) -> TechnicalReport:
    if not bars:
        return TechnicalReport(symbol=symbol, missing_data=["Verified daily bars"])
    last = bars[-1]
    end = last.timestamp.astimezone(IST).date()
    context = FeatureCalculationContext(last.instrument_id, end, bars)

    def feature(name: str, window: int, **params: str | int) -> Decimal | None:
        value = ENGINE.calculate(
            FeatureDefinition(name, FeatureCategory.TECHNICAL, name, {"window": window, **params}),
            context,
        )
        return value.value if value is not None else None

    closes = [bar.close for bar in bars]
    fast, slow = ema(closes, 12), ema(closes, 26)
    macd = [a - b for a, b in zip(fast[-len(slow) :], slow, strict=True)] if slow else []
    signal = ema(macd, 9)
    indicators: dict[str, Decimal | None] = {
        "close": last.close,
        "sma_20": feature("sma", 20),
        "sma_50": feature("sma", 50),
        "ema_12": fast[-1] if fast else None,
        "ema_26": slow[-1] if slow else None,
        "rsi_14": feature("rsi", 14),
        "macd": macd[-1] if macd else None,
        "macd_signal": signal[-1] if signal else None,
        "macd_histogram": macd[-1] - signal[-1] if signal else None,
        "atr_14": feature("atr", 14),
        "support_20": min(bar.low for bar in bars[-20:]) if len(bars) >= 20 else None,
        "resistance_20": max(bar.high for bar in bars[-20:]) if len(bars) >= 20 else None,
        "momentum_20": last.close - bars[-21].close if len(bars) >= 21 else None,
    }
    indicators.update(
        {
            f"bollinger_{band}": feature("bollinger_bands", 20, band=band)
            for band in ("lower", "middle", "upper")
        }
    )
    for family, periods in (("return", (1, 5, 20, 60)), ("volatility", (20,))):
        for period in periods:
            value = feature(family, period)
            indicators[f"{family}_{period}_pct"] = value * 100 if value is not None else None

    short, long = indicators["sma_20"], indicators["sma_50"]
    trend: Trend = "insufficient_data"
    evidence: list[str] = []
    if short is not None and long is not None:
        if last.close > short > long:
            trend, evidence = "bullish", ["Close above SMA20 and SMA20 above SMA50"]
        elif last.close < short < long:
            trend, evidence = "bearish", ["Close below SMA20 and SMA20 below SMA50"]
        else:
            trend, evidence = "sideways", ["Close, SMA20 and SMA50 are flat or mixed"]
    volume = volume_analysis(bars, shares_since)
    missing = [name for name, value in indicators.items() if value is None]
    if volume.status == "unavailable":
        missing.append("comparable_volume")
    return TechnicalReport(
        symbol=symbol,
        status="available",
        observation_date=end,
        price_basis=last.price_basis,
        bars_used=len(bars),
        trend=trend,
        indicators=indicators,
        evidence=evidence,
        missing_data=missing,
        volume=volume,
        return_20_start=bars[-21].timestamp.astimezone(IST).date() if len(bars) >= 21 else None,
    )


def relative(stock: TechnicalReport, benchmark: TechnicalReport | None) -> RelativePerformance:
    stock_return = stock.indicators.get("return_20_pct")
    if benchmark is None:
        return RelativePerformance()
    bench_return = benchmark.indicators.get("return_20_pct")
    if (
        stock_return is None
        or bench_return is None
        or stock.stale
        or benchmark.stale
        or stock.observation_date != benchmark.observation_date
        or stock.return_20_start != benchmark.return_20_start
    ):
        return RelativePerformance(benchmark=benchmark.symbol)
    return RelativePerformance(
        status="available",
        benchmark=benchmark.symbol,
        excess_return_pct_points=stock_return - bench_return,
        reason=None,
    )
