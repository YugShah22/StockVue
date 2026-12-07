"""Prespecified normalized technical features for verified daily research."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from uuid import UUID

from app.domain.entities.market_bar import MarketBar
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.historical_readiness import EconomicHistory, valid_bar


@dataclass(frozen=True)
class TechnicalFeature:
    family: str
    window: int
    description: str

    @property
    def name(self) -> str:
        return f"{self.family}_window_{self.window}"

    @property
    def definition(self) -> FeatureDefinition:
        parameters = {"window": self.window}
        if self.family.startswith("bollinger_"):
            parameters["k"] = 2
        if self.family in ("rsi", "atr_pct"):
            parameters["input_bars"] = INPUT_BARS
        return FeatureDefinition(
            self.family, FeatureCategory.TECHNICAL, self.description, parameters
        )


INPUT_BARS = 61
TECHNICAL = (
    *(
        TechnicalFeature("return", n, "Close / close n sessions earlier minus one")
        for n in (1, 5, 10, 20, 60)
    ),
    *(
        TechnicalFeature("price_to_sma", n, "Close / trailing mean close minus one")
        for n in (10, 20, 60)
    ),
    TechnicalFeature("rsi", 14, "Wilder RSI seeded and smoothed within 61 closes"),
    *(
        TechnicalFeature("volatility", n, "Population standard deviation of daily returns")
        for n in (10, 20, 60)
    ),
    TechnicalFeature("atr_pct", 14, "Wilder ATR within 61 bars / current close"),
    TechnicalFeature("bollinger_pct_b", 20, "Band position, midpoint for flat closes"),
    TechnicalFeature("bollinger_bandwidth", 20, "(Upper minus lower band) / middle band"),
    *(
        TechnicalFeature("drawdown", n, "Close / maximum trailing close minus one")
        for n in (20, 60)
    ),
)


def session_window(
    days: Sequence[date],
    index: int,
    length: int,
    confirmed: frozenset[date],
    bars: Mapping[date, MarketBar],
    history: EconomicHistory | None,
) -> tuple[tuple[MarketBar, ...], str | None]:
    if index + 1 < length:
        return (), "warm_up"
    dates = days[index + 1 - length : index + 1]
    if history and any(not history.contains(day) for day in dates):
        return (), "warm_up"
    if any(day not in confirmed or day not in bars for day in dates):
        return (), "missing_or_excluded_session"
    return tuple(bars[day] for day in dates), None


class AdvancedFeatureEngine:
    def __init__(self) -> None:
        self._engine = FeatureEngine(create_cross_sectional_feature_registry())

    def _value(
        self, definition: FeatureDefinition, context: FeatureCalculationContext
    ) -> Decimal | None:
        value = self._engine.calculate(definition, context)
        return value.value if value else None

    def calculate(
        self, instrument_id: UUID, observation_date: date, bars: tuple[MarketBar, ...]
    ) -> tuple[Decimal | None, ...]:
        """Calculate on a complete window obtained through session_window."""
        if len(bars) != INPUT_BARS:
            raise ValueError("Advanced features require 61 verified sessions")
        if any(
            b.instrument_id != instrument_id
            or b.price_basis != PriceBasis.SPLIT_ADJUSTED
            or not valid_bar(b)
            for b in bars
        ):
            raise ValueError("Invalid instrument or OHLCV price basis")
        dates = tuple(b.timestamp.date() for b in bars)
        if dates != tuple(sorted(set(dates))) or dates[-1] != observation_date:
            raise ValueError("Feature window dates must ascend and end on observation date")
        context = FeatureCalculationContext(instrument_id, observation_date, bars)
        result: list[Decimal | None] = []
        for feature in TECHNICAL:
            definition = feature.definition
            if feature.family == "bollinger_bandwidth":
                middle, upper, lower = (
                    self._value(
                        replace(
                            definition,
                            name="bollinger_bands",
                            parameters={**definition.parameters, "band": band},
                        ),
                        context,
                    )
                    for band in ("middle", "upper", "lower")
                )
                value = (
                    (upper - lower) / middle
                    if middle and upper is not None and lower is not None
                    else None
                )
            elif feature.family == "drawdown":
                peak = max(bar.close for bar in bars[-feature.window :])
                value = bars[-1].close / peak - 1 if peak else None
            else:
                value = self._value(definition, context)
            result.append(value)
        return tuple(result)


MIN_RANK_BREADTH = 3


def cohort_percentiles(values: Mapping[UUID, Decimal]) -> dict[UUID, Decimal]:
    """Average tied zero-based ranks divided by n-1. Missing peers are absent."""
    n = len(values)
    if n < MIN_RANK_BREADTH:
        return {}
    return {
        instrument_id: Decimal(
            sum(2 if other < value else 1 if other == value else 0 for other in values.values()) - 1
        )
        / (2 * (n - 1))
        for instrument_id, value in values.items()
    }
