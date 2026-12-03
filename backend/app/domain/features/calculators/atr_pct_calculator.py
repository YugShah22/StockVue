"""Scale-invariant normalized ATR (% of close) calculator."""

from decimal import Decimal
from typing import Final

from app.domain.features.calculators.atr_calculator import ATRCalculator
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_calculator import FeatureCalculator
from app.domain.features.feature_definition import FeatureDefinition


class ATRPctCalculator(FeatureCalculator):
    """Calculates Average True Range expressed as a fraction of latest close price.

    Formula:
        atr_pct = atr(window) / latest_close
    """

    FEATURE_NAME: Final[str] = "atr_pct"
    DEFAULT_WINDOW: Final[int] = 14

    def __init__(self) -> None:
        self._atr = ATRCalculator()

    @property
    def feature_name(self) -> str:
        return self.FEATURE_NAME

    def calculate(
        self,
        definition: FeatureDefinition,
        context: FeatureCalculationContext,
    ) -> Decimal | None:
        atr_value = self._atr.calculate(definition, context)
        if atr_value is None:
            return None

        sorted_bars = sorted(context.market_bars, key=lambda b: b.timestamp)
        latest_close = sorted_bars[-1].close
        if latest_close <= Decimal(0):
            return None

        return atr_value / latest_close

