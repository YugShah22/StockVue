"""Scale-invariant Price-to-SMA ratio calculator for cross-sectional modeling."""

from decimal import Decimal
from typing import Final

from app.domain.features.calculators.sma_calculator import SMACalculator
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_calculator import FeatureCalculator
from app.domain.features.feature_definition import FeatureDefinition


class PriceToSMARatioCalculator(FeatureCalculator):
    """Calculates fractional price deviation relative to n-period SMA.

    Formula:
        price_to_sma = (latest_close / sma(window)) - 1
    """

    FEATURE_NAME: Final[str] = "price_to_sma"
    DEFAULT_WINDOW: Final[int] = 20

    def __init__(self) -> None:
        self._sma = SMACalculator()

    @property
    def feature_name(self) -> str:
        return self.FEATURE_NAME

    def calculate(
        self,
        definition: FeatureDefinition,
        context: FeatureCalculationContext,
    ) -> Decimal | None:
        sma_value = self._sma.calculate(definition, context)
        if sma_value is None or sma_value <= Decimal(0):
            return None

        sorted_bars = sorted(context.market_bars, key=lambda b: b.timestamp)
        latest_close = sorted_bars[-1].close
        return (latest_close / sma_value) - Decimal(1)

