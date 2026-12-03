"""Scale-invariant Bollinger %B calculator."""

from decimal import Decimal
from typing import Final

from app.domain.features.calculators.bollinger_bands_calculator import (
    BollingerBandsCalculator,
)
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_calculator import FeatureCalculator
from app.domain.features.feature_definition import FeatureDefinition


class BollingerPercentBCalculator(FeatureCalculator):
    """Calculates Bollinger %B dimensionless band position.

    Formula:
        bollinger_pct_b = (latest_close - lower_band) / (upper_band - lower_band)

    When upper_band == lower_band (zero price dispersion), returns Decimal("0.5").
    """

    FEATURE_NAME: Final[str] = "bollinger_pct_b"
    DEFAULT_WINDOW: Final[int] = 20

    def __init__(self) -> None:
        self._bb = BollingerBandsCalculator()

    @property
    def feature_name(self) -> str:
        return self.FEATURE_NAME

    def calculate(
        self,
        definition: FeatureDefinition,
        context: FeatureCalculationContext,
    ) -> Decimal | None:
        base_params = {k: v for k, v in definition.parameters.items() if k != "band"}
        upper_defn = FeatureDefinition(
            name="bollinger_bands",
            category=definition.category,
            description=definition.description,
            parameters={**base_params, "band": "upper"},
        )
        lower_defn = FeatureDefinition(
            name="bollinger_bands",
            category=definition.category,
            description=definition.description,
            parameters={**base_params, "band": "lower"},
        )

        upper = self._bb.calculate(upper_defn, context)
        lower = self._bb.calculate(lower_defn, context)
        if upper is None or lower is None:
            return None

        bandwidth = upper - lower
        if bandwidth == Decimal(0):
            return Decimal("0.5")

        sorted_bars = sorted(context.market_bars, key=lambda b: b.timestamp)
        latest_close = sorted_bars[-1].close
        return (latest_close - lower) / bandwidth

