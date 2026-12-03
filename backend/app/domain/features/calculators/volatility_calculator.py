"""Scale-invariant realized return volatility calculator."""

from decimal import Decimal
from typing import Final

from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_calculator import FeatureCalculator
from app.domain.features.feature_definition import FeatureDefinition


class VolatilityCalculator(FeatureCalculator):
    """Calculates population standard deviation of trailing 1-bar price returns.

    Requires at least ``window + 1`` market bars. Returns a non-negative Decimal.
    """

    FEATURE_NAME: Final[str] = "volatility"
    DEFAULT_WINDOW: Final[int] = 20

    @property
    def feature_name(self) -> str:
        return self.FEATURE_NAME

    def calculate(
        self,
        definition: FeatureDefinition,
        context: FeatureCalculationContext,
    ) -> Decimal | None:
        window = self._extract_window(definition)
        if len(context.market_bars) < window + 1:
            return None

        sorted_bars = sorted(context.market_bars, key=lambda b: b.timestamp)
        recent = sorted_bars[-(window + 1) :]

        returns: list[Decimal] = []
        for i in range(1, len(recent)):
            prev_close = recent[i - 1].close
            if prev_close <= Decimal(0):
                return None
            returns.append((recent[i].close / prev_close) - Decimal(1))

        n_dec = Decimal(window)
        mean = sum(returns, Decimal(0)) / n_dec
        variance = sum(((r - mean) ** 2 for r in returns), Decimal(0)) / n_dec
        return variance.sqrt()

    def _extract_window(self, definition: FeatureDefinition) -> int:
        if "window" not in definition.parameters:
            return self.DEFAULT_WINDOW

        window = definition.parameters["window"]
        if not isinstance(window, int) or isinstance(window, bool):
            raise TypeError(f"Parameter 'window' must be an integer, got {type(window).__name__}")
        if window <= 0:
            raise ValueError(f"Parameter 'window' must be a positive integer, got {window}")
        return int(window)
