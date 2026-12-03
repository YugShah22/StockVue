from app.domain.features.feature_calculator import FeatureCalculator


class FeatureCalculatorRegistry:
    def __init__(self) -> None:
        self._calculators: dict[str, FeatureCalculator] = {}

    def register(self, calculator: FeatureCalculator) -> None:
        if not isinstance(calculator, FeatureCalculator):
            raise TypeError(
                f"calculator must be a FeatureCalculator instance, got {type(calculator).__name__}"
            )

        name = calculator.feature_name.strip().lower()
        if not name:
            raise ValueError("Calculator feature_name cannot be empty")

        if name in self._calculators:
            raise ValueError(f"Calculator already registered for feature family: '{name}'")

        self._calculators[name] = calculator

    def get(self, feature_name: str) -> FeatureCalculator:
        if not isinstance(feature_name, str):
            raise TypeError(f"feature_name must be a string, got {type(feature_name).__name__}")

        key = feature_name.strip().lower()
        if not key:
            raise ValueError("Feature name cannot be empty")

        if key not in self._calculators:
            raise KeyError(f"No calculator registered for feature family: '{key}'")

        return self._calculators[key]

    def __contains__(self, feature_name: str) -> bool:
        if not isinstance(feature_name, str):
            return False
        return feature_name.strip().lower() in self._calculators

    def __len__(self) -> int:
        return len(self._calculators)


def create_default_feature_registry(
    include_normalized: bool = False,
) -> FeatureCalculatorRegistry:
    from app.domain.features.calculators.atr_calculator import ATRCalculator
    from app.domain.features.calculators.bollinger_bands_calculator import BollingerBandsCalculator
    from app.domain.features.calculators.return_calculator import ReturnCalculator
    from app.domain.features.calculators.rsi_calculator import RSICalculator
    from app.domain.features.calculators.sma_calculator import SMACalculator

    registry = FeatureCalculatorRegistry()
    registry.register(ReturnCalculator())
    registry.register(SMACalculator())
    registry.register(RSICalculator())
    registry.register(ATRCalculator())
    registry.register(BollingerBandsCalculator())

    if include_normalized:
        from app.domain.features.calculators.atr_pct_calculator import ATRPctCalculator
        from app.domain.features.calculators.bollinger_pct_b_calculator import (
            BollingerPercentBCalculator,
        )
        from app.domain.features.calculators.price_to_sma_calculator import (
            PriceToSMARatioCalculator,
        )
        from app.domain.features.calculators.volatility_calculator import (
            VolatilityCalculator,
        )

        registry.register(PriceToSMARatioCalculator())
        registry.register(ATRPctCalculator())
        registry.register(BollingerPercentBCalculator())
        registry.register(VolatilityCalculator())

    return registry


def create_cross_sectional_feature_registry() -> FeatureCalculatorRegistry:
    """Return a registry containing both base and scale-invariant technical calculators."""
    return create_default_feature_registry(include_normalized=True)
