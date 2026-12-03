from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from app.domain.enums.price_basis import PriceBasis


@dataclass
class MarketBar:
    instrument_id: UUID
    timestamp: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    market_bar_id: UUID = field(default_factory=uuid4)
    price_basis: PriceBasis = PriceBasis.RAW

    def __post_init__(self) -> None:
        if isinstance(self.price_basis, str):
            try:
                self.price_basis = PriceBasis(self.price_basis.strip().lower())
            except ValueError:
                allowed = [b.value for b in PriceBasis]
                raise ValueError(
                    f"Invalid price_basis: {self.price_basis!r}. Must be one of: {allowed}"
                ) from None
        elif not isinstance(self.price_basis, PriceBasis):
            raise TypeError(
                f"price_basis must be a PriceBasis instance, got {type(self.price_basis).__name__}"
            )

        if self.open < 0:
            raise ValueError("Open price cannot be negative")
        if self.high < 0:
            raise ValueError("High price cannot be negative")
        if self.low < 0:
            raise ValueError("Low price cannot be negative")
        if self.close < 0:
            raise ValueError("Close price cannot be negative")
        if self.volume < 0:
            raise ValueError("Volume cannot be negative")
        if self.high < self.low:
            raise ValueError("High price cannot be lower than low price")
        if not self.low <= self.open <= self.high:
            raise ValueError("Open price must be between low and high")
        if not self.low <= self.close <= self.high:
            raise ValueError("Close price must be between low and high")
