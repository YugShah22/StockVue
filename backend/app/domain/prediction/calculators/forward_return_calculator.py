from collections.abc import Sequence
from datetime import date
from decimal import Decimal
from uuid import UUID

from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.price_basis import PriceBasis
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.target_value import TargetValue
from app.domain.services.adjusted_price_service import AdjustedPriceService


class ForwardReturnCalculator:
    """Calculates the split-adjusted h-bar forward price return for an observation date.

    Formula::

        R(t, t+h) = P_adj(t+h) / P_adj(t) - 1

    where:
    - ``P_adj(t)`` and ``P_adj(t+h)`` are split-adjusted to the share basis at
      ``realization_date`` (``t+h``) via :class:`AdjustedPriceService`.
    - Stock splits with ``execution_date <= realization_date`` are handled so
      split/bonus events never generate artificial losses or gains.
    - Dividends are **strictly ignored** (preserving the distinction between
      price return and total return).

    Rules / contract
    ----------------
    1. Input bars are filtered by ``instrument_id`` *before* any sorting,
       observation-date matching, duplicate checking, or horizon counting.
    2. Filtered bars are sorted chronologically (ascending timestamp).
    3. Observation-bar resolution uses ``bar.timestamp.date()``.
    4. Duplicate bars mapping to ``observation_date`` raise ``ValueError``.
    5. Returns ``None`` when the observation bar is missing, future history is
       insufficient, or the observation close is non-positive.
    6. Never accesses repositories, databases, or external services.
    7. Pure ``Decimal`` arithmetic throughout; no float conversion.
    """

    def __init__(self, corporate_actions: Sequence[CorporateAction] = ()) -> None:
        self._corporate_actions = tuple(corporate_actions)

    @property
    def corporate_actions(self) -> tuple[CorporateAction, ...]:
        return self._corporate_actions

    def calculate(
        self,
        definition: TargetDefinition,
        instrument_id: UUID,
        bars: Sequence[MarketBar],
        observation_date: date,
        corporate_actions: Sequence[CorporateAction] | None = None,
    ) -> TargetValue | None:
        """Calculate the split-adjusted forward price return target value."""
        # 1. Restrict calculation strictly to the requested instrument FIRST
        instrument_bars = [b for b in bars if b.instrument_id == instrument_id]

        # 2. Sort chronologically ascending without mutating caller's sequence
        sorted_bars = sorted(instrument_bars, key=lambda b: b.timestamp)

        # 3. Locate bars matching the observation date
        obs_bars: list[tuple[int, MarketBar]] = [
            (idx, bar) for idx, bar in enumerate(sorted_bars) if _bar_date(bar) == observation_date
        ]

        # 4. Reject ambiguous duplicates for the requested instrument
        if len(obs_bars) > 1:
            raise ValueError(
                f"ForwardReturnCalculator: {len(obs_bars)} bars found for "
                f"observation_date {observation_date} (instrument {instrument_id}); "
                f"expected exactly 1. Deduplicate the input before calling calculate()."
            )

        # 5. Missing observation bar for this instrument -> None
        if not obs_bars:
            return None

        obs_idx, obs_bar = obs_bars[0]
        if obs_bar.close <= Decimal(0):
            return None

        # 6. Check sufficient future bars (counted strictly within this instrument)
        h = definition.horizon_bars
        future_idx = obs_idx + h
        if future_idx >= len(sorted_bars):
            return None

        future_bar = sorted_bars[future_idx]
        realization_date = _bar_date(future_bar)

        # 7. Sanity guard: future bar must be strictly after the observation bar
        if realization_date <= observation_date:
            return None

        # 8. Fail closed on unknown provenance anywhere in [obs_idx, future_idx]
        if any(b.price_basis == PriceBasis.UNKNOWN for b in sorted_bars[obs_idx : future_idx + 1]):
            raise ValueError(
                f"ForwardReturnCalculator: instrument {instrument_id} contains MarketBar rows "
                "with 'unknown' price_basis provenance in the target window. "
                "Re-ingest bars or explicitly classify provenance before prediction."
            )

        # 9. Adjust endpoints (and enforce basis compatibility) via AdjustedPriceService
        actions_to_use = (
            corporate_actions if corporate_actions is not None else self._corporate_actions
        )
        split_actions = [
            a
            for a in actions_to_use
            if a.instrument_id == instrument_id
            and a.action_type == CorporateActionType.SPLIT
            and a.execution_date <= realization_date
        ]

        adj_endpoints = AdjustedPriceService.adjust(
            [obs_bar, future_bar],
            split_actions,
            as_of_date=realization_date,
        )
        adj_obs = next((b for b in adj_endpoints if _bar_date(b) == observation_date), None)
        adj_future = next((b for b in adj_endpoints if _bar_date(b) == realization_date), None)
        if adj_obs is None or adj_future is None or adj_obs.close <= Decimal(0):
            return None

        forward_return = (adj_future.close / adj_obs.close) - Decimal(1)

        return TargetValue(
            target=definition,
            instrument_id=instrument_id,
            observation_date=observation_date,
            value=forward_return,
            realization_date=realization_date,
        )


def _bar_date(bar: MarketBar) -> date:
    """Return the calendar market date for a bar's timestamp.

    Uses ``bar.timestamp.date()`` directly, preserving the bar's native
    market date without artificial conversion to UTC.
    """
    return bar.timestamp.date()
