"""Development Yahoo Finance corporate actions provider adapter."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal
from uuid import UUID

import yfinance as yf

from app.core.exceptions import DataProviderError, InstrumentNotFoundError, ProviderRateLimitError
from app.domain.enums.price_basis import PriceBasis
from app.domain.providers.corporate_actions import (
    CorporateActionsProvider,
    RawCorporateActionEvent,
)
from app.domain.repositories.instrument_repository import InstrumentRepository


class YFinanceCorporateActionsProvider(CorporateActionsProvider):
    """Fetches splits and cash dividends from Yahoo Finance for development use.

    Note:
        Yahoo Finance reports historical ``dividends`` already scaled to the
        current post-split share count (verified empirically on Indian equities
        such as ``TATASTEEL.NS``). Returned dividend events are therefore tagged
        with ``PriceBasis.SPLIT_ADJUSTED`` to align with ``YFinanceMarketDataProvider``
        bars and prevent share-basis mismatch in ``TotalReturnCalculator``.
    """

    def __init__(self, instrument_repository: InstrumentRepository) -> None:
        self._instrument_repository = instrument_repository

    def _resolve_ticker(self, instrument_id: UUID) -> str:
        instrument = self._instrument_repository.get_by_id(instrument_id)
        if instrument is None:
            raise InstrumentNotFoundError(f"Instrument {instrument_id} was not found.")

        symbol = str(instrument.symbol).upper()
        exchange = str(instrument.exchange_code).upper()
        if exchange == "NSE":
            return f"{symbol}.NS"
        if exchange == "BSE":
            return f"{symbol}.BO"

        raise DataProviderError(
            f"yfinance symbol mapping is not supported for exchange '{exchange}'."
        )

    @staticmethod
    def _handle_provider_error(exc: Exception, ticker: str) -> None:
        message = str(exc).lower()
        if "429" in message or "rate limit" in message or "too many requests" in message:
            raise ProviderRateLimitError(f"yfinance rate limit reached for {ticker}.") from exc
        raise DataProviderError(f"Failed to retrieve corporate actions for {ticker}.") from exc

    def get_corporate_actions(
        self,
        instrument_id: UUID,
        start_date: date,
        end_date: date,
    ) -> list[RawCorporateActionEvent]:
        if start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        ticker_symbol = self._resolve_ticker(instrument_id)

        try:
            ticker = yf.Ticker(ticker_symbol)
            splits = ticker.splits
            dividends = ticker.dividends
        except Exception as exc:
            self._handle_provider_error(exc, ticker_symbol)

        events: list[RawCorporateActionEvent] = []

        if splits is not None and not splits.empty:
            for ts, raw_ratio in splits.items():
                event_date = (
                    ts.to_pydatetime().date() if hasattr(ts, "to_pydatetime") else ts.date()
                )
                if not (start_date <= event_date <= end_date):
                    continue
                ratio_float = float(raw_ratio)
                if not math.isfinite(ratio_float) or ratio_float <= 0.0:
                    continue
                events.append(
                    RawCorporateActionEvent(
                        instrument_id=instrument_id,
                        raw_type="split",
                        execution_date=event_date,
                        value=Decimal(str(ratio_float)),
                        description=f"yfinance split ({ratio_float})",
                        price_basis=PriceBasis.SPLIT_ADJUSTED,
                    )
                )

        if dividends is not None and not dividends.empty:
            for ts, raw_div in dividends.items():
                event_date = (
                    ts.to_pydatetime().date() if hasattr(ts, "to_pydatetime") else ts.date()
                )
                if not (start_date <= event_date <= end_date):
                    continue
                div_float = float(raw_div)
                if not math.isfinite(div_float) or div_float <= 0.0:
                    continue
                events.append(
                    RawCorporateActionEvent(
                        instrument_id=instrument_id,
                        raw_type="dividend",
                        execution_date=event_date,
                        value=Decimal(str(div_float)),
                        currency="INR" if ticker_symbol.endswith((".NS", ".BO")) else None,
                        description="yfinance cash dividend (split-adjusted)",
                        price_basis=PriceBasis.SPLIT_ADJUSTED,
                    )
                )

        return sorted(events, key=lambda e: (e.execution_date, e.raw_type))
