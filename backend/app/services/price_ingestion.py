"""Reliable, idempotent historical price bar ingestion service."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

from app.core.exceptions import DataProviderError, InstrumentNotFoundError
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.price_basis import PriceBasis
from app.domain.providers.market_data import MarketDataProvider
from app.domain.repositories.ingestion_run_repository import (
    IngestionRunRepository,
)
from app.domain.repositories.instrument_repository import InstrumentRepository
from app.domain.repositories.market_bar_repository import MarketBarRepository
from app.domain.services.market_bar_validator import MarketBarValidator
from app.services.ingestion_reliability import (
    atomic_repository_transaction,
    finalize_ingestion_run_failure,
    finalize_ingestion_run_success,
)
from app.services.retry import RetryPolicy, execute_with_retry


@dataclass(frozen=True)
class RejectedMarketBar:
    index: int
    timestamp: datetime | None
    reason: str


@dataclass(frozen=True)
class PriceIngestionResult:
    instrument_id: UUID
    requested_start: datetime
    requested_end: datetime
    interval: str
    received_count: int
    inserted_count: int
    updated_count: int
    skipped_count: int
    quarantined_count: int = 0
    rejected_bars: tuple[RejectedMarketBar, ...] = ()


class PriceIngestionService:
    def __init__(
        self,
        instrument_repository: InstrumentRepository,
        market_bar_repository: MarketBarRepository,
        market_data_provider: MarketDataProvider,
        ingestion_run_repository: IngestionRunRepository | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._instrument_repository = instrument_repository
        self._market_bar_repository = market_bar_repository
        self._market_data_provider = market_data_provider
        self._ingestion_run_repository = ingestion_run_repository
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep = sleep

    def ingest_bars(
        self,
        instrument_id: UUID,
        start: datetime,
        end: datetime,
        interval: str,
        *,
        quarantine_invalid: bool = False,
    ) -> PriceIngestionResult:
        if self._instrument_repository.get_by_id(instrument_id) is None:
            raise InstrumentNotFoundError(f"Instrument not found: {instrument_id}")

        provider_name = getattr(
            self._market_data_provider,
            "name",
            self._market_data_provider.__class__.__name__,
        )
        started_at = datetime.now(UTC)
        run = IngestionRun(
            run_id=uuid4(),
            ingestion_type="price",
            instrument_id=instrument_id,
            provider=provider_name,
            started_at=started_at,
            status="RUNNING",
        )
        if self._ingestion_run_repository is not None:
            self._ingestion_run_repository.save(run)

        try:
            result = self._execute_ingest(
                instrument_id=instrument_id,
                start=start,
                end=end,
                interval=interval,
                quarantine_invalid=quarantine_invalid,
            )
            warning_summary = (
                "; ".join(r.reason for r in result.rejected_bars[:5])
                if result.quarantined_count > 0
                else None
            )
            finalize_ingestion_run_success(
                self._ingestion_run_repository,
                run,
                received_count=result.received_count,
                inserted_count=result.inserted_count,
                updated_count=result.updated_count,
                skipped_count=result.skipped_count,
                quarantined_count=result.quarantined_count,
                warning_summary=warning_summary,
            )
            return result
        except Exception as exc:
            finalize_ingestion_run_failure(
                self._ingestion_run_repository,
                run,
                exc,
            )
            raise

    def _execute_ingest(
        self,
        instrument_id: UUID,
        start: datetime,
        end: datetime,
        interval: str,
        *,
        quarantine_invalid: bool = False,
    ) -> PriceIngestionResult:
        bars = execute_with_retry(
            lambda: self._market_data_provider.get_bars(
                instrument_id=instrument_id,
                start=start,
                end=end,
                interval=interval,
            ),
            policy=self._retry_policy,
            sleep=self._sleep,
            operation_name=f"market_data.get_bars({instrument_id})",
        )

        if not bars:
            return PriceIngestionResult(
                instrument_id=instrument_id,
                requested_start=start,
                requested_end=end,
                interval=interval,
                received_count=0,
                inserted_count=0,
                updated_count=0,
                skipped_count=0,
            )

        rejected_bars: list[RejectedMarketBar] = []
        valid_bars: list[MarketBar]
        if quarantine_invalid:
            valid_bars, rejected_bars = self._partition_bars(
                bars=bars,
                instrument_id=instrument_id,
                start=start,
                end=end,
            )
        else:
            MarketBarValidator.validate_batch(
                bars=bars,
                instrument_id=instrument_id,
                start=start,
                end=end,
            )
            if any(bar.price_basis == PriceBasis.UNKNOWN for bar in bars):
                raise DataProviderError(
                    "Market data provider returned MarketBar rows with 'unknown' price_basis provenance; "
                    "all ingested bars must declare explicit provenance ('raw' or 'split_adjusted')."
                )
            valid_bars = list(bars)

        if not valid_bars:
            return PriceIngestionResult(
                instrument_id=instrument_id,
                requested_start=start,
                requested_end=end,
                interval=interval,
                received_count=len(bars),
                inserted_count=0,
                updated_count=0,
                skipped_count=0,
                quarantined_count=len(rejected_bars),
                rejected_bars=tuple(rejected_bars),
            )

        existing_bars = self._market_bar_repository.get_bars(
            instrument_id=instrument_id,
            start=start,
            end=end,
        )

        existing_by_ts: dict[datetime, MarketBar] = {bar.timestamp: bar for bar in existing_bars}

        inserted_count = 0
        updated_count = 0
        skipped_count = 0
        bars_to_upsert: list[MarketBar] = []

        for bar in valid_bars:
            existing = existing_by_ts.get(bar.timestamp)

            if existing is None:
                inserted_count += 1
                bars_to_upsert.append(bar)
                existing_by_ts[bar.timestamp] = bar
                continue

            if self._bars_are_equal(existing, bar):
                skipped_count += 1
                continue

            updated_count += 1
            bars_to_upsert.append(bar)
            existing_by_ts[bar.timestamp] = bar

        if bars_to_upsert:
            if self._ingestion_run_repository is not None:
                with atomic_repository_transaction(self._market_bar_repository):
                    self._market_bar_repository.upsert_bars(bars_to_upsert)
            else:
                # Single bulk INSERT..ON CONFLICT statement is already statement-atomic;
                # skip savepoint overhead when no run audit write follows a failure.
                self._market_bar_repository.upsert_bars(bars_to_upsert)

        return PriceIngestionResult(
            instrument_id=instrument_id,
            requested_start=start,
            requested_end=end,
            interval=interval,
            received_count=len(bars),
            inserted_count=inserted_count,
            updated_count=updated_count,
            skipped_count=skipped_count,
            quarantined_count=len(rejected_bars),
            rejected_bars=tuple(rejected_bars),
        )

    @staticmethod
    def _partition_bars(
        *,
        bars: list[MarketBar],
        instrument_id: UUID,
        start: datetime,
        end: datetime,
    ) -> tuple[list[MarketBar], list[RejectedMarketBar]]:
        valid: list[MarketBar] = []
        rejected: list[RejectedMarketBar] = []
        seen_timestamps: set[datetime] = set()
        last_valid_ts: datetime | None = None

        for idx, bar in enumerate(bars):
            if bar.instrument_id != instrument_id:
                rejected.append(
                    RejectedMarketBar(
                        idx,
                        bar.timestamp,
                        f"Bar belongs to instrument {bar.instrument_id}, expected {instrument_id}.",
                    )
                )
                continue
            if bar.timestamp.tzinfo is None:
                rejected.append(RejectedMarketBar(idx, None, "Bar has timezone-naive timestamp."))
                continue
            if bar.timestamp < start or bar.timestamp > end:
                rejected.append(
                    RejectedMarketBar(
                        idx,
                        bar.timestamp,
                        f"Timestamp {bar.timestamp} outside requested window [{start}, {end}].",
                    )
                )
                continue
            if bar.price_basis == PriceBasis.UNKNOWN:
                rejected.append(
                    RejectedMarketBar(
                        idx,
                        bar.timestamp,
                        "Bar has 'unknown' price_basis provenance.",
                    )
                )
                continue
            if bar.timestamp in seen_timestamps:
                rejected.append(
                    RejectedMarketBar(
                        idx,
                        bar.timestamp,
                        f"Duplicate timestamp {bar.timestamp} in same ingestion batch.",
                    )
                )
                continue
            if last_valid_ts is not None and bar.timestamp < last_valid_ts:
                rejected.append(
                    RejectedMarketBar(
                        idx,
                        bar.timestamp,
                        f"Timestamp {bar.timestamp} is out of chronological order (prior={last_valid_ts}).",
                    )
                )
                continue

            seen_timestamps.add(bar.timestamp)
            last_valid_ts = bar.timestamp
            valid.append(bar)

        return valid, rejected

    @staticmethod
    def _validate_bar(
        bar: MarketBar,
        instrument_id: UUID,
        start: datetime,
        end: datetime,
    ) -> None:
        if bar.instrument_id != instrument_id:
            raise DataProviderError("Provider returned a market bar for the wrong instrument")

        if bar.timestamp.tzinfo is None:
            raise DataProviderError("Provider returned a market bar with a naive timestamp")

        if bar.timestamp < start or bar.timestamp > end:
            raise DataProviderError("Provider returned a market bar outside the requested range")

    @staticmethod
    def _bars_are_equal(existing: MarketBar, incoming: MarketBar) -> bool:
        return (
            existing.instrument_id == incoming.instrument_id
            and existing.timestamp == incoming.timestamp
            and existing.open == incoming.open
            and existing.high == incoming.high
            and existing.low == incoming.low
            and existing.close == incoming.close
            and existing.volume == incoming.volume
            and existing.price_basis == incoming.price_basis
        )
