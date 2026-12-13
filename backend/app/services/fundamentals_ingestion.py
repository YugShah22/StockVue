"""Reliable, point-in-time-safe fundamental record ingestion service."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

from app.core.exceptions import InstrumentNotFoundError
from app.domain.entities.fundamental_record import FundamentalRecord
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.providers.fundamentals import FundamentalsProvider
from app.domain.repositories.fundamental_record_repository import (
    FundamentalRecordRepository,
)
from app.domain.repositories.ingestion_run_repository import (
    IngestionRunRepository,
)
from app.domain.repositories.instrument_repository import InstrumentRepository
from app.domain.services.fundamental_record_validator import (
    FundamentalRecordValidator,
)
from app.services.ingestion_reliability import (
    atomic_repository_transaction,
    finalize_ingestion_run_failure,
    finalize_ingestion_run_success,
)
from app.services.retry import RetryPolicy, execute_with_retry


@dataclass(frozen=True)
class RejectedFundamentalRecord:
    index: int
    metric_name: str
    period_end: date
    reason: str


@dataclass(frozen=True)
class FundamentalsIngestionResult:
    instrument_id: UUID
    requested_start: date
    requested_end: date
    received_count: int
    inserted_count: int
    updated_count: int
    skipped_count: int
    quarantined_count: int = 0
    rejected_records: tuple[RejectedFundamentalRecord, ...] = ()


class FundamentalsIngestionService:
    def __init__(
        self,
        instrument_repository: InstrumentRepository,
        fundamental_record_repository: FundamentalRecordRepository,
        fundamentals_provider: FundamentalsProvider,
        ingestion_run_repository: IngestionRunRepository | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._instrument_repository = instrument_repository
        self._fundamental_record_repository = fundamental_record_repository
        self._fundamentals_provider = fundamentals_provider
        self._ingestion_run_repository = ingestion_run_repository
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep = sleep

    def ingest(
        self,
        instrument_id: UUID,
        start_period: date,
        end_period: date,
        *,
        quarantine_invalid: bool = False,
    ) -> FundamentalsIngestionResult:
        if self._instrument_repository.get_by_id(instrument_id) is None:
            raise InstrumentNotFoundError(f"Instrument not found: {instrument_id}")

        provider_name = getattr(
            self._fundamentals_provider,
            "name",
            self._fundamentals_provider.__class__.__name__,
        )
        started_at = datetime.now(UTC)
        run = IngestionRun(
            run_id=uuid4(),
            ingestion_type="fundamentals",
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
                start_period=start_period,
                end_period=end_period,
                quarantine_invalid=quarantine_invalid,
            )
            warning_summary = (
                "; ".join(r.reason for r in result.rejected_records[:5])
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
        start_period: date,
        end_period: date,
        *,
        quarantine_invalid: bool = False,
    ) -> FundamentalsIngestionResult:
        records = execute_with_retry(
            lambda: self._fundamentals_provider.get_fundamentals(
                instrument_id=instrument_id,
                start_period=start_period,
                end_period=end_period,
            ),
            policy=self._retry_policy,
            sleep=self._sleep,
            operation_name=f"fundamentals.get_fundamentals({instrument_id})",
        )

        rejected_records: list[RejectedFundamentalRecord] = []
        valid_records: list[FundamentalRecord]
        if quarantine_invalid:
            valid_records, rejected_records = self._partition_records(
                records=records,
                instrument_id=instrument_id,
                start_period=start_period,
                end_period=end_period,
            )
        else:
            FundamentalRecordValidator.validate_batch(
                records=records,
                instrument_id=instrument_id,
                start_period=start_period,
                end_period=end_period,
            )
            valid_records = list(records)

        if not valid_records:
            return FundamentalsIngestionResult(
                instrument_id=instrument_id,
                requested_start=start_period,
                requested_end=end_period,
                received_count=len(records),
                inserted_count=0,
                updated_count=0,
                skipped_count=0,
                quarantined_count=len(rejected_records),
                rejected_records=tuple(rejected_records),
            )

        existing_by_period: dict[date, list[FundamentalRecord]] = {}
        planned_writes: list[FundamentalRecord] = []
        inserted_count = 0
        updated_count = 0
        skipped_count = 0

        for record in valid_records:
            if record.period_end not in existing_by_period:
                existing_by_period[record.period_end] = list(
                    self._fundamental_record_repository.get_by_instrument_and_period(
                        instrument_id=instrument_id,
                        period_end=record.period_end,
                    )
                )

            existing = next(
                (
                    item
                    for item in existing_by_period[record.period_end]
                    if item.metric_name == record.metric_name
                    and item.fiscal_year == record.fiscal_year
                    and item.fiscal_quarter == record.fiscal_quarter
                ),
                None,
            )

            if existing is None:
                planned_writes.append(record)
                existing_by_period[record.period_end].append(record)
                inserted_count += 1
                continue

            if existing.observed_at is not None and (
                record.observed_at is None or record.observed_at < existing.observed_at
            ):
                skipped_count += 1
                continue

            safe_record = self._preserve_pit_timestamps(existing=existing, incoming=record)

            if self._records_are_equal(existing, safe_record):
                skipped_count += 1
                continue

            safe_record.fundamental_record_id = existing.fundamental_record_id
            planned_writes.append(safe_record)
            updated_count += 1

        if planned_writes:
            with atomic_repository_transaction(self._fundamental_record_repository):
                for item in planned_writes:
                    self._fundamental_record_repository.save(item)

        return FundamentalsIngestionResult(
            instrument_id=instrument_id,
            requested_start=start_period,
            requested_end=end_period,
            received_count=len(records),
            inserted_count=inserted_count,
            updated_count=updated_count,
            skipped_count=skipped_count,
            quarantined_count=len(rejected_records),
            rejected_records=tuple(rejected_records),
        )

    @staticmethod
    def _preserve_pit_timestamps(
        *,
        existing: FundamentalRecord,
        incoming: FundamentalRecord,
    ) -> FundamentalRecord:
        revised = (existing.value, existing.currency, existing.eps_basis) != (
            incoming.value,
            incoming.currency,
            incoming.eps_basis,
        )
        incoming.revised_at = existing.revised_at
        if revised:
            # An explicitly later legacy publication identifies the revised vintage.
            # Otherwise, only its receipt is defensible as a lower time bound.
            published_revision = incoming.published_at
            if (
                incoming.source_url is None
                and published_revision is not None
                and existing.available_at is not None
                and published_revision > existing.available_at
                and (existing.revised_at is None or published_revision > existing.revised_at)
            ):
                incoming.revised_at = published_revision
            else:
                incoming.revised_at = datetime.now(UTC)
        if revised and incoming.source_url is not None:
            # Attributed inputs describe the incoming vintage. Never inherit
            # the original filing's timestamp for a different published value.
            return incoming

        effective_published = existing.published_at
        if incoming.published_at is not None:
            effective_published = (
                max(existing.published_at, incoming.published_at)
                if existing.published_at is not None
                else incoming.published_at
            )

        effective_available = existing.available_at
        if incoming.available_at is not None:
            effective_available = (
                max(existing.available_at, incoming.available_at)
                if existing.available_at is not None
                else incoming.available_at
            )

        if effective_published is not None and effective_available is not None:
            effective_available = max(effective_available, effective_published)

        if (
            effective_published == incoming.published_at
            and effective_available == incoming.available_at
        ):
            return incoming

        incoming.published_at = effective_published
        incoming.available_at = effective_available
        return incoming

    @staticmethod
    def _partition_records(
        *,
        records: list[FundamentalRecord],
        instrument_id: UUID,
        start_period: date,
        end_period: date,
    ) -> tuple[list[FundamentalRecord], list[RejectedFundamentalRecord]]:
        valid: list[FundamentalRecord] = []
        rejected: list[RejectedFundamentalRecord] = []
        seen_keys: set[tuple[date, str, int | None, int | None]] = set()

        for idx, record in enumerate(records):
            if record.instrument_id != instrument_id:
                rejected.append(
                    RejectedFundamentalRecord(
                        idx,
                        record.metric_name,
                        record.period_end,
                        f"Record belongs to instrument {record.instrument_id}, expected {instrument_id}.",
                    )
                )
                continue
            if not (start_period <= record.period_end <= end_period):
                rejected.append(
                    RejectedFundamentalRecord(
                        idx,
                        record.metric_name,
                        record.period_end,
                        f"period_end {record.period_end} outside [{start_period}, {end_period}].",
                    )
                )
                continue
            if record.available_at is not None and record.available_at.tzinfo is None:
                rejected.append(
                    RejectedFundamentalRecord(
                        idx,
                        record.metric_name,
                        record.period_end,
                        "Record has timezone-naive available_at timestamp.",
                    )
                )
                continue
            if record.published_at is not None and record.published_at.tzinfo is None:
                rejected.append(
                    RejectedFundamentalRecord(
                        idx,
                        record.metric_name,
                        record.period_end,
                        "Record has timezone-naive published_at timestamp.",
                    )
                )
                continue

            key = (
                record.period_end,
                record.metric_name,
                record.fiscal_year,
                record.fiscal_quarter,
            )
            if key in seen_keys:
                rejected.append(
                    RejectedFundamentalRecord(
                        idx,
                        record.metric_name,
                        record.period_end,
                        f"Duplicate natural key {key} in same ingestion batch.",
                    )
                )
                continue
            seen_keys.add(key)
            valid.append(record)

        return valid, rejected

    @staticmethod
    def _records_are_equal(
        existing: FundamentalRecord,
        incoming: FundamentalRecord,
    ) -> bool:
        return (
            existing.instrument_id == incoming.instrument_id
            and existing.period_end == incoming.period_end
            and existing.metric_name == incoming.metric_name
            and existing.value == incoming.value
            and existing.fiscal_year == incoming.fiscal_year
            and existing.fiscal_quarter == incoming.fiscal_quarter
            and existing.currency == incoming.currency
            and existing.published_at == incoming.published_at
            and existing.available_at == incoming.available_at
            and existing.source_url == incoming.source_url
            and existing.observed_at == incoming.observed_at
            and existing.eps_basis == incoming.eps_basis
            and existing.revised_at == incoming.revised_at
        )
