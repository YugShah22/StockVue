"""Corporate-action ingestion service with bonus normalization and quarantine."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Final
from uuid import UUID, uuid4

from app.core.exceptions import InstrumentNotFoundError
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.price_basis import PriceBasis
from app.domain.providers.corporate_actions import (
    CorporateActionsProvider,
    RawCorporateActionEvent,
    normalize_bonus_to_split_ratio,
)
from app.domain.repositories.corporate_action_repository import CorporateActionRepository
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository
from app.domain.repositories.instrument_repository import InstrumentRepository
from app.domain.repositories.quarantined_corporate_action_repository import (
    QuarantinedCorporateActionRepository,
)
from app.services.ingestion_reliability import (
    atomic_repository_transaction,
    finalize_ingestion_run_failure,
    finalize_ingestion_run_success,
)
from app.services.retry import RetryPolicy, execute_with_retry

_SPLIT_ALIASES: Final[frozenset[str]] = frozenset({"split", "stock_split", "subdivision"})
_DIVIDEND_ALIASES: Final[frozenset[str]] = frozenset({"dividend", "cash_dividend"})
_BONUS_ALIASES: Final[frozenset[str]] = frozenset({"bonus", "bonus_issue"})
_UNSUPPORTED_KEYWORDS: Final[tuple[str, ...]] = (
    "demerger",
    "demerge",
    "spin-off",
    "spin_off",
    "spinoff",
    "rights",
    "merger",
    "amalgamation",
    "scheme of arrangement",
    "buyback",
    "capital reduction",
)


@dataclass(frozen=True)
class CorporateActionIngestionResult:
    instrument_id: UUID
    requested_start: date
    requested_end: date
    received_count: int
    inserted_count: int
    updated_count: int
    skipped_count: int
    quarantined_count: int
    quarantined_actions: tuple[QuarantinedCorporateAction, ...]


class CorporateActionIngestionService:
    """Ingests corporate actions, normalizes bonuses, and quarantines unsupported events."""

    def __init__(
        self,
        instrument_repository: InstrumentRepository,
        corporate_action_repository: CorporateActionRepository,
        corporate_actions_provider: CorporateActionsProvider,
        quarantined_action_repository: QuarantinedCorporateActionRepository | None = None,
        ingestion_run_repository: IngestionRunRepository | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._instrument_repository = instrument_repository
        self._corporate_action_repository = corporate_action_repository
        self._corporate_actions_provider = corporate_actions_provider
        self._quarantined_action_repository = quarantined_action_repository
        self._ingestion_run_repository = ingestion_run_repository
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep = sleep

    def ingest(
        self,
        instrument_id: UUID,
        start_date: date,
        end_date: date,
    ) -> CorporateActionIngestionResult:
        if start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")
        if self._instrument_repository.get_by_id(instrument_id) is None:
            raise InstrumentNotFoundError(f"Instrument not found: {instrument_id}")

        provider_name = getattr(
            self._corporate_actions_provider,
            "name",
            self._corporate_actions_provider.__class__.__name__,
        )
        run = IngestionRun(
            run_id=uuid4(),
            ingestion_type="corporate_actions",
            instrument_id=instrument_id,
            provider=provider_name,
            started_at=datetime.now(UTC),
            status="RUNNING",
        )
        if self._ingestion_run_repository is not None:
            self._ingestion_run_repository.save(run)

        try:
            result = self._execute_ingest(
                instrument_id=instrument_id,
                start_date=start_date,
                end_date=end_date,
                provider_name=provider_name,
            )
            warning_summary = (
                "; ".join(q.reason for q in result.quarantined_actions[:5])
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
        start_date: date,
        end_date: date,
        provider_name: str,
    ) -> CorporateActionIngestionResult:
        events = execute_with_retry(
            lambda: self._corporate_actions_provider.get_corporate_actions(
                instrument_id=instrument_id,
                start_date=start_date,
                end_date=end_date,
            ),
            policy=self._retry_policy,
            sleep=self._sleep,
            operation_name=f"corporate_actions.get_corporate_actions({instrument_id})",
        )

        existing_actions = list(
            self._corporate_action_repository.get_by_instrument(
                instrument_id=instrument_id,
                start_date=start_date,
                end_date=end_date,
            )
        )
        existing_quarantined = (
            list(
                self._quarantined_action_repository.get_by_instrument(
                    instrument_id=instrument_id,
                    start_date=start_date,
                    end_date=end_date,
                )
            )
            if self._quarantined_action_repository is not None
            else []
        )

        inserted_count = 0
        updated_count = 0
        skipped_count = 0
        quarantined_records: list[QuarantinedCorporateAction] = []
        actions_to_save: list[CorporateAction] = []
        quarantines_to_save: list[QuarantinedCorporateAction] = []

        for event in events:
            if event.instrument_id != instrument_id:
                quarantined = self._build_quarantine(
                    event=event,
                    instrument_id=instrument_id,
                    provider_name=provider_name,
                    reason=(
                        f"Corporate action event belongs to wrong instrument "
                        f"{event.instrument_id}, expected {instrument_id}"
                    ),
                )
                self._queue_quarantine(quarantined, existing_quarantined, quarantines_to_save)
                quarantined_records.append(quarantined)
                continue

            if not (start_date <= event.execution_date <= end_date):
                quarantined = self._build_quarantine(
                    event=event,
                    instrument_id=instrument_id,
                    provider_name=provider_name,
                    reason=(
                        f"Event execution_date {event.execution_date} falls outside "
                        f"[{start_date}, {end_date}]"
                    ),
                )
                self._queue_quarantine(quarantined, existing_quarantined, quarantines_to_save)
                quarantined_records.append(quarantined)
                continue

            unsupported_reason = self._detect_unsupported_reason(event)
            if unsupported_reason is not None:
                quarantined = self._build_quarantine(
                    event=event,
                    instrument_id=instrument_id,
                    provider_name=provider_name,
                    reason=unsupported_reason,
                )
                self._queue_quarantine(quarantined, existing_quarantined, quarantines_to_save)
                quarantined_records.append(quarantined)
                continue

            try:
                action = self._normalize_event(event)
            except (TypeError, ValueError) as exc:
                quarantined = self._build_quarantine(
                    event=event,
                    instrument_id=instrument_id,
                    provider_name=provider_name,
                    reason=f"Invalid corporate action parameters: {exc}",
                )
                self._queue_quarantine(quarantined, existing_quarantined, quarantines_to_save)
                quarantined_records.append(quarantined)
                continue

            if (
                action.action_type == CorporateActionType.DIVIDEND
                and action.price_basis == PriceBasis.UNKNOWN
            ):
                quarantined = self._build_quarantine(
                    event=event,
                    instrument_id=instrument_id,
                    provider_name=provider_name,
                    reason=(
                        "Dividend corporate action has 'unknown' price_basis provenance; "
                        "quarantined rather than persisting ambiguous share basis."
                    ),
                )
                self._queue_quarantine(quarantined, existing_quarantined, quarantines_to_save)
                quarantined_records.append(quarantined)
                continue

            matched = self._find_matching_existing(existing_actions, action)
            if matched is None:
                actions_to_save.append(action)
                existing_actions.append(action)
                inserted_count += 1
                continue

            if self._actions_are_equal(matched, action):
                skipped_count += 1
                continue

            action.corporate_action_id = matched.corporate_action_id
            actions_to_save.append(action)
            matched.value = action.value
            matched.currency = action.currency
            matched.description = action.description
            matched.price_basis = action.price_basis
            updated_count += 1

        if actions_to_save or quarantines_to_save:
            with atomic_repository_transaction(
                self._corporate_action_repository,
                self._quarantined_action_repository,
            ):
                for act in actions_to_save:
                    self._corporate_action_repository.save(act)
                if self._quarantined_action_repository is not None:
                    for q_rec in quarantines_to_save:
                        self._quarantined_action_repository.save(q_rec)

        return CorporateActionIngestionResult(
            instrument_id=instrument_id,
            requested_start=start_date,
            requested_end=end_date,
            received_count=len(events),
            inserted_count=inserted_count,
            updated_count=updated_count,
            skipped_count=skipped_count,
            quarantined_count=len(quarantined_records),
            quarantined_actions=tuple(quarantined_records),
        )

    @staticmethod
    def _detect_unsupported_reason(event: RawCorporateActionEvent) -> str | None:
        raw_type = event.raw_type.strip().lower()
        desc_lower = (event.description or "").strip().lower()

        for kw in _UNSUPPORTED_KEYWORDS:
            if kw in raw_type or kw in desc_lower:
                return (
                    f"Unsupported structural corporate action detected (keyword={kw!r}, "
                    f"raw_type={event.raw_type!r}); quarantined to prevent split distortion."
                )

        if raw_type not in (_SPLIT_ALIASES | _DIVIDEND_ALIASES | _BONUS_ALIASES):
            return f"Unsupported corporate action type {event.raw_type!r}."

        return None

    @staticmethod
    def _normalize_event(event: RawCorporateActionEvent) -> CorporateAction:
        raw_type = event.raw_type.strip().lower()

        if raw_type in _BONUS_ALIASES:
            if event.bonus_shares is not None and event.existing_shares is not None:
                split_ratio = normalize_bonus_to_split_ratio(
                    event.bonus_shares, event.existing_shares
                )
                desc = (
                    event.description
                    or f"Bonus {event.bonus_shares}:{event.existing_shares} (normalized split {split_ratio})"
                )
            elif event.value is not None:
                # Direct split-equivalent factor or check strictly > 0
                split_ratio = event.value
                desc = event.description or f"Bonus issue (split factor {split_ratio})"
            else:
                raise ValueError("Bonus event requires bonus_shares/existing_shares or value")

            return CorporateAction(
                instrument_id=event.instrument_id,
                action_type=CorporateActionType.SPLIT,
                execution_date=event.execution_date,
                value=split_ratio,
                description=desc,
                price_basis=event.price_basis,
            )

        if raw_type in _SPLIT_ALIASES:
            if event.value is None:
                raise ValueError("Split event requires a non-null ratio value")
            return CorporateAction(
                instrument_id=event.instrument_id,
                action_type=CorporateActionType.SPLIT,
                execution_date=event.execution_date,
                value=event.value,
                description=event.description,
                price_basis=event.price_basis,
            )

        # Dividend
        if event.value is None:
            raise ValueError("Dividend event requires a non-null cash amount")
        return CorporateAction(
            instrument_id=event.instrument_id,
            action_type=CorporateActionType.DIVIDEND,
            execution_date=event.execution_date,
            value=event.value,
            currency=event.currency,
            description=event.description,
            price_basis=event.price_basis,
        )

    @staticmethod
    def _build_quarantine(
        event: RawCorporateActionEvent,
        instrument_id: UUID,
        provider_name: str,
        reason: str,
    ) -> QuarantinedCorporateAction:
        raw_val = (
            event.value if isinstance(event.value, Decimal) and event.value.is_finite() else None
        )
        return QuarantinedCorporateAction(
            instrument_id=instrument_id,
            raw_action_type=event.raw_type or "unknown",
            execution_date=event.execution_date,
            reason=reason,
            raw_value=raw_val,
            currency=event.currency,
            description=event.description,
            provider=provider_name,
        )

    def _queue_quarantine(
        self,
        record: QuarantinedCorporateAction,
        existing_quarantined: list[QuarantinedCorporateAction],
        quarantines_to_save: list[QuarantinedCorporateAction],
    ) -> None:
        if self._quarantined_action_repository is None:
            return
        already_exists = any(
            q.execution_date == record.execution_date
            and q.raw_action_type == record.raw_action_type
            and q.description == record.description
            and q.raw_value == record.raw_value
            for q in existing_quarantined
        )
        if not already_exists:
            quarantines_to_save.append(record)
            existing_quarantined.append(record)

    @staticmethod
    def _find_matching_existing(
        existing_actions: list[CorporateAction],
        incoming: CorporateAction,
    ) -> CorporateAction | None:
        # 1. Exact match (handles multiple unnamed same-day events with distinct values)
        for item in existing_actions:
            if (
                item.execution_date == incoming.execution_date
                and item.action_type == incoming.action_type
                and item.description == incoming.description
                and item.value == incoming.value
                and item.currency == incoming.currency
                and item.price_basis == incoming.price_basis
            ):
                return item

        # 2. Upgrade matching legacy row with UNKNOWN provenance rather than duplicating
        for item in existing_actions:
            if (
                item.price_basis == PriceBasis.UNKNOWN
                and item.execution_date == incoming.execution_date
                and item.action_type == incoming.action_type
                and item.value == incoming.value
                and (
                    incoming.description is None or item.description in (None, incoming.description)
                )
            ):
                return item

        # 3. Same named event whose amount/currency was revised (e.g., tentative -> final)
        if incoming.description is not None:
            for item in existing_actions:
                if (
                    item.execution_date == incoming.execution_date
                    and item.action_type == incoming.action_type
                    and item.description == incoming.description
                ):
                    return item

        return None

    @staticmethod
    def _actions_are_equal(existing: CorporateAction, incoming: CorporateAction) -> bool:
        return (
            existing.instrument_id == incoming.instrument_id
            and existing.action_type == incoming.action_type
            and existing.execution_date == incoming.execution_date
            and existing.value == incoming.value
            and existing.currency == incoming.currency
            and existing.description == incoming.description
            and existing.price_basis == incoming.price_basis
        )
