"""Application ingestion and governance service for historical index constituent membership."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

from app.core.exceptions import DataNotFoundError, DataQualityError
from app.domain.entities.index_constituent import IndexConstituent, normalize_index_code
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.entities.instrument import Instrument
from app.domain.enums.index_code import IndexCode, IndexMembershipAction
from app.domain.providers.index_constituents import (
    IndexConstituentsProvider,
    IndexMembershipEvent,
)
from app.domain.repositories.index_constituent_repository import IndexConstituentRepository
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository
from app.domain.repositories.instrument_repository import InstrumentRepository
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.symbol import Symbol
from app.services.ingestion_reliability import (
    atomic_repository_transaction,
    finalize_ingestion_run_failure,
    finalize_ingestion_run_success,
)
from app.services.retry import RetryPolicy, execute_with_retry


@dataclass(frozen=True)
class QuarantinedIndexMembershipEvent:
    """Diagnostic record for an index membership event that could not be safely applied."""

    index_code: str
    symbol: str
    action: str
    effective_date: date | None
    source: str
    reason: str
    source_reference: str | None = None
    quarantined_at: datetime | None = None


@dataclass(frozen=True)
class IndexConstituentIngestionResult:
    index_code: IndexCode
    received_count: int
    inserted_count: int
    superseded_count: int
    skipped_count: int
    quarantined_count: int
    quarantined_events: tuple[QuarantinedIndexMembershipEvent, ...]


@dataclass
class _TimelineEntry:
    entity: IndexConstituent
    state: str  # "existing" | "new" | "replacement"
    prior_existing_id: UUID | None = None


@dataclass(frozen=True)
class _ValidatedEvent:
    index_code: IndexCode
    instrument: Instrument
    action: IndexMembershipAction
    effective_date: date
    source: str
    recorded_at: datetime
    source_reference: str | None


class IndexConstituentIngestionService:
    """Normalizes, validates, and persists historical index membership periods.

    Guarantees:
        - Never invents missing dates or membership periods.
        - Rejects/quarantines contradictory, ambiguous, or unresolvable events.
        - Enforces idempotency on repeated imports of the same history.
        - Preserves bitemporal auditability when closing open periods or applying corrections.
    """

    def __init__(
        self,
        instrument_repository: InstrumentRepository,
        index_constituent_repository: IndexConstituentRepository,
        constituents_provider: IndexConstituentsProvider | None = None,
        ingestion_run_repository: IngestionRunRepository | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._instrument_repository = instrument_repository
        self._constituent_repository = index_constituent_repository
        self._provider = constituents_provider
        self._ingestion_run_repository = ingestion_run_repository
        self._retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep = sleep

    def ingest(
        self,
        index_code: IndexCode | str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        events: Sequence[IndexMembershipEvent] | None = None,
        recorded_at: datetime | None = None,
        strict: bool = False,
    ) -> IndexConstituentIngestionResult:
        normalized_index = normalize_index_code(index_code)
        if start_date is not None and end_date is not None and start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        batch_recorded_at = recorded_at if recorded_at is not None else datetime.now(UTC)
        if batch_recorded_at.tzinfo is None:
            raise ValueError("recorded_at must be a timezone-aware datetime")

        provider_name = (
            getattr(self._provider, "name", self._provider.__class__.__name__)
            if self._provider is not None
            else "direct_events"
        )
        run = IngestionRun(
            run_id=uuid4(),
            ingestion_type="index_constituents",
            instrument_id=None,
            provider=provider_name,
            started_at=datetime.now(UTC),
            status="RUNNING",
        )
        if self._ingestion_run_repository is not None:
            self._ingestion_run_repository.save(run)

        try:
            raw_events: Sequence[IndexMembershipEvent]
            if events is not None:
                raw_events = events
            elif self._provider is not None:
                provider = self._provider
                raw_events = execute_with_retry(
                    lambda: provider.get_membership_events(
                        normalized_index,
                        start_date=start_date,
                        end_date=end_date,
                    ),
                    policy=self._retry_policy,
                    sleep=self._sleep,
                    operation_name=f"index_constituents.get_membership_events({normalized_index.value})",
                )
            else:
                raise ValueError(
                    "Either 'events' or 'constituents_provider' must be supplied for ingestion"
                )

            result = self._execute_ingest(
                normalized_index=normalized_index,
                raw_events=raw_events,
                start_date=start_date,
                end_date=end_date,
                batch_recorded_at=batch_recorded_at,
                strict=strict,
            )

            warning_summary = (
                "; ".join(q.reason for q in result.quarantined_events[:5])
                if result.quarantined_count > 0
                else None
            )
            finalize_ingestion_run_success(
                self._ingestion_run_repository,
                run,
                received_count=result.received_count,
                inserted_count=result.inserted_count,
                updated_count=result.superseded_count,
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

    def correct_membership(
        self,
        constituent_id: UUID,
        *,
        effective_from: date,
        effective_to: date | None,
        source: str,
        source_reference: str | None = None,
        recorded_at: datetime | None = None,
    ) -> IndexConstituent:
        """Record an audited historical correction by superseding an active assertion."""
        prior = self._constituent_repository.get_by_id(constituent_id)
        if prior is None:
            raise DataNotFoundError(f"IndexConstituent {constituent_id} was not found")
        if prior.is_superseded:
            raise DataQualityError(
                f"Cannot correct already-superseded IndexConstituent {constituent_id}"
            )

        correction_time = recorded_at if recorded_at is not None else datetime.now(UTC)
        if correction_time.tzinfo is None:
            raise ValueError("recorded_at must be a timezone-aware datetime")
        if correction_time < prior.recorded_at:
            raise ValueError(
                f"Correction recorded_at ({correction_time}) cannot be earlier than "
                f"prior recorded_at ({prior.recorded_at})"
            )

        replacement = IndexConstituent(
            index_code=prior.index_code,
            instrument_id=prior.instrument_id,
            effective_from=effective_from,
            effective_to=effective_to,
            source=source,
            source_reference=source_reference,
            recorded_at=correction_time,
        )

        if self._constituent_repository.has_overlap(
            prior.index_code,
            prior.instrument_id,
            effective_from,
            effective_to,
            exclude_constituent_id=prior.constituent_id,
        ):
            raise DataQualityError(
                f"Corrected period [{effective_from}, {effective_to}) for instrument "
                f"{prior.instrument_id} overlaps another active period in {prior.index_code.value}"
            )

        self._constituent_repository.supersede_and_add(
            prior.constituent_id,
            replacement,
            correction_time,
        )
        if self._ingestion_run_repository is not None:
            self._ingestion_run_repository.save(
                IngestionRun(
                    run_id=uuid4(),
                    ingestion_type="index_constituent_correction",
                    instrument_id=prior.instrument_id,
                    provider=replacement.source,
                    started_at=correction_time,
                    completed_at=datetime.now(UTC),
                    status="SUCCESS",
                    received_count=1,
                    updated_count=1,
                )
            )
        return replacement

    def _execute_ingest(
        self,
        *,
        normalized_index: IndexCode,
        raw_events: Sequence[IndexMembershipEvent],
        start_date: date | None,
        end_date: date | None,
        batch_recorded_at: datetime,
        strict: bool,
    ) -> IndexConstituentIngestionResult:
        quarantined: list[QuarantinedIndexMembershipEvent] = []
        validated_by_inst: dict[UUID, list[_ValidatedEvent]] = {}
        skipped_count = 0

        for event in raw_events:
            parsed = self._validate_event(
                event=event,
                expected_index=normalized_index,
                start_date=start_date,
                end_date=end_date,
                batch_recorded_at=batch_recorded_at,
            )
            if isinstance(parsed, QuarantinedIndexMembershipEvent):
                quarantined.append(parsed)
                continue
            validated_by_inst.setdefault(parsed.instrument.instrument_id, []).append(parsed)

        # Phase 1: Validate conflicts, deduplicate, and plan all DB operations BEFORE writing
        same_day_conflicts: list[str] = []
        planned_adds: list[IndexConstituent] = []
        planned_supersessions: list[tuple[UUID, IndexConstituent, datetime]] = []

        for instrument_id, inst_events in validated_by_inst.items():
            # 1. Same-day conflicting ADD + REMOVE events for this instrument must fail explicitly
            actions_by_date: dict[date, set[IndexMembershipAction]] = {}
            for ev in inst_events:
                actions_by_date.setdefault(ev.effective_date, set()).add(ev.action)

            conflicting_dates = {d for d, acts in actions_by_date.items() if len(acts) > 1}
            if conflicting_dates:
                symbol_str = str(inst_events[0].instrument.symbol)
                dates_str = ", ".join(d.isoformat() for d in sorted(conflicting_dates))
                same_day_conflicts.append(
                    f"Same-day conflicting ADD and REMOVE events on [{dates_str}] for {symbol_str}"
                )
                continue

            deduped: list[_ValidatedEvent] = []
            seen_keys: set[tuple[date, IndexMembershipAction]] = set()
            for ev in sorted(
                inst_events,
                key=lambda e: (e.effective_date, 0 if e.action == IndexMembershipAction.ADD else 1),
            ):
                key = (ev.effective_date, ev.action)
                if key in seen_keys:
                    skipped_count += 1
                    continue
                seen_keys.add(key)
                deduped.append(ev)

            if not deduped:
                continue

            existing_periods = self._constituent_repository.get_for_instrument(
                normalized_index,
                instrument_id,
                include_superseded=False,
            )
            timeline: list[_TimelineEntry] = [
                _TimelineEntry(entity=p, state="existing")
                for p in sorted(existing_periods, key=lambda p: p.effective_from)
            ]

            inst_adds, inst_supersessions, inst_skipped, inst_conflicts = (
                self._plan_instrument_events(
                    index_code=normalized_index,
                    instrument_id=instrument_id,
                    events=deduped,
                    timeline=timeline,
                    quarantined=quarantined,
                    batch_recorded_at=batch_recorded_at,
                )
            )
            same_day_conflicts.extend(inst_conflicts)
            planned_adds.extend(inst_adds)
            planned_supersessions.extend(inst_supersessions)
            skipped_count += inst_skipped

        if same_day_conflicts:
            raise DataQualityError("; ".join(same_day_conflicts))

        if strict and quarantined:
            reasons = "; ".join(q.reason for q in quarantined[:5])
            raise DataQualityError(
                f"Strict ingestion rejected {len(quarantined)} invalid or "
                f"contradictory membership event(s) for {normalized_index.value}: {reasons}"
            )

        # Phase 2: Persist validated operations atomically only after full batch planning succeeds
        if planned_adds or planned_supersessions:
            with atomic_repository_transaction(self._constituent_repository):
                for entity in planned_adds:
                    self._constituent_repository.add(entity)
                for prior_id, replacement, superseded_at in planned_supersessions:
                    self._constituent_repository.supersede_and_add(
                        prior_id, replacement, superseded_at
                    )

        return IndexConstituentIngestionResult(
            index_code=normalized_index,
            received_count=len(raw_events),
            inserted_count=len(planned_adds),
            superseded_count=len(planned_supersessions),
            skipped_count=skipped_count,
            quarantined_count=len(quarantined),
            quarantined_events=tuple(quarantined),
        )

    def _validate_event(
        self,
        *,
        event: IndexMembershipEvent,
        expected_index: IndexCode,
        start_date: date | None,
        end_date: date | None,
        batch_recorded_at: datetime,
    ) -> _ValidatedEvent | QuarantinedIndexMembershipEvent:
        raw_index = (
            event.index_code.value
            if isinstance(event.index_code, IndexCode)
            else str(event.index_code)
        )
        raw_action = (
            event.action.value
            if isinstance(event.action, IndexMembershipAction)
            else str(event.action)
        )
        raw_symbol = str(event.symbol).strip().upper()
        raw_source = str(event.source).strip()
        raw_date = (
            event.effective_date
            if isinstance(event.effective_date, date)
            and not isinstance(event.effective_date, datetime)
            else None
        )

        def _reject(reason: str) -> QuarantinedIndexMembershipEvent:
            return QuarantinedIndexMembershipEvent(
                index_code=raw_index,
                symbol=raw_symbol,
                action=raw_action,
                effective_date=raw_date,
                source=raw_source,
                source_reference=event.source_reference,
                reason=reason,
                quarantined_at=batch_recorded_at,
            )

        try:
            ev_index = normalize_index_code(event.index_code)
        except (TypeError, ValueError) as exc:
            return _reject(f"Unsupported or invalid index_code: {exc}")

        if ev_index != expected_index:
            return _reject(
                f"Event index_code {ev_index.value!r} does not match target index {expected_index.value!r}"
            )

        try:
            action = (
                event.action
                if isinstance(event.action, IndexMembershipAction)
                else IndexMembershipAction(str(event.action).strip().lower())
            )
        except ValueError:
            return _reject(
                f"Unsupported membership action {event.action!r}; expected 'add' or 'remove'"
            )

        if raw_date is None:
            return _reject(
                f"Invalid effective_date {event.effective_date!r}; expected date instance"
            )

        if start_date is not None and raw_date < start_date:
            return _reject(f"effective_date {raw_date} is before start_date {start_date}")
        if end_date is not None and raw_date > end_date:
            return _reject(f"effective_date {raw_date} is after end_date {end_date}")

        if not raw_source:
            return _reject("Missing source provenance on membership event")

        ev_recorded_at = event.recorded_at if event.recorded_at is not None else batch_recorded_at
        if not isinstance(ev_recorded_at, datetime) or ev_recorded_at.tzinfo is None:
            return _reject("recorded_at must be a timezone-aware datetime")

        if not raw_symbol:
            return _reject("Empty symbol on membership event")

        try:
            symbol_vo = Symbol(raw_symbol)
            exch_vo = ExchangeCode(event.exchange_code)
        except ValueError as exc:
            return _reject(f"Invalid symbol or exchange_code: {exc}")

        instrument = self._instrument_repository.get_by_symbol(symbol_vo, exch_vo)
        if instrument is None:
            return _reject(f"Instrument not found in security master for {symbol_vo} on {exch_vo}")

        if event.isin is not None and str(instrument.isin) != event.isin.strip().upper():
            return _reject(
                f"ISIN mismatch for {symbol_vo}: event has {event.isin!r}, "
                f"security master has {str(instrument.isin)!r}"
            )

        return _ValidatedEvent(
            index_code=ev_index,
            instrument=instrument,
            action=action,
            effective_date=raw_date,
            source=raw_source,
            recorded_at=ev_recorded_at,
            source_reference=event.source_reference.strip() if event.source_reference else None,
        )

    def _plan_instrument_events(
        self,
        *,
        index_code: IndexCode,
        instrument_id: UUID,
        events: list[_ValidatedEvent],
        timeline: list[_TimelineEntry],
        quarantined: list[QuarantinedIndexMembershipEvent],
        batch_recorded_at: datetime,
    ) -> tuple[
        list[IndexConstituent],
        list[tuple[UUID, IndexConstituent, datetime]],
        int,
        list[str],
    ]:
        skipped_count = 0
        same_day_conflicts: list[str] = []
        idx = 0

        while idx < len(events):
            ev = events[idx]
            symbol_str = str(ev.instrument.symbol)

            if ev.action == IndexMembershipAction.ADD:
                d = ev.effective_date
                # Idempotent: already has a period starting on d
                if any(entry.entity.effective_from == d for entry in timeline):
                    skipped_count += 1
                    idx += 1
                    continue

                # Contradictory: currently active on date d
                active_on_d = next((e for e in timeline if e.entity.is_active_on(d)), None)
                if active_on_d is not None:
                    quarantined.append(
                        QuarantinedIndexMembershipEvent(
                            index_code=index_code.value,
                            symbol=symbol_str,
                            action=ev.action.value,
                            effective_date=d,
                            source=ev.source,
                            source_reference=ev.source_reference,
                            reason=(
                                f"Addition on {d} while {symbol_str} is already active "
                                f"since {active_on_d.entity.effective_from}"
                            ),
                            quarantined_at=batch_recorded_at,
                        )
                    )
                    idx += 1
                    continue

                # Check if there is a later existing/new period starting strictly after d
                future_entries = [e for e in timeline if e.entity.effective_from > d]
                earliest_future = (
                    min(e.entity.effective_from for e in future_entries) if future_entries else None
                )

                # Look ahead one step only to pair [ADD d, REMOVE r] when inserting prior to an existing period
                if earliest_future is not None:
                    next_ev = events[idx + 1] if idx + 1 < len(events) else None
                    if (
                        next_ev is not None
                        and next_ev.action == IndexMembershipAction.REMOVE
                        and d < next_ev.effective_date <= earliest_future
                    ):
                        paired_recorded = max(ev.recorded_at, next_ev.recorded_at)
                        paired_entity = IndexConstituent(
                            index_code=index_code,
                            instrument_id=instrument_id,
                            effective_from=d,
                            effective_to=next_ev.effective_date,
                            source=ev.source,
                            source_reference=ev.source_reference or next_ev.source_reference,
                            recorded_at=paired_recorded,
                        )
                        timeline.append(_TimelineEntry(entity=paired_entity, state="new"))
                        timeline.sort(key=lambda e: e.entity.effective_from)
                        idx += 2
                        continue

                    quarantined.append(
                        QuarantinedIndexMembershipEvent(
                            index_code=index_code.value,
                            symbol=symbol_str,
                            action=ev.action.value,
                            effective_date=d,
                            source=ev.source,
                            source_reference=ev.source_reference,
                            reason=(
                                f"Overlapping open-ended addition on {d} conflicts with later "
                                f"period starting {earliest_future}"
                            ),
                            quarantined_at=batch_recorded_at,
                        )
                    )
                    idx += 1
                    continue

                new_entry = _TimelineEntry(
                    entity=IndexConstituent(
                        index_code=index_code,
                        instrument_id=instrument_id,
                        effective_from=d,
                        effective_to=None,
                        source=ev.source,
                        source_reference=ev.source_reference,
                        recorded_at=ev.recorded_at,
                    ),
                    state="new",
                )
                timeline.append(new_entry)
                timeline.sort(key=lambda e: e.entity.effective_from)
                idx += 1
                continue

            # ev.action == REMOVE
            r = ev.effective_date
            # Idempotent: period already closes cleanly on r
            if any(entry.entity.effective_to == r for entry in timeline):
                skipped_count += 1
                idx += 1
                continue

            # Same-day conflict: incoming REMOVE on the exact effective_from of an active open period
            same_day_open = next(
                (
                    entry
                    for entry in timeline
                    if entry.entity.effective_from == r and entry.entity.effective_to is None
                ),
                None,
            )
            if same_day_open is not None:
                same_day_conflicts.append(
                    f"Same-day conflicting REMOVE on {r} matches active ADD effective_from "
                    f"for {symbol_str}"
                )
                idx += 1
                continue

            open_prior = next(
                (
                    entry
                    for entry in timeline
                    if entry.entity.effective_from < r and entry.entity.effective_to is None
                ),
                None,
            )
            if open_prior is not None:
                if open_prior.state == "new":
                    open_prior.entity = IndexConstituent(
                        constituent_id=open_prior.entity.constituent_id,
                        index_code=index_code,
                        instrument_id=instrument_id,
                        effective_from=open_prior.entity.effective_from,
                        effective_to=r,
                        source=open_prior.entity.source,
                        source_reference=open_prior.entity.source_reference or ev.source_reference,
                        recorded_at=max(open_prior.entity.recorded_at, ev.recorded_at),
                    )
                else:
                    # Existing open DB period closed later -> preserve history via bitemporal supersession
                    close_time = max(open_prior.entity.recorded_at, ev.recorded_at)
                    open_prior.prior_existing_id = open_prior.entity.constituent_id
                    open_prior.state = "replacement"
                    open_prior.entity = IndexConstituent(
                        index_code=index_code,
                        instrument_id=instrument_id,
                        effective_from=open_prior.entity.effective_from,
                        effective_to=r,
                        source=ev.source,
                        source_reference=ev.source_reference or open_prior.entity.source_reference,
                        recorded_at=close_time,
                    )
                idx += 1
                continue

            # Check if removing earlier than an already-closed end or duplicate removal after exit
            covering_closed = next(
                (
                    entry
                    for entry in timeline
                    if entry.entity.effective_from < r
                    and entry.entity.effective_to is not None
                    and r < entry.entity.effective_to
                ),
                None,
            )
            if covering_closed is not None:
                quarantined.append(
                    QuarantinedIndexMembershipEvent(
                        index_code=index_code.value,
                        symbol=symbol_str,
                        action=ev.action.value,
                        effective_date=r,
                        source=ev.source,
                        source_reference=ev.source_reference,
                        reason=(
                            f"Conflicting removal on {r}: period [{covering_closed.entity.effective_from}, "
                            f"{covering_closed.entity.effective_to}) already closes on "
                            f"{covering_closed.entity.effective_to}"
                        ),
                        quarantined_at=batch_recorded_at,
                    )
                )
            else:
                quarantined.append(
                    QuarantinedIndexMembershipEvent(
                        index_code=index_code.value,
                        symbol=symbol_str,
                        action=ev.action.value,
                        effective_date=r,
                        source=ev.source,
                        source_reference=ev.source_reference,
                        reason=f"Removal on {r} without an active prior addition for {symbol_str}",
                        quarantined_at=batch_recorded_at,
                    )
                )
            idx += 1

        # Build validated write plan without mutating repository yet
        planned_adds: list[IndexConstituent] = []
        planned_supersessions: list[tuple[UUID, IndexConstituent, datetime]] = []
        for entry in timeline:
            if entry.state == "new":
                if self._constituent_repository.has_overlap(
                    index_code,
                    instrument_id,
                    entry.entity.effective_from,
                    entry.entity.effective_to,
                ):
                    raise DataQualityError(
                        f"Overlapping membership period detected for {instrument_id}: "
                        f"[{entry.entity.effective_from}, {entry.entity.effective_to})"
                    )
                planned_adds.append(entry.entity)
            elif entry.state == "replacement":
                assert entry.prior_existing_id is not None
                planned_supersessions.append(
                    (entry.prior_existing_id, entry.entity, entry.entity.recorded_at)
                )

        return planned_adds, planned_supersessions, skipped_count, same_day_conflicts
