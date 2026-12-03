"""Shared savepoint transaction safety and IngestionRun lifecycle helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.domain.entities.ingestion_run import IngestionRun
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository


@contextmanager
def atomic_repository_transaction(*repositories: object) -> Iterator[None]:
    """Wrap repository writes in PostgreSQL savepoint(s) when backed by SQLAlchemy ``Session``.

    When repositories are mocks or pure in-memory implementations without a live
    SQLAlchemy ``Session``, this acts as a transparent no-op context manager.
    When backed by SQLAlchemy ``Session``, nested savepoints guarantee that a
    partial write failure rolls back cleanly without aborting the outer session
    transaction, allowing failure audit records to persist safely.
    """
    sessions: list[Session] = []
    seen_ids: set[int] = set()
    for repo in repositories:
        if repo is None:
            continue
        sess = getattr(repo, "session", None)
        if isinstance(sess, Session) and id(sess) not in seen_ids:
            seen_ids.add(id(sess))
            sessions.append(sess)

    if not sessions:
        yield
        return

    with ExitStack() as stack:
        for sess in sessions:
            stack.enter_context(sess.begin_nested())
        yield


def finalize_ingestion_run_success(
    repository: IngestionRunRepository | None,
    run: IngestionRun,
    *,
    received_count: int,
    inserted_count: int = 0,
    updated_count: int = 0,
    skipped_count: int = 0,
    quarantined_count: int = 0,
    warning_summary: str | None = None,
) -> None:
    """Finalize and persist a completed or partially failed ``IngestionRun``."""
    if repository is None:
        return

    completed_at = datetime.now(UTC)
    if completed_at < run.started_at:
        completed_at = run.started_at

    run.completed_at = completed_at
    run.received_count = received_count
    run.inserted_count = inserted_count
    run.updated_count = updated_count
    run.skipped_count = skipped_count
    run.quarantined_count = quarantined_count
    if quarantined_count > 0:
        run.status = "PARTIALLY_FAILED"
        run.error_message = (
            warning_summary
            or f"{quarantined_count} record(s) quarantined or rejected during ingestion."
        )
    else:
        run.status = "SUCCESS"
        run.error_message = None

    repository.save(run)


def finalize_ingestion_run_failure(
    repository: IngestionRunRepository | None,
    run: IngestionRun,
    exc: BaseException,
    *,
    received_count: int | None = None,
    quarantined_count: int | None = None,
) -> None:
    """Finalize and persist a failed ``IngestionRun`` cleanly."""
    if repository is None:
        return

    completed_at = datetime.now(UTC)
    if completed_at < run.started_at:
        completed_at = run.started_at

    run.status = "FAILED"
    run.completed_at = completed_at
    if received_count is not None:
        run.received_count = received_count
    if quarantined_count is not None:
        run.quarantined_count = quarantined_count
    run.error_message = str(exc) or exc.__class__.__name__
    repository.save(run)
