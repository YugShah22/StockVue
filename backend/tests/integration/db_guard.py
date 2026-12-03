"""Safety guards ensuring PostgreSQL integration tests remain strictly isolated."""

from __future__ import annotations

import re
from collections.abc import Callable

from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import URL, make_url

from app.core.config import Settings

_TEST_DB_NAME_PATTERN = re.compile(r"(?:^|[_-])test(?:[_-]|$)", re.IGNORECASE)
_LOCAL_HOST_ALIASES = frozenset({"", "localhost", "127.0.0.1", "::1"})


class IntegrationDatabaseConfigError(RuntimeError):
    """Raised when integration test database configuration is missing or unsafe."""


def _normalize_endpoint(url: URL) -> tuple[str, int, str]:
    """Normalize host aliases, default port, and database name for equality comparison."""
    host = (url.host or "").strip().lower()
    norm_host = "localhost" if host in _LOCAL_HOST_ALIASES else host
    port = url.port if url.port is not None else 5432
    db_name = (url.database or "").strip()
    return norm_host, port, db_name


def validate_test_url_object(test_url: URL, *, dev_database_url: str) -> URL:
    """Validate that a parsed SQLAlchemy URL explicitly targets an isolated test database."""
    if test_url.get_backend_name() != "postgresql":
        raise IntegrationDatabaseConfigError(
            f"Refusing to run PostgreSQL integration tests on backend "
            f"{test_url.get_backend_name()!r}; expected 'postgresql'."
        )

    db_name = (test_url.database or "").strip()
    if not db_name:
        raise IntegrationDatabaseConfigError(
            "Refusing to run integration tests: TEST_DATABASE_URL does not specify a database name."
        )

    try:
        dev_url = make_url(dev_database_url)
    except Exception as exc:
        raise IntegrationDatabaseConfigError(
            "Cannot verify isolation because application database_url is invalid."
        ) from exc

    if _normalize_endpoint(test_url) == _normalize_endpoint(dev_url):
        raise IntegrationDatabaseConfigError(
            f"Refusing to run integration tests: TEST_DATABASE_URL targets the same database "
            f"({db_name!r}) as application database_url."
        )

    if not _TEST_DB_NAME_PATTERN.search(db_name):
        raise IntegrationDatabaseConfigError(
            f"Refusing to run integration tests against database {db_name!r}: "
            "database name must explicitly designate a test database "
            "(for example, 'stockvue_test' or 'test_stockvue')."
        )

    return test_url


def resolve_test_database_url(settings_obj: Settings) -> str:
    """Return a validated integration-test database URL or fail loudly without fallback."""
    raw_url = settings_obj.test_database_url
    if raw_url is None or not isinstance(raw_url, str) or not raw_url.strip():
        raise IntegrationDatabaseConfigError(
            "TEST_DATABASE_URL is not configured. Set TEST_DATABASE_URL to a dedicated "
            "disposable PostgreSQL test database (for example, "
            "'postgresql+psycopg://stockvue:stockvue@localhost:5432/stockvue_test'). "
            "Integration tests never fall back to database_url."
        )

    stripped = raw_url.strip()
    try:
        parsed_test_url = make_url(stripped)
    except Exception as exc:
        raise IntegrationDatabaseConfigError(
            "TEST_DATABASE_URL is not a valid SQLAlchemy database URL."
        ) from exc

    if stripped == settings_obj.database_url.strip():
        raise IntegrationDatabaseConfigError(
            "Refusing to run integration tests: TEST_DATABASE_URL matches application database_url."
        )

    validate_test_url_object(parsed_test_url, dev_database_url=settings_obj.database_url)
    return stripped


def validate_test_engine(
    engine: Engine,
    *,
    dev_database_url: str,
    app_engine: Engine | None = None,
) -> None:
    """Validate an Engine instance before executing create_all() or drop_all()."""
    if app_engine is not None and engine is app_engine:
        raise IntegrationDatabaseConfigError(
            "Refusing destructive schema operation: integration tests must never use the "
            "application database engine."
        )

    validate_test_url_object(engine.url, dev_database_url=dev_database_url)


def safe_create_all(
    engine: Engine,
    create_fn: Callable[[Engine], None],
    *,
    dev_database_url: str,
    app_engine: Engine | None = None,
) -> None:
    """Validate test-database isolation, then execute schema creation."""
    validate_test_engine(engine, dev_database_url=dev_database_url, app_engine=app_engine)
    create_fn(engine)


def safe_drop_all(
    engine: Engine,
    drop_fn: Callable[[Engine], None],
    *,
    dev_database_url: str,
    app_engine: Engine | None = None,
) -> None:
    """Validate test-database isolation, then execute destructive schema teardown."""
    validate_test_engine(engine, dev_database_url=dev_database_url, app_engine=app_engine)
    drop_fn(engine)
