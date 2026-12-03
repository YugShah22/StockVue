from collections.abc import Generator

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

import app.infrastructure.database.registry  # noqa: F401 - registers all ORM models
from app.core.config import settings
from app.infrastructure.database.base import Base
from app.infrastructure.database.session import engine as app_engine
from tests.integration.db_guard import (
    resolve_test_database_url,
    safe_create_all,
    safe_drop_all,
)


@pytest.fixture(scope="session")
def db_engine() -> Generator[Engine, None, None]:
    """Create an isolated test engine and build all tables once per session."""
    test_database_url = resolve_test_database_url(settings)
    engine = create_engine(
        test_database_url,
        pool_pre_ping=True,
    )
    created = False
    try:
        safe_create_all(
            engine,
            Base.metadata.create_all,
            dev_database_url=settings.database_url,
            app_engine=app_engine,
        )
        created = True
        yield engine
    finally:
        try:
            if created:
                safe_drop_all(
                    engine,
                    Base.metadata.drop_all,
                    dev_database_url=settings.database_url,
                    app_engine=app_engine,
                )
        finally:
            engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    """
    Provide a transactional session that rolls back after each test.
    Uses SQLAlchemy 2.x-compatible Session(bind=...) via join_transaction_mode.
    """
    connection = db_engine.connect()
    transaction = connection.begin()

    session = Session(bind=connection, join_transaction_mode="create_savepoint")

    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()
