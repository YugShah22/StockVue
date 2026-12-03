"""Integration tests confirming live sessions connect only to the test database."""

from __future__ import annotations

from sqlalchemy import Engine, text
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session

from app.core.config import settings
from app.infrastructure.database.session import engine as app_engine


def test_integration_session_uses_isolated_test_database(
    db_engine: Engine,
    db_session: Session,
) -> None:
    assert settings.test_database_url is not None
    expected_test_db = make_url(settings.test_database_url).database
    dev_db = make_url(settings.database_url).database

    assert db_engine is not app_engine
    assert db_engine.url.database == expected_test_db
    assert db_engine.url.database != dev_db

    current_db: str = db_session.execute(text("SELECT current_database()")).scalar_one()
    assert current_db == expected_test_db
    assert current_db != dev_db
