"""Unit tests verifying PostgreSQL integration test database isolation."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import Engine, create_engine
from sqlalchemy.engine.url import make_url

from app.core.config import Settings
from app.infrastructure.database import session as app_session
from app.infrastructure.database.base import Base
from tests.integration import conftest as integration_conftest
from tests.integration.db_guard import (
    IntegrationDatabaseConfigError,
    resolve_test_database_url,
    safe_create_all,
    safe_drop_all,
    validate_test_engine,
)

_DEV_URL = "postgresql+psycopg://stockvue:stockvue@localhost:5432/stockvue"
_TEST_URL = "postgresql+psycopg://stockvue:stockvue@localhost:5432/stockvue_test"


class TestSettingsTestDatabaseIsolation:
    def test_settings_defaults_test_database_url_to_none_without_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
        monkeypatch.setenv("DATABASE_URL", _DEV_URL)

        cfg = Settings(_env_file=None)  # type: ignore[call-arg]

        assert cfg.database_url == _DEV_URL
        assert cfg.test_database_url is None

    def test_settings_reads_explicit_test_database_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DATABASE_URL", _DEV_URL)
        monkeypatch.setenv("TEST_DATABASE_URL", _TEST_URL)

        cfg = Settings(_env_file=None)  # type: ignore[call-arg]

        assert cfg.test_database_url == _TEST_URL


class TestResolveTestDatabaseUrl:
    @pytest.mark.parametrize("bad_value", [None, "", "   "])
    def test_missing_test_database_url_fails_immediately(self, bad_value: str | None) -> None:
        cfg = Settings(_env_file=None, database_url=_DEV_URL, test_database_url=bad_value)  # type: ignore[call-arg]

        with pytest.raises(
            IntegrationDatabaseConfigError,
            match="TEST_DATABASE_URL is not configured",
        ):
            resolve_test_database_url(cfg)

    @pytest.mark.parametrize(
        "unsafe_url",
        [
            _DEV_URL,
            "postgresql://stockvue:stockvue@localhost:5432/stockvue",
            "postgresql+psycopg://stockvue:stockvue@127.0.0.1:5432/stockvue",
            "postgresql+psycopg://stockvue:stockvue@[::1]/stockvue",
        ],
    )
    def test_rejects_development_database_url_and_aliases(self, unsafe_url: str) -> None:
        cfg = Settings(_env_file=None, database_url=_DEV_URL, test_database_url=unsafe_url)  # type: ignore[call-arg]

        with pytest.raises(IntegrationDatabaseConfigError, match="database_url"):
            resolve_test_database_url(cfg)

    @pytest.mark.parametrize(
        "non_test_url",
        [
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/postgres",
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/stockdb",
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/production",
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/latest",
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/",
            "sqlite:///:memory:",
        ],
    )
    def test_rejects_non_test_designated_or_non_postgres_urls(self, non_test_url: str) -> None:
        cfg = Settings(_env_file=None, database_url=_DEV_URL, test_database_url=non_test_url)  # type: ignore[call-arg]

        with pytest.raises(IntegrationDatabaseConfigError):
            resolve_test_database_url(cfg)

    @pytest.mark.parametrize(
        "valid_url",
        [
            _TEST_URL,
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/test_stockvue",
            "postgresql+psycopg://stockvue:stockvue@localhost:5432/stockvue-test",
        ],
    )
    def test_accepts_explicit_test_database_urls(self, valid_url: str) -> None:
        cfg = Settings(_env_file=None, database_url=_DEV_URL, test_database_url=valid_url)  # type: ignore[call-arg]

        assert resolve_test_database_url(cfg) == valid_url


class TestDestructiveSchemaTeardownProtection:
    def test_safe_drop_all_refuses_development_database_engine(self) -> None:
        dev_engine = create_engine(_DEV_URL)
        drop_called = False

        def spy_drop(engine: Engine) -> None:
            nonlocal drop_called
            drop_called = True

        try:
            with pytest.raises(IntegrationDatabaseConfigError, match="same database"):
                safe_drop_all(
                    dev_engine,
                    spy_drop,
                    dev_database_url=_DEV_URL,
                    app_engine=app_session.engine,
                )
            assert drop_called is False
        finally:
            dev_engine.dispose()

    def test_safe_drop_all_refuses_application_engine_instance(self) -> None:
        drop_called = False

        def spy_drop(engine: Engine) -> None:
            nonlocal drop_called
            drop_called = True

        with pytest.raises(
            IntegrationDatabaseConfigError,
            match="never use the application database engine",
        ):
            safe_drop_all(
                app_session.engine,
                spy_drop,
                dev_database_url=_DEV_URL,
                app_engine=app_session.engine,
            )

        assert drop_called is False

    def test_safe_create_all_refuses_non_test_database_engine(self) -> None:
        prod_engine = create_engine("postgresql+psycopg://stockvue:stockvue@localhost:5432/stockdb")
        create_called = False

        def spy_create(engine: Engine) -> None:
            nonlocal create_called
            create_called = True

        try:
            with pytest.raises(
                IntegrationDatabaseConfigError,
                match="explicitly designate a test database",
            ):
                safe_create_all(
                    prod_engine,
                    spy_create,
                    dev_database_url=_DEV_URL,
                    app_engine=app_session.engine,
                )
            assert create_called is False
        finally:
            prod_engine.dispose()

    def test_validate_test_engine_accepts_isolated_test_engine(self) -> None:
        test_engine = create_engine(_TEST_URL)
        try:
            validate_test_engine(
                test_engine,
                dev_database_url=_DEV_URL,
                app_engine=app_session.engine,
            )
        finally:
            test_engine.dispose()

    def test_db_engine_fixture_never_falls_back_to_development_database(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_settings = Settings(_env_file=None, database_url=_DEV_URL, test_database_url=None)  # type: ignore[call-arg]
        monkeypatch.setattr(integration_conftest, "settings", fake_settings)

        create_called = False
        drop_called = False

        def spy_create(bind: Any) -> None:
            nonlocal create_called
            create_called = True

        def spy_drop(bind: Any) -> None:
            nonlocal drop_called
            drop_called = True

        monkeypatch.setattr(Base.metadata, "create_all", spy_create)
        monkeypatch.setattr(Base.metadata, "drop_all", spy_drop)

        gen = integration_conftest.db_engine.__wrapped__()  # type: ignore[attr-defined]
        with pytest.raises(IntegrationDatabaseConfigError):
            next(gen)

        assert create_called is False
        assert drop_called is False

    def test_db_engine_fixture_uses_test_database_url_and_guards_create_and_drop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url=_DEV_URL,
            test_database_url=_TEST_URL,
        )
        monkeypatch.setattr(integration_conftest, "settings", fake_settings)

        events: list[tuple[str, str | None]] = []

        def spy_create(bind: Engine) -> None:
            events.append(("create_all", bind.url.database))

        def spy_drop(bind: Engine) -> None:
            events.append(("drop_all", bind.url.database))

        monkeypatch.setattr(Base.metadata, "create_all", spy_create)
        monkeypatch.setattr(Base.metadata, "drop_all", spy_drop)

        gen = integration_conftest.db_engine.__wrapped__()  # type: ignore[attr-defined]
        engine = next(gen)
        try:
            assert engine is not app_session.engine
            assert engine.url.database == "stockvue_test"
            assert make_url(_DEV_URL).database != engine.url.database
        finally:
            with pytest.raises(StopIteration):
                next(gen)

        assert events == [("create_all", "stockvue_test"), ("drop_all", "stockvue_test")]
