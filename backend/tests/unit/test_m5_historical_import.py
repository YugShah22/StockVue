from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from scripts.ingest_historical import HistoricalYahooPrices, prepare_events, verify_target

from app.core.config import Environment
from app.core.exceptions import DataProviderError
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.index_code import IndexCode
from app.domain.enums.price_basis import PriceBasis
from app.infrastructure.providers.development.yfinance_market_data import YFinanceMarketDataProvider
from app.infrastructure.providers.index_constituents_csv import CsvIndexConstituentsProvider
from app.services.price_ingestion import PriceIngestionService


def test_pilot_membership_preserves_source_and_resolves_renamed_security() -> None:
    archive = Path(__file__).resolve().parents[2] / "scripts" / "m5_membership.csv"
    events = CsvIndexConstituentsProvider(archive).get_membership_events(IndexCode.NIFTY_50)
    prepared = prepare_events(events)
    assert len(prepared) == 4
    assert [event.symbol for event in prepared] == ["DIVISLAB", "LTM", "DIVISLAB", "LTM"]
    for raw, resolved in zip(events, prepared, strict=True):
        assert raw == replace(resolved, symbol=raw.symbol)
        assert raw.recorded_at is not None
        assert raw.recorded_at.date() < raw.effective_date
    assert prepared[-1].effective_date == date(2024, 9, 30)
    with pytest.raises(ValueError, match="closed membership"):
        prepare_events(events[:-1])
    with pytest.raises(ValueError, match="Symbol"):
        prepare_events([replace(events[0], symbol="LTM"), *events[1:]])
    with pytest.raises(ValueError, match="source"):
        prepare_events([replace(events[0], source_reference=None), *events[1:]])


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://localhost/stockvue_test",
        "postgresql+psycopg://example.org/stockvue",
        "postgresql+psycopg://localhost/stockvue?host=example.org",
        "sqlite:///stockvue",
    ],
)
def test_import_rejects_unsafe_database_urls(url: str) -> None:
    with pytest.raises(ValueError, match="local stockvue development database"):
        verify_target(Environment.DEVELOPMENT, url)


def test_import_requires_development_environment() -> None:
    url = "postgresql+psycopg://localhost/stockvue"
    verify_target(Environment.DEVELOPMENT, url)
    with pytest.raises(ValueError, match="local stockvue development database"):
        verify_target(Environment.PRODUCTION, url)


def test_yahoo_prices_compare_at_storage_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    value = Decimal("95.9400025")
    day = datetime(2022, 7, 27, tzinfo=UTC)
    bar = MarketBar(
        uuid4(),
        day,
        value,
        value,
        value,
        value,
        Decimal(20),
        price_basis=PriceBasis.SPLIT_ADJUSTED,
    )
    monkeypatch.setattr(YFinanceMarketDataProvider, "get_bars", Mock(return_value=[bar]))
    result = HistoricalYahooPrices(Mock()).get_bars(bar.instrument_id, day, day, "1d")
    rounded = Decimal("95.940003")
    assert result == [replace(bar, open=rounded, high=rounded, low=rounded, close=rounded)]


def test_empty_yahoo_history_records_failed_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(YFinanceMarketDataProvider, "get_bars", Mock(return_value=[]))
    runs = Mock()
    service = PriceIngestionService(Mock(), Mock(), HistoricalYahooPrices(Mock()), runs)
    day = datetime(2024, 1, 2, tzinfo=UTC)
    with pytest.raises(DataProviderError, match="No Yahoo daily bars"):
        service.ingest_bars(uuid4(), day, day, "1d")
    assert runs.save.call_args.args[0].status == "FAILED"


def test_rename_has_no_inclusive_history_overlap(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts import ingest_historical

    history = Mock()
    history.get_by_instrument_id.return_value = []
    instruments = Mock()
    instruments.get_by_symbol.return_value = Mock(isin="INE214T01019")
    for name, repo in (
        ("PostgresInstrumentHistoryRepository", history),
        ("PostgresInstrumentRepository", instruments),
        ("PostgresExchangeRepository", Mock()),
        ("PostgresMarketHolidayRepository", Mock()),
    ):
        monkeypatch.setattr(ingest_historical, name, Mock(return_value=repo))
    archive = Path(ingest_historical.__file__).with_name("m5_membership.csv")
    events = CsvIndexConstituentsProvider(archive).get_membership_events(IndexCode.NIFTY_50)
    ingest_historical.seed_security_master(Mock(), [e for e in events if e.symbol == "LTIM"])
    old, new = (call.args[0] for call in history.save.call_args_list)
    assert old.effective_to == date(2026, 2, 26)
    assert new.effective_from == date(2026, 2, 27)
