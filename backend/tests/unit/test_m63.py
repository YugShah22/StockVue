import json
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

from fastapi.testclient import TestClient
from scripts.refresh_fundamentals import refresh_batch

from app.api import fundamentals
from app.domain.entities.fundamental_record import FundamentalRecord
from app.infrastructure.database.session import get_db
from app.infrastructure.providers.fundamental_snapshots import (
    Member,
    Roster,
    SnapshotFundamentalsProvider,
)
from app.main import create_app
from app.services.fundamental_analysis import analyze
from app.services.fundamentals_ingestion import FundamentalsIngestionService

NOW = datetime(2026, 11, 3, tzinfo=UTC)
PERIODS = (
    (2026, 2, date(2026, 9, 30)),
    (2026, 1, date(2026, 6, 30)),
    (2025, 4, date(2026, 3, 31)),
    (2025, 3, date(2025, 12, 31)),
    (2025, 2, date(2025, 9, 30)),
)


def record(
    name: str,
    value: int,
    year: int | None,
    quarter: int | None,
    end: date,
) -> FundamentalRecord:
    return FundamentalRecord(
        UUID(int=1),
        end,
        name,
        Decimal(value),
        fiscal_year=year,
        fiscal_quarter=quarter,
        currency="INR",
        source_url="https://example.org/issuer/filing",
        observed_at=NOW,
        available_at=NOW,
        eps_basis="common-share-basis" if name == "diluted_eps" else None,
    )


def facts() -> list[FundamentalRecord]:
    rows = []
    for index, (year, quarter, end) in enumerate(PERIODS):
        values = {
            "revenue": 120 if index == 0 else 100,
            "net_income": 24 if index == 0 else 20,
            "diluted_eps": 6 if index == 0 else 5,
            "operating_profit": 30,
            "ebit": 20,
            "interest_expense": 5,
            "operating_cash_flow": 20,
            "capex": 10,
            "equity": 160 if index == 0 else 120,
            "capital_employed": 220 if index == 0 else 180,
            "ebitda": 25,
            "total_debt": 80,
            "current_assets": 120,
            "current_liabilities": 60,
        }
        rows.extend(record(name, value, year, quarter, end) for name, value in values.items())
    rows.append(record("market_cap", 840, None, None, date(2026, 11, 2)))
    rows.append(record("enterprise_value", 1000, None, None, date(2026, 11, 2)))
    return rows


def test_all_metrics_match_hand_calculations() -> None:
    result = analyze(facts(), "non_financial", NOW)
    expected = {
        "revenue_growth_yoy": "20",
        "revenue_growth_qoq": "20",
        "net_profit_growth_yoy": "20",
        "net_profit_growth_qoq": "20",
        "eps_growth_yoy": "20",
        "operating_profit_margin": "25",
        "net_profit_margin": "20",
        "roe": str(Decimal(84) / 140 * 100),
        "roce": "40",
        "debt_to_equity": "0.5",
        "current_ratio": "2",
        "interest_coverage": "4",
        "operating_cash_flow": "80",
        "free_cash_flow": "40",
        "pe_ratio": "10",
        "pb_ratio": "5.25",
        "ev_to_ebitda": "10",
    }
    assert {name: metric.value for name, metric in result.metrics.items()} == {
        name: Decimal(amount) for name, amount in expected.items()
    }
    assert result.metrics["current_ratio"].basis == "quarter"
    assert result.metrics["roe"].basis == "ttm"
    assert result.metrics["pe_ratio"].inputs[0].period_end == date(2026, 11, 2)
    assert result.assessment == "strong"
    assert result.last_updated_at == NOW


def test_incompatible_missing_nonfinite_and_sector_inputs() -> None:
    rows = [row for row in facts() if row.fiscal_quarter != 3]
    for row in rows:
        if row.fiscal_quarter == 2 and row.fiscal_year == 2025:
            if row.metric_name == "net_income":
                row.value = Decimal("-1")
            if row.metric_name == "diluted_eps":
                row.eps_basis = "different"
        if row.period_end == PERIODS[0][2]:
            if row.metric_name == "current_liabilities":
                row.value = Decimal(0)
            if row.metric_name == "total_debt":
                row.currency = "USD"
            if row.metric_name == "operating_profit":
                row.value = Decimal("NaN")
    result = analyze(rows, "non_financial", NOW)
    for name in (
        "net_profit_growth_yoy",
        "eps_growth_yoy",
        "current_ratio",
        "debt_to_equity",
        "operating_profit_margin",
        "pe_ratio",
        "free_cash_flow",
    ):
        assert result.metrics[name].status == "unavailable"
    assert result.assessment == "insufficient_data"
    financial = analyze(facts(), "financial", NOW)
    for name in ("roce", "interest_coverage", "free_cash_flow", "ev_to_ebitda", "current_ratio"):
        assert financial.metrics[name].status == "not_applicable"
    assert financial.metrics["pe_ratio"].value == 10
    assert financial.assessment == "strong"


def test_annual_calculation_and_point_in_time_revision_safety() -> None:
    values = [
        record("net_income", 50, 2026, None, date(2026, 3, 31)),
        record("equity", 300, 2026, None, date(2026, 3, 31)),
        record("equity", 200, 2025, None, date(2025, 3, 31)),
    ]
    result = analyze(values, "financial", NOW, historical=True)
    assert result.metrics["roe"].basis == "annual"
    assert result.metrics["roe"].value == 20
    unknown = replace(values[0], value=Decimal(100), available_at=None)
    future = replace(values[0], available_at=datetime(2026, 11, 4, tzinfo=UTC))
    for replacement in (unknown, future):
        result = analyze([replacement, *values[1:]], "financial", NOW, historical=True)
        assert result.metrics["roe"].value is None
    saved = FundamentalsIngestionService._preserve_pit_timestamps(
        existing=values[0], incoming=unknown
    )
    assert saved.available_at is None
    assert saved.revised_at is not None
    changed = replace(saved, available_at=NOW, revised_at=datetime(2026, 11, 4, tzinfo=UTC))
    assert (
        analyze([changed, *values[1:]], "financial", NOW, historical=True).metrics["roe"].value
        is None
    )


def test_snapshot_provider_preserves_units_and_unknown_availability(tmp_path: Path) -> None:
    instruments = Mock()
    instruments.get_by_id.return_value = SimpleNamespace(isin="IN0000000001")
    path = tmp_path / "IN0000000001.json"
    path.write_text(
        json.dumps(
            {
                "isin": "IN0000000001",
                "scope": "consolidated",
                "units": "unscaled",
                "observed_at": "2026-11-03T00:00:00Z",
                "facts": [
                    {
                        "metric": "revenue",
                        "value": "101.125",
                        "period_end": "2026-09-30",
                        "basis": "quarter",
                        "fiscal_year": 2026,
                        "fiscal_quarter": 2,
                        "currency": "INR",
                        "source_url": "https://example.org/filing",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    records = SnapshotFundamentalsProvider(instruments, tmp_path).get_fundamentals(
        UUID(int=1), date(2026, 1, 1), NOW.date()
    )
    assert len(records) == 1
    assert records[0].value == Decimal("101.125")
    assert records[0].currency == "INR"
    assert records[0].available_at is None
    assert records[0].observed_at == NOW


def roster() -> Roster:
    return Roster.model_validate(
        {
            "as_of": "2026-11-01",
            "source_url": "https://example.org/roster",
            "members": [
                {
                    "symbol": f"TEST{n}",
                    "isin": f"IN{n:010}",
                    "name": f"Test {n}",
                    "sector": "unknown",
                }
                for n in range(50)
            ],
        }
    )


def test_api_and_partial_batch_failure(monkeypatch, tmp_path: Path) -> None:
    selected = roster()
    attempted = []

    def refresh(member: Member, directory: Path) -> int:
        assert directory == tmp_path
        attempted.append(member.symbol)
        if member.symbol == "TEST0":
            raise OSError("Unavailable provider")
        return 1

    assert refresh_batch(selected, tmp_path, refresh) == 1
    assert len(attempted) == 50
    app = create_app()
    monkeypatch.setattr(
        fundamentals.PostgresInstrumentRepository, "get_by_symbol", lambda *_args: None
    )
    app.dependency_overrides[get_db] = lambda: None
    app.dependency_overrides[fundamentals.load_roster] = lambda: selected
    with TestClient(app) as client:
        batch = client.get("/api/v1/fundamentals/nifty50")
        assert batch.status_code == 200
        assert len(batch.json()["stocks"]) == 50
        stock = client.get("/api/v1/fundamentals/stocks/test0")
        assert stock.status_code == 200
        assert stock.json() == batch.json()["stocks"][0]
        assert stock.json()["metrics"]["pe_ratio"]["status"] == "unavailable"
        assert stock.json()["assessment"] == "insufficient_data"
        assert client.get("/api/v1/fundamentals/stocks/absent").status_code == 404
