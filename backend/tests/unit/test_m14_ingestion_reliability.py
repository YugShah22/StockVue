"""M1.4 Data Ingestion Reliability Unit & Regression Tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from email.utils import format_datetime
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import (
    DataProviderError,
    DataQualityError,
    InstrumentNotFoundError,
    ProviderAuthError,
    ProviderRateLimitError,
    RepositoryError,
    TransientProviderError,
)
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.fundamental_record import FundamentalRecord
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.entities.instrument import Instrument
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.asset_type import AssetType
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.providers.corporate_actions import RawCorporateActionEvent
from app.domain.providers.index_constituents import IndexMembershipEvent
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.providers.development.yfinance_corporate_actions import (
    YFinanceCorporateActionsProvider,
)
from app.infrastructure.providers.development.yfinance_fundamentals import (
    YFinanceFundamentalsProvider,
)
from app.infrastructure.providers.development.yfinance_market_data import (
    YFinanceMarketDataProvider,
)
from app.services.corporate_action_ingestion import CorporateActionIngestionService
from app.services.fundamentals_ingestion import FundamentalsIngestionService
from app.services.index_constituent_ingestion import IndexConstituentIngestionService
from app.services.price_ingestion import PriceIngestionService
from app.services.retry import (
    RetryPolicy,
    compute_retry_delay,
    execute_with_retry,
    is_retryable_provider_error,
)


class _InMemoryRunRepo(IngestionRunRepository):
    def __init__(self) -> None:
        self.runs: list[IngestionRun] = []

    def get_by_id(self, run_id: UUID) -> IngestionRun | None:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def get_by_instrument(self, instrument_id: UUID, limit: int = 50) -> list[IngestionRun]:
        return [r for r in self.runs if r.instrument_id == instrument_id][:limit]

    def get_latest_run(
        self,
        ingestion_type: str,
        instrument_id: UUID | None = None,
    ) -> IngestionRun | None:
        matched = [
            r
            for r in self.runs
            if r.ingestion_type == ingestion_type
            and (instrument_id is None or r.instrument_id == instrument_id)
        ]
        return matched[-1] if matched else None

    def save(self, run: IngestionRun) -> None:
        idx = next((i for i, r in enumerate(self.runs) if r.run_id == run.run_id), None)
        if idx is None:
            self.runs.append(run)
        else:
            self.runs[idx] = run


def _make_bar(inst_id: UUID, ts: datetime, close: str = "100.0") -> MarketBar:
    c = Decimal(close)
    return MarketBar(
        instrument_id=inst_id,
        timestamp=ts,
        open=c,
        high=c + Decimal("2"),
        low=c - Decimal("2"),
        close=c,
        volume=Decimal("1000"),
    )


def _make_instrument(symbol: str = "RELIANCE") -> Instrument:
    return Instrument(
        instrument_id=uuid4(),
        company_id=uuid4(),
        isin=ISIN("INE002A01018"),
        symbol=Symbol(symbol),
        asset_type=AssetType.EQUITY,
        status=InstrumentStatus.ACTIVE,
        exchange_code=ExchangeCode("NSE"),
    )


class _FakeHttpResponse:
    def __init__(self, status_code: int, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.headers = headers or {}


class _FakeHttpError(Exception):
    def __init__(self, message: str, response: _FakeHttpResponse) -> None:
        super().__init__(message)
        self.response = response


# ---------------------------------------------------------------------------
# 1. Retry Policy, HTTP Error Classification & Retry-After Handling
# ---------------------------------------------------------------------------


class TestRetryPolicyAndProviderErrorClassification:
    def test_transient_retry_with_exponential_backoff_and_max_delay(self) -> None:
        policy = RetryPolicy(
            max_attempts=4,
            initial_delay_seconds=1.5,
            backoff_multiplier=2.0,
            max_delay_seconds=4.0,
        )
        delays: list[float] = []
        attempts = 0

        def flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 4:
                raise TransientProviderError("503 Service Unavailable", status_code=503)
            return "ok"

        result = execute_with_retry(flaky, policy=policy, sleep=delays.append)
        assert result == "ok"
        assert attempts == 4
        # 1.5 * 2^0 = 1.5, 1.5 * 2^1 = 3.0, min(1.5 * 2^2 = 6.0, 4.0) = 4.0
        assert delays == [1.5, 3.0, 4.0]

    def test_exhausted_retries_raises_last_transient_exception(self) -> None:
        policy = RetryPolicy(
            max_attempts=3,
            initial_delay_seconds=0.5,
            backoff_multiplier=2.0,
            max_delay_seconds=5.0,
        )
        delays: list[float] = []
        calls = 0

        def always_timeout() -> None:
            nonlocal calls
            calls += 1
            raise TimeoutError("Read timed out")

        with pytest.raises(TimeoutError, match="Read timed out"):
            execute_with_retry(always_timeout, policy=policy, sleep=delays.append)

        assert calls == 3
        assert delays == [0.5, 1.0]

    @pytest.mark.parametrize(
        "exc",
        [
            ProviderAuthError("invalid credentials"),
            DataQualityError("bad timestamp"),
            InstrumentNotFoundError("missing instrument"),
            DataProviderError("400 Bad Request"),
            RepositoryError("db integrity failure"),
            ValueError("invalid arg"),
        ],
    )
    def test_non_retryable_errors_fail_immediately_without_sleep(self, exc: Exception) -> None:
        policy = RetryPolicy(max_attempts=4, initial_delay_seconds=1.0, max_delay_seconds=10.0)
        delays: list[float] = []
        calls = 0

        def fail_once() -> None:
            nonlocal calls
            calls += 1
            raise exc

        assert is_retryable_provider_error(exc) is False
        with pytest.raises(type(exc)):
            execute_with_retry(fail_once, policy=policy, sleep=delays.append)

        assert calls == 1
        assert delays == []

    def test_http_429_and_retry_after_header_and_date_handling(self) -> None:
        policy = RetryPolicy(
            max_attempts=3,
            initial_delay_seconds=1.0,
            backoff_multiplier=2.0,
            max_delay_seconds=10.0,
        )
        exc_num = ProviderRateLimitError("rate limited", retry_after=4.5)
        assert compute_retry_delay(1, exc_num, policy) == 4.5

        # Excessive Retry-After header is capped by max_delay_seconds
        exc_huge = _FakeHttpError(
            "429 Too Many Requests", _FakeHttpResponse(429, {"Retry-After": "999"})
        )
        exc_wrapped = ProviderRateLimitError("rate limit")
        exc_wrapped.__cause__ = exc_huge
        assert compute_retry_delay(1, exc_wrapped, policy) == 10.0

        # HTTP-date Retry-After parses cleanly and respects cap
        future_http_date = format_datetime(datetime.now(UTC) + timedelta(seconds=3), usegmt=True)
        exc_date = _FakeHttpError(
            "429",
            _FakeHttpResponse(429, {"Retry-After": future_http_date}),
        )
        exc_rate_date = ProviderRateLimitError("rate limit")
        exc_rate_date.__cause__ = exc_date
        delay_date = compute_retry_delay(1, exc_rate_date, policy)
        assert 1.0 <= delay_date <= 4.0

    def test_yfinance_providers_classify_auth_429_and_5xx(self) -> None:
        inst_repo = MagicMock()
        inst_id = uuid4()
        inst_repo.get_by_id.return_value = MagicMock(symbol="RELIANCE", exchange_code="NSE")

        with patch(
            "app.infrastructure.providers.development.yfinance_market_data.yf.Ticker"
        ) as md_t:
            md_t.return_value.history.side_effect = _FakeHttpError(
                "Too Many Requests",
                _FakeHttpResponse(429, {"Retry-After": "6"}),
            )
            with pytest.raises(ProviderRateLimitError) as exc_429:
                YFinanceMarketDataProvider(inst_repo).get_bars(
                    inst_id,
                    datetime(2026, 1, 1, tzinfo=UTC),
                    datetime(2026, 1, 2, tzinfo=UTC),
                    "1d",
                )
            assert exc_429.value.retry_after == 6.0

        with patch(
            "app.infrastructure.providers.development.yfinance_fundamentals.yf.Ticker"
        ) as f_t:
            f_t.return_value.get_income_stmt.side_effect = _FakeHttpError(
                "Service Unavailable",
                _FakeHttpResponse(503, {"Retry-After": "3"}),
            )
            with pytest.raises(TransientProviderError) as exc_503:
                YFinanceFundamentalsProvider(inst_repo).get_fundamentals(
                    inst_id, date(2026, 1, 1), date(2026, 12, 31)
                )
            assert exc_503.value.retry_after == 3.0
            assert exc_503.value.status_code == 503

        with patch(
            "app.infrastructure.providers.development.yfinance_corporate_actions.yf.Ticker"
        ) as ca_t:
            type(ca_t.return_value).splits = property(
                lambda _: (_ for _ in ()).throw(
                    _FakeHttpError("Unauthorized", _FakeHttpResponse(401))
                )
            )
            with pytest.raises(ProviderAuthError):
                YFinanceCorporateActionsProvider(inst_repo).get_corporate_actions(
                    inst_id, date(2026, 1, 1), date(2026, 12, 31)
                )


# ---------------------------------------------------------------------------
# 2. All 4 Ingestion Services: Retries, Partial Handling, Status & PIT Safety
# ---------------------------------------------------------------------------


class TestAllIngestionServicesReliability:
    def test_price_ingestion_retries_transient_error_and_records_run(self) -> None:
        inst_id = uuid4()
        start = datetime(2026, 9, 1, 9, 15, tzinfo=UTC)
        end = datetime(2026, 9, 2, 9, 15, tzinfo=UTC)
        bar = _make_bar(inst_id, start)

        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)
        bar_repo = MagicMock()
        bar_repo.get_bars.return_value = []
        run_repo = _InMemoryRunRepo()

        provider = MagicMock()
        provider.get_bars.side_effect = [
            ProviderRateLimitError("429", retry_after=2.0),
            [bar],
        ]

        delays: list[float] = []
        svc = PriceIngestionService(
            instrument_repository=inst_repo,
            market_bar_repository=bar_repo,
            market_data_provider=provider,
            ingestion_run_repository=run_repo,
            retry_policy=RetryPolicy(
                max_attempts=3, initial_delay_seconds=0.5, max_delay_seconds=10.0
            ),
            sleep=delays.append,
        )

        res = svc.ingest_bars(inst_id, start, end, "1d")
        assert res.inserted_count == 1
        assert delays == [2.0]
        assert provider.get_bars.call_count == 2
        latest = run_repo.get_latest_run("price", inst_id)
        assert latest is not None
        assert latest.status == "SUCCESS"
        assert latest.quarantined_count == 0

    def test_price_ingestion_mixed_valid_and_invalid_marks_partially_failed(self) -> None:
        inst_id = uuid4()
        start = datetime(2026, 9, 1, 9, 15, tzinfo=UTC)
        end = datetime(2026, 9, 5, 9, 15, tzinfo=UTC)
        valid_bar = _make_bar(inst_id, start)
        bad_wrong_inst = _make_bar(uuid4(), start + timedelta(days=1))
        bad_out_of_range = _make_bar(inst_id, end + timedelta(days=10))

        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)
        bar_repo = MagicMock()
        bar_repo.get_bars.return_value = []
        run_repo = _InMemoryRunRepo()
        provider = MagicMock()
        provider.get_bars.return_value = [valid_bar, bad_wrong_inst, bad_out_of_range]

        svc = PriceIngestionService(inst_repo, bar_repo, provider, run_repo)
        res = svc.ingest_bars(inst_id, start, end, "1d", quarantine_invalid=True)

        assert res.received_count == 3
        assert res.inserted_count == 1
        assert res.quarantined_count == 2
        assert len(res.rejected_bars) == 2
        bar_repo.upsert_bars.assert_called_once_with([valid_bar])
        latest = run_repo.get_latest_run("price", inst_id)
        assert latest is not None
        assert latest.status == "PARTIALLY_FAILED"
        assert latest.quarantined_count == 2
        assert latest.error_message is not None

    def test_fundamentals_ingestion_retries_preserves_pit_and_handles_partial(self) -> None:
        inst_id = uuid4()
        t_earlier = datetime(2026, 4, 15, 10, 0, tzinfo=UTC)
        t_known = datetime(2026, 5, 10, 10, 0, tzinfo=UTC)

        existing = FundamentalRecord(
            instrument_id=inst_id,
            period_end=date(2026, 3, 31),
            metric_name="revenue",
            value=Decimal("1000"),
            fiscal_year=2026,
            fiscal_quarter=None,
            available_at=t_known,
            published_at=t_known,
        )
        # Re-imported revision with EARLIER available_at must NOT backdate known availability!
        incoming_revision = FundamentalRecord(
            instrument_id=inst_id,
            period_end=date(2026, 3, 31),
            metric_name="revenue",
            value=Decimal("1050"),
            fiscal_year=2026,
            fiscal_quarter=None,
            available_at=t_earlier,
            published_at=None,
        )
        bad_wrong_inst = FundamentalRecord(
            instrument_id=uuid4(),
            period_end=date(2026, 3, 31),
            metric_name="ebitda",
            value=Decimal("500"),
            fiscal_year=2026,
        )

        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)
        fund_repo = MagicMock()
        fund_repo.get_by_instrument_and_period.return_value = [existing]
        run_repo = _InMemoryRunRepo()

        provider = MagicMock()
        provider.get_fundamentals.side_effect = [
            ConnectionError("connection reset by peer"),
            [incoming_revision, bad_wrong_inst],
        ]

        delays: list[float] = []
        svc = FundamentalsIngestionService(
            inst_repo,
            fund_repo,
            provider,
            ingestion_run_repository=run_repo,
            retry_policy=RetryPolicy(
                max_attempts=3, initial_delay_seconds=0.25, max_delay_seconds=5.0
            ),
            sleep=delays.append,
        )

        res = svc.ingest(inst_id, date(2026, 1, 1), date(2026, 12, 31), quarantine_invalid=True)
        assert delays == [0.25]
        assert res.updated_count == 1
        assert res.quarantined_count == 1
        saved = fund_repo.save.call_args[0][0]
        assert saved.available_at == t_known  # Never backdated to t_earlier!
        assert saved.published_at == t_known  # Never wiped to None!

        latest = run_repo.get_latest_run("fundamentals", inst_id)
        assert latest is not None
        assert latest.status == "PARTIALLY_FAILED"
        assert latest.quarantined_count == 1

    def test_corporate_action_and_index_constituent_retries_and_partial_status(self) -> None:
        inst = _make_instrument("RELIANCE")
        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = inst
        inst_repo.get_by_symbol.return_value = inst

        ca_repo = MagicMock()
        ca_repo.get_by_instrument.return_value = []
        q_repo = MagicMock()
        q_repo.get_by_instrument.return_value = []
        run_repo = _InMemoryRunRepo()

        ca_provider = MagicMock()
        ca_provider.get_corporate_actions.side_effect = [
            TransientProviderError("502 Bad Gateway", status_code=502),
            [
                RawCorporateActionEvent(
                    instrument_id=inst.instrument_id,
                    raw_type="split",
                    execution_date=date(2026, 2, 1),
                    value=Decimal("2"),
                ),
                RawCorporateActionEvent(
                    instrument_id=inst.instrument_id,
                    raw_type="demerger",
                    execution_date=date(2026, 3, 1),
                    value=Decimal("1"),
                    description="Demerger",
                ),
            ],
        ]
        delays_ca: list[float] = []
        ca_svc = CorporateActionIngestionService(
            inst_repo,
            ca_repo,
            ca_provider,
            quarantined_action_repository=q_repo,
            ingestion_run_repository=run_repo,
            retry_policy=RetryPolicy(
                max_attempts=3, initial_delay_seconds=0.1, max_delay_seconds=1.0
            ),
            sleep=delays_ca.append,
        )
        ca_res = ca_svc.ingest(inst.instrument_id, date(2026, 1, 1), date(2026, 12, 31))
        assert ca_res.inserted_count == 1
        assert ca_res.quarantined_count == 1
        assert delays_ca == [0.1]
        ca_run = run_repo.get_latest_run("corporate_actions", inst.instrument_id)
        assert ca_run is not None
        assert ca_run.status == "PARTIALLY_FAILED"
        assert ca_run.quarantined_count == 1
        assert ca_run.skipped_count == 0

        # IndexConstituentIngestionService retry + PARTIALLY_FAILED audit on missing instrument
        idx_repo = MagicMock()
        idx_repo.get_for_instrument.return_value = []
        idx_repo.has_overlap.return_value = False
        idx_provider = MagicMock()
        idx_provider.get_membership_events.side_effect = [
            TimeoutError("timeout"),
            [
                IndexMembershipEvent("NIFTY_50", "RELIANCE", "add", date(2020, 1, 1), "NSE"),
                IndexMembershipEvent("NIFTY_50", "UNKNOWN_SYM", "add", date(2020, 1, 1), "NSE"),
            ],
        ]

        def get_by_sym(sym: Symbol, _exch: ExchangeCode) -> Instrument | None:
            return inst if str(sym) == "RELIANCE" else None

        inst_repo.get_by_symbol.side_effect = get_by_sym
        delays_idx: list[float] = []
        idx_svc = IndexConstituentIngestionService(
            inst_repo,
            idx_repo,
            constituents_provider=idx_provider,
            ingestion_run_repository=run_repo,
            retry_policy=RetryPolicy(
                max_attempts=3, initial_delay_seconds=0.2, max_delay_seconds=1.0
            ),
            sleep=delays_idx.append,
        )
        idx_res = idx_svc.ingest(IndexCode.NIFTY_50)
        assert idx_res.inserted_count == 1
        assert idx_res.quarantined_count == 1
        assert delays_idx == [0.2]
        idx_run = run_repo.get_latest_run("index_constituents")
        assert idx_run is not None
        assert idx_run.status == "PARTIALLY_FAILED"
        assert idx_run.quarantined_count == 1
        assert idx_run.skipped_count == 0

    def test_ingestion_run_entity_accepts_new_statuses_and_quarantined_count(self) -> None:
        now = datetime.now(UTC)
        run = IngestionRun(
            ingestion_type="price",
            started_at=now,
            completed_at=now,
            status="partially_failed",
            received_count=5,
            inserted_count=3,
            quarantined_count=2,
            error_message="2 invalid bars",
        )
        assert run.status == "PARTIALLY_FAILED"
        assert run.quarantined_count == 2
        with pytest.raises(ValueError, match="quarantined_count cannot be negative"):
            IngestionRun(ingestion_type="price", started_at=now, quarantined_count=-1)

        # Ensure CorporateAction type import remains covered if tested with mixed inputs
        assert isinstance(CorporateActionType.SPLIT.value, str)
        assert isinstance(
            CorporateAction(
                uuid4(), CorporateActionType.SPLIT, date(2026, 1, 1), Decimal("2")
            ).instrument_id,
            UUID,
        )

    def test_fundamentals_restatement_preserves_available_at_ge_published_at_invariant(
        self,
    ) -> None:
        """Restatement advancing published_at must keep available_at >= published_at."""
        inst_id = uuid4()
        t1 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
        t2 = datetime(2026, 5, 10, 10, 0, tzinfo=UTC)

        existing = FundamentalRecord(
            instrument_id=inst_id,
            period_end=date(2026, 3, 31),
            metric_name="revenue",
            value=Decimal("1000"),
            fiscal_year=2026,
            fiscal_quarter=None,
            published_at=t1,
            available_at=t1,
        )
        restatement = FundamentalRecord(
            instrument_id=inst_id,
            period_end=date(2026, 3, 31),
            metric_name="revenue",
            value=Decimal("1025"),
            fiscal_year=2026,
            fiscal_quarter=None,
            published_at=t2,
            available_at=None,
        )

        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = MagicMock(instrument_id=inst_id)
        fund_repo = MagicMock()
        fund_repo.get_by_instrument_and_period.return_value = [existing]
        provider = MagicMock()
        provider.get_fundamentals.return_value = [restatement]

        svc = FundamentalsIngestionService(inst_repo, fund_repo, provider)
        res = svc.ingest(inst_id, date(2026, 1, 1), date(2026, 12, 31))
        assert res.updated_count == 1
        saved = fund_repo.save.call_args[0][0]
        assert saved.published_at == t2
        assert saved.available_at == t2
        assert saved.available_at >= saved.published_at

    def test_missing_instrument_fails_before_creating_running_run_record(self) -> None:
        """Missing instrument_id must raise InstrumentNotFoundError with zero orphan RUNNING runs."""
        missing_id = uuid4()
        inst_repo = MagicMock()
        inst_repo.get_by_id.return_value = None
        run_repo = _InMemoryRunRepo()

        p_svc = PriceIngestionService(inst_repo, MagicMock(), MagicMock(), run_repo)
        with pytest.raises(InstrumentNotFoundError):
            p_svc.ingest_bars(
                missing_id,
                datetime(2026, 1, 1, tzinfo=UTC),
                datetime(2026, 1, 2, tzinfo=UTC),
                "1d",
            )

        f_svc = FundamentalsIngestionService(inst_repo, MagicMock(), MagicMock(), run_repo)
        with pytest.raises(InstrumentNotFoundError):
            f_svc.ingest(missing_id, date(2026, 1, 1), date(2026, 12, 31))

        ca_svc = CorporateActionIngestionService(
            inst_repo, MagicMock(), MagicMock(), None, run_repo
        )
        with pytest.raises(InstrumentNotFoundError):
            ca_svc.ingest(missing_id, date(2026, 1, 1), date(2026, 12, 31))

        assert run_repo.runs == []
