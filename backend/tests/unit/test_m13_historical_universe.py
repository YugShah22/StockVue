"""M1.3 Historical Nifty 50 Constituent Universe Unit & Regression Tests."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import DataNotFoundError, DataProviderError, DataQualityError
from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.entities.instrument import Instrument
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.asset_type import AssetType
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.instrument_status import InstrumentStatus
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.domain.providers.index_constituents import IndexMembershipEvent
from app.domain.repositories.index_constituent_repository import IndexConstituentRepository
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.isin import ISIN
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.providers.index_constituents_csv import CsvIndexConstituentsProvider
from app.services.features.feature_calculator_registry import create_default_feature_registry
from app.services.features.feature_engine import FeatureEngine
from app.services.index_constituent_ingestion import IndexConstituentIngestionService
from app.services.prediction.dataset_builder import DatasetBuilder

_T0 = datetime(2020, 1, 1, 0, 0, tzinfo=UTC)
_T1 = datetime(2021, 1, 1, 0, 0, tzinfo=UTC)
_T2 = datetime(2022, 1, 1, 0, 0, tzinfo=UTC)


def _make_instrument(symbol: str, isin: str) -> Instrument:
    return Instrument(
        instrument_id=uuid4(),
        company_id=uuid4(),
        isin=ISIN(isin),
        symbol=Symbol(symbol),
        asset_type=AssetType.EQUITY,
        status=InstrumentStatus.ACTIVE,
        exchange_code=ExchangeCode("NSE"),
    )


def _make_bar(ts: datetime, close: Decimal, inst_id: UUID) -> MarketBar:
    return MarketBar(
        instrument_id=inst_id,
        timestamp=ts,
        open=close,
        high=close + Decimal("1"),
        low=close - Decimal("1"),
        close=close,
        volume=Decimal("1000"),
    )


class _InMemoryInstrumentRepo:
    def __init__(self, instruments: list[Instrument]) -> None:
        self._by_id = {inst.instrument_id: inst for inst in instruments}
        self._by_sym = {
            (str(inst.symbol).upper(), str(inst.exchange_code).upper()): inst
            for inst in instruments
        }

    def get_by_id(self, instrument_id: UUID) -> Instrument | None:
        return self._by_id.get(instrument_id)

    def get_by_symbol(self, symbol: Symbol, exchange_code: ExchangeCode) -> Instrument | None:
        return self._by_sym.get((str(symbol).upper(), str(exchange_code).upper()))

    def save(self, instrument: Instrument) -> None:
        self._by_id[instrument.instrument_id] = instrument
        self._by_sym[(str(instrument.symbol).upper(), str(instrument.exchange_code).upper())] = (
            instrument
        )


class _InMemoryIngestionRunRepo(IngestionRunRepository):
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


class _InMemoryIndexConstituentRepo(IndexConstituentRepository):
    def __init__(self, initial: list[IndexConstituent] | None = None) -> None:
        self.items: list[IndexConstituent] = list(initial or [])

    def add(self, constituent: IndexConstituent) -> None:
        if self.has_overlap(
            constituent.index_code,
            constituent.instrument_id,
            constituent.effective_from,
            constituent.effective_to,
        ):
            raise ValueError("Overlapping active membership period")
        self.items.append(constituent)

    def get_by_id(self, constituent_id: UUID) -> IndexConstituent | None:
        return next((c for c in self.items if c.constituent_id == constituent_id), None)

    def get_for_instrument(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        *,
        include_superseded: bool = False,
    ) -> list[IndexConstituent]:
        matched = [
            c
            for c in self.items
            if c.index_code == index_code
            and c.instrument_id == instrument_id
            and (include_superseded or not c.is_superseded)
        ]
        return sorted(matched, key=lambda c: (c.effective_from, c.recorded_at))

    def get_constituents_as_of(
        self,
        index_code: IndexCode,
        market_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        return [
            c
            for c in self.items
            if c.index_code == index_code and c.is_active_as_of(market_date, knowledge_cutoff)
        ]

    def get_membership_changes(
        self,
        index_code: IndexCode,
        start_date: date,
        end_date: date,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> list[IndexConstituent]:
        results: list[IndexConstituent] = []
        for c in self.items:
            if c.index_code != index_code:
                continue
            visible = (
                c.is_known_at(knowledge_cutoff)
                if knowledge_cutoff is not None
                else not c.is_superseded
            )
            if not visible:
                continue
            if c.effective_from <= end_date and (
                c.effective_to is None or c.effective_to >= start_date
            ):
                results.append(c)
        return sorted(results, key=lambda c: (c.effective_from, c.instrument_id, c.recorded_at))

    def has_any_history(
        self,
        index_code: IndexCode,
        *,
        knowledge_cutoff: datetime | None = None,
    ) -> bool:
        for c in self.items:
            if c.index_code != index_code:
                continue
            if knowledge_cutoff is None and not c.is_superseded:
                return True
            if knowledge_cutoff is not None and c.is_known_at(knowledge_cutoff):
                return True
        return False

    def has_overlap(
        self,
        index_code: IndexCode,
        instrument_id: UUID,
        effective_from: date,
        effective_to: date | None = None,
        *,
        exclude_constituent_id: UUID | None = None,
    ) -> bool:
        candidate = IndexConstituent(
            index_code=index_code,
            instrument_id=instrument_id,
            effective_from=effective_from,
            effective_to=effective_to,
            source="overlap_probe",
            recorded_at=_T0,
        )
        for existing in self.items:
            if existing.is_superseded:
                continue
            if (
                exclude_constituent_id is not None
                and existing.constituent_id == exclude_constituent_id
            ):
                continue
            if existing.overlaps(candidate):
                return True
        return False

    def supersede_and_add(
        self,
        prior_constituent_id: UUID,
        replacement: IndexConstituent,
        superseded_at: datetime,
    ) -> None:
        if replacement.constituent_id == prior_constituent_id:
            raise ValueError("replacement cannot match prior")
        if replacement.recorded_at != superseded_at:
            raise ValueError("replacement.recorded_at must equal superseded_at")
        prior = self.get_by_id(prior_constituent_id)
        if prior is None or prior.is_superseded:
            raise ValueError("Prior constituent missing or already superseded")
        if (
            replacement.index_code != prior.index_code
            or replacement.instrument_id != prior.instrument_id
        ):
            raise ValueError("replacement key mismatch")
        prior.superseded_at = superseded_at
        prior.superseded_by_id = replacement.constituent_id
        try:
            self.add(replacement)
        except Exception:
            prior.superseded_at = None
            prior.superseded_by_id = None
            raise


# ---------------------------------------------------------------------------
# 1. Domain Entity & Bitemporal Semantics
# ---------------------------------------------------------------------------


class TestIndexConstituentDomain:
    def test_valid_creation_and_half_open_boundaries(self) -> None:
        inst_id = uuid4()
        c = IndexConstituent(
            index_code="nifty_50",  # type: ignore[arg-type]
            instrument_id=inst_id,
            effective_from=date(2020, 3, 27),
            effective_to=date(2023, 7, 13),
            source="NSE Circular",
            recorded_at=_T0,
        )
        assert c.index_code == IndexCode.NIFTY_50
        assert c.is_active_on(date(2020, 3, 26)) is False
        assert c.is_active_on(date(2020, 3, 27)) is True
        assert c.is_active_on(date(2023, 7, 12)) is True
        assert c.is_active_on(date(2023, 7, 13)) is False  # Half-open upper bound excluded

    def test_rejects_invalid_dates_index_provenance_and_naive_timestamps(self) -> None:
        inst_id = uuid4()
        with pytest.raises(ValueError, match="Unsupported index_code"):
            IndexConstituent(
                index_code="UNKNOWN_INDEX",  # type: ignore[arg-type]
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                source="NSE",
                recorded_at=_T0,
            )

        with pytest.raises(ValueError, match="strictly after"):
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                effective_to=date(2020, 1, 1),
                source="NSE",
                recorded_at=_T0,
            )

        with pytest.raises(ValueError, match="timezone-aware"):
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                source="NSE",
                recorded_at=datetime(2020, 1, 1, 0, 0),
            )

        with pytest.raises(ValueError, match="source provenance"):
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                source="   ",
                recorded_at=_T0,
            )

        with pytest.raises(ValueError, match="both be None or both be set"):
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                source="NSE",
                recorded_at=_T0,
                superseded_at=_T1,
                superseded_by_id=None,
            )

        with pytest.raises(ValueError, match="both be None or both be set"):
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                source="NSE",
                recorded_at=_T0,
                superseded_at=None,
                superseded_by_id=uuid4(),
            )

        self_id = uuid4()
        with pytest.raises(ValueError, match="own constituent_id"):
            IndexConstituent(
                constituent_id=self_id,
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_id,
                effective_from=date(2020, 1, 1),
                source="NSE",
                recorded_at=_T0,
                superseded_at=_T1,
                superseded_by_id=self_id,
            )

    def test_overlap_detection_reentry_and_bitemporal_knowledge_cutoff(self) -> None:
        inst_id = uuid4()
        period_1 = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=inst_id,
            effective_from=date(2015, 3, 27),
            effective_to=date(2020, 3, 19),
            source="NSE Archive",
            recorded_at=_T0,
        )
        reentry = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=inst_id,
            effective_from=date(2020, 3, 19),  # Touching boundary is non-overlapping
            effective_to=None,
            source="NSE Archive",
            recorded_at=_T1,
        )
        overlapping = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=inst_id,
            effective_from=date(2020, 3, 18),
            effective_to=None,
            source="NSE Archive",
            recorded_at=_T1,
        )

        assert period_1.overlaps(reentry) is False
        assert period_1.overlaps(overlapping) is True

        # Knowledge cutoff: prior assertion superseded at _T2
        corrected = IndexConstituent(
            index_code=IndexCode.NIFTY_50,
            instrument_id=inst_id,
            effective_from=date(2015, 3, 27),
            effective_to=date(2020, 2, 1),
            source="NSE Errata",
            recorded_at=_T2,
        )
        period_1.superseded_at = _T2
        period_1.superseded_by_id = corrected.constituent_id

        # Simulation running with knowledge as of _T0 still sees original assertion; at _T2 sees errata
        assert period_1.is_active_as_of(date(2020, 2, 15), knowledge_cutoff=_T0) is True
        assert corrected.is_active_as_of(date(2020, 2, 15), knowledge_cutoff=_T0) is False
        assert period_1.is_active_as_of(date(2020, 2, 15), knowledge_cutoff=_T2) is False
        assert corrected.is_active_as_of(date(2020, 2, 15), knowledge_cutoff=_T2) is False
        assert period_1.is_active_as_of(date(2020, 2, 15), knowledge_cutoff=None) is False


# ---------------------------------------------------------------------------
# 2. CSV Adapter & Ingestion Governance Tests
# ---------------------------------------------------------------------------


class TestCsvProviderAndIngestion:
    def test_csv_provider_parses_sample_fixture_and_validates_schema(self, tmp_path: Path) -> None:
        fixture = (
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "nifty50_sample_constituent_events.csv"
        )
        provider = CsvIndexConstituentsProvider(fixture)
        events = provider.get_membership_events(IndexCode.NIFTY_50)
        assert len(events) == 4
        assert events[0].symbol == "TESTA"
        assert events[0].action == "add"
        assert events[0].source == "TEST_FIXTURE_ONLY"
        assert events[0].source_reference == "fixture:row-1"

        # Date filtering
        ranged = provider.get_membership_events(
            IndexCode.NIFTY_50, start_date=date(2020, 1, 1), end_date=date(2021, 1, 1)
        )
        assert len(ranged) == 2

        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("index_code,symbol\nNIFTY_50,TESTA\n", encoding="utf-8")
        with pytest.raises(DataProviderError, match="missing required columns"):
            CsvIndexConstituentsProvider(bad_csv).get_membership_events(IndexCode.NIFTY_50)

        bad_date_csv = tmp_path / "bad_date.csv"
        bad_date_csv.write_text(
            "index_code,symbol,action,effective_date,source\nNIFTY_50,TESTA,add,2020/99/99,NSE\n",
            encoding="utf-8",
        )
        with pytest.raises(DataProviderError, match="Invalid effective_date"):
            CsvIndexConstituentsProvider(bad_date_csv).get_membership_events(IndexCode.NIFTY_50)

    def test_ingestion_normalizes_add_remove_reentry_and_is_idempotent(self) -> None:
        inst_a = _make_instrument("TESTA", "INE000000001")
        inst_b = _make_instrument("TESTB", "INE000000002")
        inst_repo = _InMemoryInstrumentRepo([inst_a, inst_b])
        ca_repo = _InMemoryIndexConstituentRepo()
        run_repo = _InMemoryIngestionRunRepo()

        fixture = (
            Path(__file__).resolve().parents[1]
            / "fixtures"
            / "nifty50_sample_constituent_events.csv"
        )
        provider = CsvIndexConstituentsProvider(fixture)
        svc = IndexConstituentIngestionService(
            instrument_repository=inst_repo,  # type: ignore[arg-type]
            index_constituent_repository=ca_repo,
            constituents_provider=provider,
            ingestion_run_repository=run_repo,
        )

        res1 = svc.ingest(IndexCode.NIFTY_50)
        assert res1.inserted_count == 3  # TESTA has 2 periods, TESTB has 1
        assert res1.quarantined_count == 0

        a_periods = ca_repo.get_for_instrument(IndexCode.NIFTY_50, inst_a.instrument_id)
        assert len(a_periods) == 2
        assert (a_periods[0].effective_from, a_periods[0].effective_to) == (
            date(2015, 3, 27),
            date(2020, 3, 19),
        )
        assert (a_periods[1].effective_from, a_periods[1].effective_to) == (
            date(2023, 9, 29),
            None,
        )
        assert a_periods[0].source == "TEST_FIXTURE_ONLY"

        # Repeated ingestion is completely idempotent
        res2 = svc.ingest(IndexCode.NIFTY_50)
        assert res2.inserted_count == 0
        assert res2.skipped_count == 4
        assert len(ca_repo.items) == 3

    def test_ingestion_quarantines_contradictory_duplicate_missing_and_invalid_events(self) -> None:
        inst_a = _make_instrument("TESTA", "INE000000001")
        inst_b = _make_instrument("TESTB", "INE000000002")
        inst_c = _make_instrument("TESTC", "INE000000003")
        inst_repo = _InMemoryInstrumentRepo([inst_a, inst_b, inst_c])
        repo = _InMemoryIndexConstituentRepo(
            [
                IndexConstituent(
                    index_code=IndexCode.NIFTY_50,
                    instrument_id=inst_a.instrument_id,
                    effective_from=date(2020, 1, 1),
                    effective_to=None,
                    source="NSE Archive",
                    recorded_at=_T0,
                )
            ]
        )
        svc = IndexConstituentIngestionService(
            instrument_repository=inst_repo,  # type: ignore[arg-type]
            index_constituent_repository=repo,
        )

        events = [
            # Addition while TESTA is already active since 2020-01-01
            IndexMembershipEvent("NIFTY_50", "TESTA", "add", date(2021, 5, 1), "NSE"),
            # Removal without known prior addition for TESTB
            IndexMembershipEvent("NIFTY_50", "TESTB", "remove", date(2021, 5, 1), "NSE"),
            # Missing instrument
            IndexMembershipEvent("NIFTY_50", "NOEXIST", "add", date(2022, 1, 10), "NSE"),
            # Missing source provenance
            IndexMembershipEvent("NIFTY_50", "TESTB", "add", date(2022, 1, 10), "   "),
            # Unsupported action
            IndexMembershipEvent("NIFTY_50", "TESTB", "merge", date(2022, 1, 10), "NSE"),
            # Invalid date
            IndexMembershipEvent("NIFTY_50", "TESTB", "add", "bad-date", "NSE"),  # type: ignore[arg-type]
        ]

        res = svc.ingest(IndexCode.NIFTY_50, events=events, recorded_at=_T1)
        assert res.inserted_count == 0
        assert res.quarantined_count == len(events)
        assert any("already active" in q.reason for q in res.quarantined_events)
        assert any("without an active prior addition" in q.reason for q in res.quarantined_events)
        assert any("Instrument not found" in q.reason for q in res.quarantined_events)

        with pytest.raises(DataQualityError, match="Strict ingestion rejected"):
            svc.ingest(IndexCode.NIFTY_50, events=events, recorded_at=_T1, strict=True)

        # Verify strict=True leaves zero partial writes even when valid events precede invalid ones
        valid_plus_invalid = [
            IndexMembershipEvent("NIFTY_50", "TESTB", "add", date(2022, 1, 1), "NSE"),
            IndexMembershipEvent("NIFTY_50", "NOEXIST", "add", date(2022, 1, 10), "NSE"),
        ]
        with pytest.raises(DataQualityError, match="Strict ingestion rejected"):
            svc.ingest(IndexCode.NIFTY_50, events=valid_plus_invalid, recorded_at=_T1, strict=True)
        assert repo.get_for_instrument(IndexCode.NIFTY_50, inst_b.instrument_id) == []

        # Duplicate removal after already closed period must also be quarantined
        repo_dup_rm = _InMemoryIndexConstituentRepo(
            [
                IndexConstituent(
                    index_code=IndexCode.NIFTY_50,
                    instrument_id=inst_b.instrument_id,
                    effective_from=date(2018, 1, 1),
                    effective_to=date(2020, 1, 1),
                    source="NSE Archive",
                    recorded_at=_T0,
                )
            ]
        )
        svc_rm = IndexConstituentIngestionService(
            instrument_repository=inst_repo,  # type: ignore[arg-type]
            index_constituent_repository=repo_dup_rm,
        )
        res_rm = svc_rm.ingest(
            IndexCode.NIFTY_50,
            events=[IndexMembershipEvent("NIFTY_50", "TESTB", "remove", date(2021, 1, 1), "NSE")],
            recorded_at=_T1,
        )
        assert res_rm.quarantined_count == 1
        assert "without an active prior addition" in res_rm.quarantined_events[0].reason

    def test_historical_correction_and_incremental_removal_preserve_knowledge_cutoff(self) -> None:
        inst_a = _make_instrument("TESTA", "INE000000001")
        inst_repo = _InMemoryInstrumentRepo([inst_a])
        repo = _InMemoryIndexConstituentRepo()
        svc = IndexConstituentIngestionService(
            instrument_repository=inst_repo,  # type: ignore[arg-type]
            index_constituent_repository=repo,
        )

        # Batch 1 at _T0: TESTA enters on 2020-01-01
        r1 = svc.ingest(
            IndexCode.NIFTY_50,
            events=[IndexMembershipEvent("NIFTY_50", "TESTA", "add", date(2020, 1, 1), "NSE_ADD")],
            recorded_at=_T0,
        )
        assert r1.inserted_count == 1

        # Batch 2 at _T1: TESTA exits on 2021-06-01
        r2 = svc.ingest(
            IndexCode.NIFTY_50,
            events=[
                IndexMembershipEvent("NIFTY_50", "TESTA", "remove", date(2021, 6, 1), "NSE_DEL")
            ],
            recorded_at=_T1,
        )
        assert r2.superseded_count == 1

        # Bitemporal check: at _T0 TESTA looked open in late 2021; at _T1 it is closed!
        assert (
            len(
                repo.get_constituents_as_of(
                    IndexCode.NIFTY_50, date(2021, 9, 1), knowledge_cutoff=_T0
                )
            )
            == 1
        )
        assert (
            len(
                repo.get_constituents_as_of(
                    IndexCode.NIFTY_50, date(2021, 9, 1), knowledge_cutoff=_T1
                )
            )
            == 0
        )

        # Errata correction at _T2: exit actually took effect 2021-05-15
        active_now = repo.get_for_instrument(IndexCode.NIFTY_50, inst_a.instrument_id)[0]
        corrected = svc.correct_membership(
            active_now.constituent_id,
            effective_from=date(2020, 1, 1),
            effective_to=date(2021, 5, 15),
            source="NSE_ERRATA",
            recorded_at=_T2,
        )
        assert corrected.effective_to == date(2021, 5, 15)
        superseded_history = repo.get_for_instrument(
            IndexCode.NIFTY_50, inst_a.instrument_id, include_superseded=True
        )
        assert len(superseded_history) == 3  # open _T0 -> closed _T1 -> errata _T2
        assert superseded_history[0].superseded_at == _T1
        assert superseded_history[0].superseded_by_id == superseded_history[1].constituent_id
        assert superseded_history[1].superseded_at == _T2
        assert superseded_history[1].superseded_by_id == corrected.constituent_id
        assert superseded_history[2].superseded_at is None
        assert superseded_history[2].superseded_by_id is None
        assert (
            len(
                repo.get_constituents_as_of(
                    IndexCode.NIFTY_50, date(2021, 5, 20), knowledge_cutoff=_T1
                )
            )
            == 1
        )
        assert (
            len(
                repo.get_constituents_as_of(
                    IndexCode.NIFTY_50, date(2021, 5, 20), knowledge_cutoff=_T2
                )
            )
            == 0
        )

    def test_unordered_csv_same_day_conflicts_and_retry_atomicity(self, tmp_path: Path) -> None:
        inst_a = _make_instrument("TESTA", "INE000000001")
        inst_b = _make_instrument("TESTB", "INE000000002")
        inst_repo = _InMemoryInstrumentRepo([inst_a, inst_b])
        repo = _InMemoryIndexConstituentRepo()
        run_repo = _InMemoryIngestionRunRepo()

        # Unordered CSV (remove listed before add) must sort chronologically
        unordered_csv = tmp_path / "unordered.csv"
        unordered_csv.write_text(
            "index_code,symbol,action,effective_date,source\n"
            "NIFTY_50,TESTA,remove,2021-06-01,NSE\n"
            "NIFTY_50,TESTA,add,2019-01-01,NSE\n",
            encoding="utf-8",
        )
        provider = CsvIndexConstituentsProvider(unordered_csv)
        ordered_events = provider.get_membership_events(IndexCode.NIFTY_50)
        assert [(e.action, e.effective_date) for e in ordered_events] == [
            ("add", date(2019, 1, 1)),
            ("remove", date(2021, 6, 1)),
        ]

        svc = IndexConstituentIngestionService(
            instrument_repository=inst_repo,  # type: ignore[arg-type]
            index_constituent_repository=repo,
            constituents_provider=provider,
            ingestion_run_repository=run_repo,
        )
        res = svc.ingest(IndexCode.NIFTY_50, recorded_at=_T0)
        assert res.inserted_count == 1
        assert repo.get_for_instrument(IndexCode.NIFTY_50, inst_a.instrument_id)[
            0
        ].effective_to == date(2021, 6, 1)

        # Same-day conflicting events must fail explicitly even when strict=False, leaving TESTB untouched!
        conflict_events = [
            IndexMembershipEvent("NIFTY_50", "TESTB", "add", date(2022, 1, 1), "NSE"),
            IndexMembershipEvent("NIFTY_50", "TESTB", "add", date(2022, 2, 1), "NSE"),
            IndexMembershipEvent("NIFTY_50", "TESTB", "remove", date(2022, 2, 1), "NSE"),
        ]
        with pytest.raises(DataQualityError, match="Same-day conflicting ADD and REMOVE"):
            svc.ingest(IndexCode.NIFTY_50, events=conflict_events, recorded_at=_T1)
        assert repo.get_for_instrument(IndexCode.NIFTY_50, inst_b.instrument_id) == []
        assert run_repo.runs[-1].status == "FAILED"

        # Clean retry after removing the conflicting row succeeds cleanly with zero duplicates
        clean_retry = [
            IndexMembershipEvent("NIFTY_50", "TESTB", "add", date(2022, 1, 1), "NSE"),
        ]
        res_ok = svc.ingest(IndexCode.NIFTY_50, events=clean_retry, recorded_at=_T1)
        assert res_ok.inserted_count == 1

        # Incoming REMOVE on the exact effective_from date of active TESTB period fails explicitly
        with pytest.raises(DataQualityError, match="Same-day conflicting REMOVE"):
            svc.ingest(
                IndexCode.NIFTY_50,
                events=[
                    IndexMembershipEvent("NIFTY_50", "TESTB", "remove", date(2022, 1, 1), "NSE")
                ],
                recorded_at=_T2,
            )
        assert len(repo.get_for_instrument(IndexCode.NIFTY_50, inst_b.instrument_id)) == 1


# ---------------------------------------------------------------------------
# 3. DatasetBuilder Point-in-Time Universe Integration Tests
# ---------------------------------------------------------------------------


class TestDatasetBuilderUniverseIntegration:
    def test_per_date_historical_filtering_eliminates_survivorship_and_lookahead_bias(self) -> None:
        inst_exited = uuid4()
        inst_recent = uuid4()

        # Exited constituent was in NIFTY_50 [2026-01-03, 2026-01-06), recorded at _T0
        # Recent constituent joined on 2026-01-06 [2026-01-06, None), recorded at _T1
        repo = _InMemoryIndexConstituentRepo(
            [
                IndexConstituent(
                    index_code=IndexCode.NIFTY_50,
                    instrument_id=inst_exited,
                    effective_from=date(2026, 1, 3),
                    effective_to=date(2026, 1, 6),
                    source="NSE Archive",
                    recorded_at=_T0,
                ),
                IndexConstituent(
                    index_code=IndexCode.NIFTY_50,
                    instrument_id=inst_recent,
                    effective_from=date(2026, 1, 6),
                    effective_to=None,
                    source="NSE Archive",
                    recorded_at=_T1,
                ),
            ]
        )
        engine = FeatureEngine(create_default_feature_registry())
        builder = DatasetBuilder(feature_engine=engine, index_constituent_repository=repo)
        features = [FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d", {"window": 1})]
        target = TargetDefinition("forward_return", horizon_bars=1)

        bars_exited = [
            _make_bar(
                datetime(2026, 1, d, 10, tzinfo=UTC), Decimal("100") + Decimal(d), inst_exited
            )
            for d in range(1, 9)
        ]
        bars_recent = [
            _make_bar(
                datetime(2026, 1, d, 10, tzinfo=UTC), Decimal("200") + Decimal(d), inst_recent
            )
            for d in range(1, 9)
        ]

        # Exited constituent: eligible on Jan 3, 4, 5 ONLY (Jan 6 excluded by half-open bound)
        m_exited = builder.build_dataset(
            inst_exited, bars_exited, features, target, universe=UniverseFilter(IndexCode.NIFTY_50)
        )
        assert m_exited.observation_dates == (
            date(2026, 1, 3),
            date(2026, 1, 4),
            date(2026, 1, 5),
        )

        # Inference dataset parity
        inf_exited = builder.build_inference_dataset(
            inst_exited, bars_exited, features, universe=IndexCode.NIFTY_50
        )
        assert inf_exited.observation_dates == m_exited.observation_dates

        # Current constituent must NOT be retroactively included prior to 2026-01-06!
        m_recent = builder.build_dataset(
            inst_recent, bars_recent, features, target, universe=UniverseFilter(IndexCode.NIFTY_50)
        )
        assert m_recent.observation_dates == (date(2026, 1, 6), date(2026, 1, 7))

        # With knowledge_cutoff=_T0 (before _T1 when inst_recent membership was recorded), inst_recent has 0 rows
        m_recent_at_t0 = builder.build_dataset(
            inst_recent,
            bars_recent,
            features,
            target,
            universe=UniverseFilter(IndexCode.NIFTY_50, knowledge_cutoff=_T0),
        )
        assert m_recent_at_t0.observation_dates == ()

        # Unfiltered single-instrument behavior unchanged
        m_unfiltered = builder.build_dataset(inst_exited, bars_exited, features, target)
        assert len(m_unfiltered.observation_dates) == 6  # Jan 2..Jan 7

        # Re-entry constituent: [Jan 2, Jan 4) and [Jan 6, None) -> gap Jan 4..Jan 5 excluded!
        inst_reentry = uuid4()
        repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_reentry,
                effective_from=date(2026, 1, 2),
                effective_to=date(2026, 1, 4),
                source="NSE Archive",
                recorded_at=_T0,
            )
        )
        repo.add(
            IndexConstituent(
                index_code=IndexCode.NIFTY_50,
                instrument_id=inst_reentry,
                effective_from=date(2026, 1, 6),
                effective_to=None,
                source="NSE Archive",
                recorded_at=_T0,
            )
        )
        bars_reentry = [
            _make_bar(
                datetime(2026, 1, d, 10, tzinfo=UTC), Decimal("300") + Decimal(d), inst_reentry
            )
            for d in range(1, 9)
        ]
        m_reentry = builder.build_dataset(
            inst_reentry,
            bars_reentry,
            features,
            target,
            universe=UniverseFilter(IndexCode.NIFTY_50),
        )
        assert m_reentry.observation_dates == (
            date(2026, 1, 2),
            date(2026, 1, 3),
            date(2026, 1, 6),
            date(2026, 1, 7),
        )

    def test_missing_membership_history_fails_explicitly_and_preserves_m12_splits(self) -> None:
        inst_id = uuid4()
        engine = FeatureEngine(create_default_feature_registry())
        features = [FeatureDefinition("return", FeatureCategory.TECHNICAL, "1d", {"window": 1})]
        target = TargetDefinition("forward_return", horizon_bars=1)
        bars = [
            _make_bar(datetime(2026, 1, 1, 10, tzinfo=UTC), Decimal("100"), inst_id),
            _make_bar(datetime(2026, 1, 2, 10, tzinfo=UTC), Decimal("110"), inst_id),
            _make_bar(datetime(2026, 1, 3, 10, tzinfo=UTC), Decimal("55"), inst_id),  # 2:1 split
            _make_bar(datetime(2026, 1, 4, 10, tzinfo=UTC), Decimal("60.5"), inst_id),
        ]
        split = CorporateAction(
            instrument_id=inst_id,
            action_type=CorporateActionType.SPLIT,
            execution_date=date(2026, 1, 3),
            value=Decimal("2"),
        )

        # Unconfigured repository -> ValueError
        unconfigured = DatasetBuilder(feature_engine=engine)
        with pytest.raises(ValueError, match="index_constituent_repository"):
            unconfigured.build_dataset(inst_id, bars, features, target, universe=IndexCode.NIFTY_50)

        # Empty membership repository -> DataNotFoundError (never silent empty dataset!)
        empty_repo = _InMemoryIndexConstituentRepo([])
        builder_empty = DatasetBuilder(
            feature_engine=engine, index_constituent_repository=empty_repo
        )
        with pytest.raises(DataNotFoundError, match="NIFTY_50"):
            builder_empty.build_dataset(
                inst_id, bars, features, target, universe=IndexCode.NIFTY_50
            )
        with pytest.raises(DataNotFoundError, match="NIFTY_50"):
            builder_empty.build_inference_dataset(
                inst_id, bars, features, universe=IndexCode.NIFTY_50
            )

        # Populated repository with knowledge_cutoff BEFORE any assertion recorded -> DataNotFoundError
        repo_future_rec = _InMemoryIndexConstituentRepo(
            [
                IndexConstituent(
                    index_code=IndexCode.NIFTY_50,
                    instrument_id=inst_id,
                    effective_from=date(2026, 1, 2),
                    effective_to=None,
                    source="NSE",
                    recorded_at=_T1,
                )
            ]
        )
        builder_ok = DatasetBuilder(
            feature_engine=engine,
            index_constituent_repository=repo_future_rec,
        )
        with pytest.raises(DataNotFoundError, match="knowledge_cutoff"):
            builder_ok.build_dataset(
                inst_id,
                bars,
                features,
                target,
                corporate_actions=[split],
                universe=UniverseFilter(
                    IndexCode.NIFTY_50, knowledge_cutoff=_T0 - timedelta(days=1)
                ),
            )

        # Verify M1.2 split adjustment remains accurate inside universe-filtered dataset
        matrix = builder_ok.build_dataset(
            inst_id,
            bars,
            features,
            target,
            corporate_actions=[split],
            universe=IndexCode.NIFTY_50,
        )
        assert matrix.observation_dates == (date(2026, 1, 2), date(2026, 1, 3))
        # Jan 2 -> Jan 3 crosses 2:1 split (110 -> 55 post-split == 0% forward return)
        assert matrix.rows[0].target_value == Decimal("0")
        # Jan 3 feature lookback [Jan 2 adj close 55 -> Jan 3 close 55] == 0% 1d return!
        assert matrix.rows[1].feature_values[0] == Decimal("0")
