"""Service for inspecting and explicitly classifying legacy price-basis provenance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

from app.core.exceptions import InstrumentNotFoundError
from app.domain.entities.ingestion_run import IngestionRun
from app.domain.enums.price_basis import PriceBasis
from app.domain.repositories.corporate_action_repository import CorporateActionRepository
from app.domain.repositories.ingestion_run_repository import IngestionRunRepository
from app.domain.repositories.instrument_repository import InstrumentRepository
from app.domain.repositories.market_bar_repository import MarketBarRepository


@dataclass(frozen=True)
class ProvenanceSummary:
    instrument_id: UUID | None
    raw_count: int
    split_adjusted_count: int
    unknown_count: int

    @property
    def total_count(self) -> int:
        return self.raw_count + self.split_adjusted_count + self.unknown_count

    @property
    def has_unknown(self) -> bool:
        return self.unknown_count > 0


@dataclass(frozen=True)
class ProvenanceClassificationResult:
    entity_type: str
    instrument_id: UUID
    verified_basis: PriceBasis
    verification_source: str
    updated_count: int
    only_unknown: bool
    remaining_unknown_count: int


class PriceProvenanceService:
    """Supports auditing and explicit verified classification of legacy price_basis provenance.

    Fail-closed policy:
        - Pre-M1.2 migrated rows carry ``PriceBasis.UNKNOWN`` and are rejected by
          adjusted price, feature, and prediction pipelines.
        - Resolution requires either explicit re-ingestion via ``PriceIngestionService``
          (which overwrites ``UNKNOWN`` rows with provider-verified bars) or an explicit
          verified classification recorded via this service with an audit ``verification_source``.
        - ``PriceBasis.UNKNOWN`` cannot be supplied as a target classification.
    """

    def __init__(
        self,
        instrument_repository: InstrumentRepository,
        market_bar_repository: MarketBarRepository,
        corporate_action_repository: CorporateActionRepository | None = None,
        ingestion_run_repository: IngestionRunRepository | None = None,
    ) -> None:
        self._instrument_repository = instrument_repository
        self._market_bar_repository = market_bar_repository
        self._corporate_action_repository = corporate_action_repository
        self._ingestion_run_repository = ingestion_run_repository

    def _require_instrument(self, instrument_id: UUID) -> None:
        if self._instrument_repository.get_by_id(instrument_id) is None:
            raise InstrumentNotFoundError(f"Instrument not found: {instrument_id}")

    @staticmethod
    def _validate_classification_inputs(
        verified_basis: PriceBasis,
        verification_source: str,
    ) -> str:
        if not isinstance(verified_basis, PriceBasis) or verified_basis == PriceBasis.UNKNOWN:
            raise ValueError(
                "verified_basis must explicitly be PriceBasis.RAW or PriceBasis.SPLIT_ADJUSTED"
            )
        source = verification_source.strip()
        if not source:
            raise ValueError("verification_source must be a non-empty audit string")
        return source

    @staticmethod
    def _to_summary(
        instrument_id: UUID | None,
        counts: dict[PriceBasis, int],
    ) -> ProvenanceSummary:
        return ProvenanceSummary(
            instrument_id=instrument_id,
            raw_count=counts.get(PriceBasis.RAW, 0),
            split_adjusted_count=counts.get(PriceBasis.SPLIT_ADJUSTED, 0),
            unknown_count=counts.get(PriceBasis.UNKNOWN, 0),
        )

    def get_bar_provenance_summary(
        self,
        instrument_id: UUID | None = None,
    ) -> ProvenanceSummary:
        if instrument_id is not None:
            self._require_instrument(instrument_id)
        counts = self._market_bar_repository.count_by_price_basis(instrument_id=instrument_id)
        return self._to_summary(instrument_id, counts)

    def get_corporate_action_provenance_summary(
        self,
        instrument_id: UUID | None = None,
    ) -> ProvenanceSummary:
        if self._corporate_action_repository is None:
            raise ValueError("corporate_action_repository must be configured to summarize actions")
        if instrument_id is not None:
            self._require_instrument(instrument_id)
        counts = self._corporate_action_repository.count_by_price_basis(instrument_id=instrument_id)
        return self._to_summary(instrument_id, counts)

    def classify_legacy_bars(
        self,
        instrument_id: UUID,
        verified_basis: PriceBasis,
        *,
        verification_source: str,
        start: datetime | None = None,
        end: datetime | None = None,
        only_unknown: bool = True,
    ) -> ProvenanceClassificationResult:
        self._require_instrument(instrument_id)
        source = self._validate_classification_inputs(verified_basis, verification_source)
        if start is not None and start.tzinfo is None:
            raise ValueError("start timestamp must be timezone-aware")
        if end is not None and end.tzinfo is None:
            raise ValueError("end timestamp must be timezone-aware")
        if start is not None and end is not None and start > end:
            raise ValueError(f"start ({start}) cannot be after end ({end})")

        started_at = datetime.now(UTC)
        updated_count = self._market_bar_repository.classify_price_basis(
            instrument_id=instrument_id,
            verified_basis=verified_basis,
            start=start,
            end=end,
            only_unknown=only_unknown,
        )
        remaining = self.get_bar_provenance_summary(instrument_id).unknown_count

        if self._ingestion_run_repository is not None:
            self._ingestion_run_repository.save(
                IngestionRun(
                    run_id=uuid4(),
                    ingestion_type="price_provenance_classification",
                    instrument_id=instrument_id,
                    provider=source,
                    started_at=started_at,
                    completed_at=datetime.now(UTC),
                    status="SUCCESS",
                    received_count=updated_count,
                    updated_count=updated_count,
                )
            )

        return ProvenanceClassificationResult(
            entity_type="market_bars",
            instrument_id=instrument_id,
            verified_basis=verified_basis,
            verification_source=source,
            updated_count=updated_count,
            only_unknown=only_unknown,
            remaining_unknown_count=remaining,
        )

    def classify_legacy_corporate_actions(
        self,
        instrument_id: UUID,
        verified_basis: PriceBasis,
        *,
        verification_source: str,
        start_date: date | None = None,
        end_date: date | None = None,
        only_unknown: bool = True,
    ) -> ProvenanceClassificationResult:
        if self._corporate_action_repository is None:
            raise ValueError("corporate_action_repository must be configured to classify actions")
        self._require_instrument(instrument_id)
        source = self._validate_classification_inputs(verified_basis, verification_source)
        if start_date is not None and end_date is not None and start_date > end_date:
            raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date})")

        started_at = datetime.now(UTC)
        updated_count = self._corporate_action_repository.classify_price_basis(
            instrument_id=instrument_id,
            verified_basis=verified_basis,
            start_date=start_date,
            end_date=end_date,
            only_unknown=only_unknown,
        )
        remaining = self.get_corporate_action_provenance_summary(instrument_id).unknown_count

        if self._ingestion_run_repository is not None:
            self._ingestion_run_repository.save(
                IngestionRun(
                    run_id=uuid4(),
                    ingestion_type="corporate_action_provenance_classification",
                    instrument_id=instrument_id,
                    provider=source,
                    started_at=started_at,
                    completed_at=datetime.now(UTC),
                    status="SUCCESS",
                    received_count=updated_count,
                    updated_count=updated_count,
                )
            )

        return ProvenanceClassificationResult(
            entity_type="corporate_actions",
            instrument_id=instrument_id,
            verified_basis=verified_basis,
            verification_source=source,
            updated_count=updated_count,
            only_unknown=only_unknown,
            remaining_unknown_count=remaining,
        )
