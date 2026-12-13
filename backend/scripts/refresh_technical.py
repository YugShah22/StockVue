"""Refresh technical and market analysis using authorized persisted daily bars."""

import argparse
from collections.abc import Callable
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

from app.core.config import settings
from app.domain.enums.asset_type import AssetType
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.price_basis import PriceBasis
from app.domain.value_objects.exchange_code import ExchangeCode
from app.domain.value_objects.symbol import Symbol
from app.infrastructure.database.repositories.corporate_action import (
    PostgresCorporateActionRepository,
)
from app.infrastructure.database.repositories.instrument import PostgresInstrumentRepository
from app.infrastructure.database.repositories.market_bar import PostgresMarketBarRepository
from app.infrastructure.database.repositories.quarantined_corporate_action import (
    PostgresQuarantinedCorporateActionRepository,
)
from app.infrastructure.database.session import SessionLocal
from app.infrastructure.providers.fundamental_snapshots import Member, Roster
from app.infrastructure.providers.technical_snapshots import (
    InputManifest,
    MarketOverview,
    SeriesEvidence,
    read_snapshot,
    stock_path,
    write_snapshot,
)
from app.services.prediction.historical_readiness import IST
from app.services.technical_analysis import (
    MAX_BARS,
    TechnicalReport,
    calculate,
    contiguous_bars,
    relative,
)


def analyze_series(
    spec: SeriesEvidence, manifest: InputManifest, now: datetime, *, isin: str | None = None
) -> TechnicalReport:
    today = now.astimezone(IST).date()
    if spec.verified_at > now or manifest.calendar_verified_at > now or spec.through > today:
        raise ValueError("Source verification is in the future")
    if spec.through > spec.verified_at.astimezone(IST).date():
        raise ValueError("Source range extends beyond its verification")
    sessions = [day for day in manifest.sessions if day < today]
    if not sessions:
        raise ValueError("No closed verified sessions")
    covered = [day for day in sessions if spec.start <= day <= spec.through][-MAX_BARS:]
    if not covered:
        raise ValueError("No covered sessions")
    with SessionLocal() as session:
        instrument = PostgresInstrumentRepository(session).get_by_symbol(
            Symbol(spec.symbol), ExchangeCode("NSE")
        )
        if instrument is None or (
            (isin is None and instrument.asset_type != AssetType.INDEX)
            or (
                isin is not None
                and (str(instrument.isin) != isin or instrument.asset_type != AssetType.EQUITY)
            )
        ):
            raise ValueError("Instrument identity mismatch")
        instrument_id = instrument.instrument_id
        start = datetime.combine(covered[0], time.min, IST)
        end = datetime.combine(covered[-1] + timedelta(days=1), time.min, IST)
        bars = PostgresMarketBarRepository(session).get_bars(instrument_id, start, end)
        exclusions = spec.excluded_sessions | {
            action.execution_date
            for action in PostgresQuarantinedCorporateActionRepository(session).get_by_instrument(
                instrument_id, covered[0], covered[-1]
            )
        }
        splits = PostgresCorporateActionRepository(session).get_by_instrument(
            instrument_id, covered[0], covered[-1], CorporateActionType.SPLIT
        )
    last_split = max((action.execution_date for action in splits), default=covered[0])
    price_start = last_split if spec.price_basis == PriceBasis.RAW else covered[0]
    selected = contiguous_bars(
        bars, covered, now, instrument_id, spec.price_basis, exclusions, price_start
    )
    # A later unresolved event or raw split invalidates any pre-event fallback.
    if not selected or any(
        day >= selected[-1].timestamp.astimezone(IST).date() for day in exclusions
    ):
        raise ValueError("No verified daily bars after the last unsafe session")
    report = calculate(
        spec.symbol,
        selected,
        max(spec.volume_shares_since, last_split) if spec.volume_shares_since and isin else None,
    )
    assert report.observation_date is not None
    report.expected_session = sessions[-1]
    report.stale = report.observation_date != sessions[-1] or (today - sessions[-1]).days > 7
    report.source_url = str(spec.source_url)
    report.calendar_source = str(manifest.calendar_source)
    report.source_observed_at = spec.verified_at
    report.last_updated_at = now
    if report.stale:
        report.missing_data.append("Latest verified exchange session")
    return report


def refresh_members(roster: Roster, refresh: Callable[[Member], None]) -> int:
    failures = 0
    for member in roster.members:
        try:
            refresh(member)
        except Exception as exc:
            print(f"{member.symbol}: refresh failed ({type(exc).__name__})")
            failures += 1
    return failures


def refresh_all(roster: Roster, manifest: InputManifest, directory: Path, now: datetime) -> int:
    overview_path = directory / "market.json"
    previous = read_snapshot(overview_path, MarketOverview)
    benchmark_failures = 0

    def benchmark(
        spec: SeriesEvidence | None, name: str, prior: TechnicalReport | None
    ) -> TechnicalReport:
        nonlocal benchmark_failures
        if spec is not None:
            try:
                return analyze_series(spec, manifest, now)
            except Exception as exc:
                print(f"{name}: refresh failed ({type(exc).__name__})")
                benchmark_failures += 1
                if prior is not None and prior.symbol == spec.symbol:
                    return prior.model_copy(update={"stale": True})
        return TechnicalReport(symbol=name, missing_data=["Verified persisted benchmark series"])

    market = benchmark(manifest.market, "Nifty 50", previous.market if previous else None)
    vix = benchmark(manifest.india_vix, "India VIX", previous.india_vix if previous else None)
    sectors = {
        name: benchmark(spec, name, previous.sectors.get(name) if previous else None)
        for name, spec in manifest.sectors.items()
    }
    write_snapshot(
        overview_path,
        MarketOverview(
            market=market,
            sectors=sectors,
            india_vix=vix,
            calendar_source=str(manifest.calendar_source),
            last_updated_at=now,
        ),
    )

    def refresh(member: Member) -> None:
        spec = manifest.stocks.get(member.isin)
        if spec is None or spec.symbol != member.symbol:
            raise ValueError("Verified series source is missing or mismatched")
        report = analyze_series(spec, manifest, now, isin=member.isin)
        report.market_relative = relative(report, market)
        report.sector_relative = relative(report, sectors.get(member.market_sector or ""))
        if report.market_relative.status == "unavailable":
            report.missing_data.append("Aligned Nifty 50 comparison")
        if report.sector_relative.status == "unavailable":
            report.missing_data.append("Aligned sector comparison")
        path = stock_path(directory, member.symbol, member.isin)
        prior = read_snapshot(path, TechnicalReport)
        if (
            prior
            and prior.observation_date
            and (
                report.observation_date is None or report.observation_date < prior.observation_date
            )
        ):
            raise ValueError("New observation predates cached analysis")
        write_snapshot(path, report)

    failures = refresh_members(roster, refresh)
    print(f"Stocks refreshed: {len(roster.members) - failures}/{len(roster.members)}")
    return failures + benchmark_failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    if settings.FUNDAMENTAL_ROSTER is None:
        parser.error("Configure FUNDAMENTAL_ROSTER with an authorized current roster")
    assert settings.FUNDAMENTAL_ROSTER is not None
    roster = read_snapshot(Path(settings.FUNDAMENTAL_ROSTER), Roster)
    manifest = read_snapshot(args.manifest, InputManifest)
    now = datetime.now(UTC)
    if roster is None or manifest is None:
        parser.error("Roster or market evidence manifest is invalid or unreadable")
    if (now.astimezone(IST).date() - roster.as_of).days > 14:
        parser.error("The roster has not been verified within 14 days")
    return int(refresh_all(roster, manifest, Path(settings.TECHNICAL_CACHE), now) != 0)


if __name__ == "__main__":
    raise SystemExit(main())
