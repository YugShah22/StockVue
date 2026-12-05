"""Assess historical windows before passing eligible observations to M2."""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from statistics import median
from uuid import UUID
from zoneinfo import ZoneInfo

from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.index_constituent import IndexConstituent
from app.domain.entities.market_bar import MarketBar
from app.domain.enums.index_code import IndexCode
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.research import SessionEvidence as SessionEvidence
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter
from app.services.features.feature_calculator_registry import (
    create_cross_sectional_feature_registry,
)
from app.services.features.feature_engine import FeatureEngine
from app.services.prediction.dataset_builder import DatasetBuilder

IST = ZoneInfo("Asia/Kolkata")
APPROVED = ("return", "volatility", "price_to_sma")
HORIZON = 20


@dataclass(frozen=True)
class EconomicHistory:
    start: date
    end_exclusive: date
    reference: str

    def contains(self, day: date) -> bool:
        return self.start <= day < self.end_exclusive


@dataclass(frozen=True)
class Security:
    instrument_id: UUID
    isin: str
    bars: tuple[MarketBar, ...]
    actions: tuple[CorporateAction, ...]
    membership: tuple[IndexConstituent, ...]
    quarantined: int = 0
    history: EconomicHistory | None = None


def valid_bar(bar: MarketBar) -> bool:
    values = (bar.open, bar.high, bar.low, bar.close, bar.volume)
    return (
        all(value.is_finite() for value in values)
        and 0 < bar.low <= min(bar.open, bar.close)
        and max(bar.open, bar.close) <= bar.high
        and bar.volume >= 0
        and bar.timestamp.utcoffset() is not None
    )


def assess(
    securities: tuple[Security, ...],
    calendar: SessionEvidence,
    start: date,
    end: date,
    *,
    features: tuple[str, ...] = APPROVED,
    verified_rosters: dict[date, frozenset[str]] | None = None,
    roster_reference: str = "",
    action_review_reference: str = "",
) -> tuple[dict[str, object], PanelFeatureMatrix | None]:
    """Verified rosters must independently attest opening membership and all changes."""
    if not features or len(set(features)) != len(features) or set(features) - set(APPROVED):
        raise ValueError("Only approved normalized 20-bar features are supported")
    days = calendar.scheduled
    if (
        start > end
        or calendar.start > calendar.end
        or not calendar.reference
        or days != tuple(sorted(set(days)))
        or not calendar.confirmed <= set(days)
        or any(not calendar.start <= day <= calendar.end for day in days)
    ):
        raise ValueError("Invalid research dates or session evidence")
    if len({s.isin for s in securities}) != len(securities) or len(
        {s.instrument_id for s in securities}
    ) != len(securities):
        raise ValueError("Duplicate security identity")
    definitions = tuple(
        FeatureDefinition(name, FeatureCategory.TECHNICAL, name, {"window": 20})
        for name in features
    )
    target = TargetDefinition("forward_return", HORIZON)
    builder = DatasetBuilder(FeatureEngine(create_cross_sectional_feature_registry()))
    members: dict[date, set[str]] = {d: set() for d in days if start <= d <= end}
    breadth: Counter[date] = Counter()
    exclusions: Counter[str] = Counter()
    findings: dict[str, object] = {}
    panels = []
    blockers = []
    if not calendar.start <= start <= end <= calendar.end or set(days) != calendar.confirmed:
        blockers.append("incomplete session evidence")
    if not action_review_reference:
        blockers.append("corporate action and restructuring history independently unverified")
    for security in securities:
        uid = security.instrument_id
        history = security.history
        bars = sorted(security.bars, key=lambda b: b.timestamp.date())
        dates = [b.timestamp.date() for b in bars]
        present = set(dates)
        problems = []
        if (
            not security.isin
            or any(b.instrument_id != uid for b in bars)
            or any(a.instrument_id != uid for a in security.actions)
            or any(v.instrument_id != uid for v in security.membership)
        ):
            problems.append("identity mismatch")
        if history and (not history.reference or history.start >= history.end_exclusive):
            problems.append("unresolved restructuring")
        if len(present) != len(dates) or any(not valid_bar(b) for b in bars):
            problems.append("duplicate dates or invalid OHLCV")
        if {b.price_basis for b in bars} != {PriceBasis.SPLIT_ADJUSTED}:
            problems.append("unsupported or mixed price basis")
        keys = {(a.execution_date, a.action_type) for a in security.actions}
        if (
            len(keys) != len(security.actions)
            or security.quarantined
            or any(
                a.price_basis != PriceBasis.SPLIT_ADJUSTED
                or not a.value.is_finite()
                or a.value <= 0
                for a in security.actions
            )
        ):
            problems.append("duplicate, incompatible or quarantined action")
        versions = security.membership
        for i, v in enumerate(versions):
            if v.index_code != IndexCode.NIFTY_50 or not v.source_reference:
                problems.append("unverified membership")
            if v.superseded_at and not any(
                n.constituent_id == v.superseded_by_id and n.recorded_at == v.superseded_at
                for n in versions
            ):
                problems.append("broken knowledge version chain")
            for other in versions[:i]:
                cutoff = max(v.recorded_at, other.recorded_at)
                if v.is_known_at(cutoff) and other.is_known_at(cutoff) and v.overlaps(other):
                    problems.append("overlapping membership")
        unexpected = sorted(
            d for d in present if calendar.start <= d <= calendar.end and d not in days
        )
        missing = sorted(calendar.confirmed - present)
        if unexpected:
            problems.append("observations outside session schedule")
        # Report the largest move for investigation without deleting outliers.
        moves = [
            (abs(float(b.close / a.close - 1)), b.timestamp.date())
            for a, b in zip(bars, bars[1:], strict=False)
            if valid_bar(a) and valid_bar(b)
        ]
        findings[security.isin] = {
            "bars": len(bars),
            "first": min(present, default=None),
            "last": max(present, default=None),
            "missing_sessions": missing,
            "unexpected_sessions": unexpected,
            "actions": len(security.actions),
            "quarantined": security.quarantined,
            "largest_absolute_move": max(moves, default=None),
            "problems": sorted(set(problems)),
            "excluded_history_bars": sum(not history.contains(d) for d in dates) if history else 0,
            "history_boundary": str(history) if history else None,
            "membership_sources": sorted({v.source_reference or "" for v in versions}),
        }
        if problems:
            blockers.append(f"{security.isin}: {', '.join(sorted(set(problems)))}")
        eligible = []
        for i, day in enumerate(days):
            if day not in members:
                continue
            cutoff = datetime.combine(day, time.min, IST)
            visible = [v for v in versions if v.is_active_as_of(day, cutoff)]
            if not visible:
                continue
            members[day].add(security.isin)
            window = days[max(0, i - 20) : i + HORIZON + 1]
            if problems:
                exclusions["integrity"] += 1
            elif history and not history.contains(day):
                exclusions["economic_history"] += 1
            elif i < 20 or (history and not history.contains(window[0])):
                exclusions["warm_up"] += 1
            elif i + HORIZON >= len(days) or (history and not history.contains(window[-1])):
                exclusions["future_target"] += 1
            elif not calendar.confirmed.issuperset(window):
                exclusions["unverified_session"] += 1
            elif not present.issuperset(window):
                exclusions["missing_bar"] += 1
            else:
                eligible.append(day)
        if eligible:
            panel = builder.build_panel_dataset(
                definitions,
                target,
                observation_dates=eligible,
                instrument_ids=[security.instrument_id],
                bars=[
                    b
                    for b in bars
                    if calendar.start <= b.timestamp.date() <= calendar.end
                    and (history is None or history.contains(b.timestamp.date()))
                ],
                corporate_actions=list(security.actions),
            )
            exclusions["builder_incomplete"] += len(eligible) - len(panel.rows)
            for row in panel.rows:
                if row.realization_date != days[days.index(row.observation_date) + HORIZON]:
                    raise ValueError("M2 realization differs from verified session horizon")
                breadth[row.observation_date] += 1
            panels.append(panel)
    complete = bool(
        members
        and roster_reference
        and verified_rosters
        and all(
            len(names) == 50 and frozenset(names) == verified_rosters.get(day)
            for day, names in members.items()
        )
    )
    if not complete:
        blockers.append("missing verified opening roster, changes or expected 50-member coverage")
    if not breadth or any(breadth[d] != len(names) or not names for d, names in members.items()):
        blockers.append("incomplete eligible cross-sections")
    combined = None
    if breadth:
        rows = tuple(
            sorted(
                (row for p in panels for row in p.rows),
                key=lambda row: (row.observation_date, row.instrument_id),
            )
        )
        combined = replace(
            panels[0],
            rows=rows,
            instrument_summaries=(),
            instrument_ids=tuple(sorted({row.instrument_id for row in rows})),
            universe=UniverseFilter(IndexCode.NIFTY_50) if complete else None,
            observation_start=start,
            observation_end=end,
        )
    # Only realized development labels can inform decisions before the holdout.
    holdout = date(2024, 1, 1)
    development_dates = (
        {
            row.observation_date
            for row in combined.rows
            if row.observation_date >= date(2015, 1, 1) and row.realization_date < holdout
        }
        if combined
        else set()
    )
    final_dates = {d for d in breadth if holdout <= d <= date(2024, 9, 30)}
    if len(development_dates) < 504 + 126 + 126 or len(final_dates) < 126:
        blockers.append("insufficient realized dates for development folds or reserved evaluation")
    report: dict[str, object] = {
        "status": "READY" if not blockers else "PARTIALLY_READY" if breadth else "BLOCKED",
        "full_universe_verified": complete
        and calendar.start <= start <= end <= calendar.end
        and set(days) == calendar.confirmed,
        "development_dates": len(development_dates),
        "holdout_dates": len(final_dates),
        "minimum_development_dates": 756,
        "minimum_holdout_dates": 126,
        "scope": "data and minimum protocol feasibility only; no statistical evidence",
        "blockers": blockers,
        "requested": [start, end],
        "calendar": [calendar.start, calendar.end, calendar.reference, len(calendar.confirmed)],
        "unconfirmed_sessions": sorted(set(days) - calendar.confirmed),
        "roster_reference": roster_reference,
        "action_review_reference": action_review_reference,
        "instruments": findings,
        "features": [f"{name}_window_20" for name in features],
        "target": "forward_return, 20 sessions",
        "before": sum(map(len, members.values())),
        "exclusions": dict(exclusions),
        "eligible": sum(breadth.values()),
        "dates": len(breadth),
        "eligible_instruments": len(combined.instrument_ids) if combined else 0,
        "first": min(breadth, default=None),
        "last": max(breadth, default=None),
        "breadth": [min(breadth.values()), median(breadth.values()), max(breadth.values())]
        if breadth
        else [],
        "daily_members_and_eligible": {
            str(d): [len(names), breadth[d]] for d, names in members.items()
        },
    }
    return report, combined
