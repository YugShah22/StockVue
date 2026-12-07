"""Execute the frozen matched M6.1 development experiment."""

import json
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal
from statistics import median
from typing import cast
from uuid import UUID

import numpy as np
from scripts.run_m53 import CUTOFF, DATA, development, dump, fingerprint, load_frozen_inputs, sign

from app.domain.features.calculators.return_calculator import ReturnCalculator
from app.domain.features.calculators.volatility_calculator import VolatilityCalculator
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.research import DateBlockBootstrapConfig, ResearchConfig, SessionEvidence
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.advanced_features import (
    INPUT_BARS,
    MIN_RANK_BREADTH,
    TECHNICAL,
    AdvancedFeatureEngine,
    cohort_percentiles,
    session_window,
)
from app.services.prediction.historical_readiness import IST, Security, assess
from app.services.prediction.models import RidgeRegressionBaselineModel
from app.services.prediction.predictive_validator import TrailingReturnRegimeClassifier
from app.services.prediction.research import PredictionResearchService
from app.services.prediction.research_comparison import compare_reports, date_grid
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter

WALK = WalkForwardConfig("expanding", 504, 126, 126, 126, True, 2)
RANK_NAMES = ("cohort_momentum_percentile_20", "cohort_volatility_percentile_20")
RANK_DEFINITIONS = tuple(
    FeatureDefinition(
        n,
        FeatureCategory.TECHNICAL,
        "Average tied percentile within eligible cohort",
        {"window": 20, "min_breadth": MIN_RANK_BREADTH},
    )
    for n in RANK_NAMES
)
TECH_NAMES = tuple(f.name for f in TECHNICAL)
RANK_INPUTS = (ReturnCalculator(), VolatilityCalculator())
RANK_INPUT_DEFINITIONS = tuple(
    next(f.definition for f in TECHNICAL if f.family == c.feature_name and f.window == 20)
    for c in RANK_INPUTS
)
DATASET_HASH = "1a1138331a9a51f481a6dd56ce9df8c231059d692ecec57c47dfdb38091c06a6"
AUDIT_HASH = "d44fbe048239eadde516b8922dc97ad81db8acdbf6abecd914a78315f6df8e60"
ABLATIONS = {
    "moving_averages_and_bands": tuple(
        n for n in TECH_NAMES if n.startswith(("price_to_sma", "bollinger"))
    ),
    "risk": tuple(n for n in TECH_NAMES if n.startswith(("volatility", "atr_", "drawdown"))),
    "momentum_and_rsi": tuple(n for n in TECH_NAMES if n.startswith(("return", "rsi"))),
}


def causal_ranks(
    securities: tuple[Security, ...], calendar: SessionEvidence, requested: set[date]
) -> dict[date, tuple[dict[UUID, Decimal], ...]]:
    """Rank active peers using trailing bars only, independent of label eligibility."""
    by_security = [(s, {bar.timestamp.date(): bar for bar in s.bars}) for s in securities]
    ranks = {}
    for i, day in enumerate(calendar.scheduled):
        if day not in requested:
            continue
        cutoff = datetime.combine(day, time.min, IST)
        values: list[dict[UUID, Decimal]] = [{}, {}]
        for security, bars in by_security:
            if not any(v.is_active_as_of(day, cutoff) for v in security.membership):
                continue
            window, reason = session_window(
                calendar.scheduled, i, 21, calendar.confirmed, bars, security.history
            )
            if reason:
                continue
            context = FeatureCalculationContext(security.instrument_id, day, window)
            for column, calculator, definition in zip(
                values, RANK_INPUTS, RANK_INPUT_DEFINITIONS, strict=True
            ):
                value = calculator.calculate(definition, context)
                if value is not None:
                    column[security.instrument_id] = value
        ranks[day] = tuple(cohort_percentiles(column) for column in values)
    return ranks


def build_matched(
    base: PanelFeatureMatrix, securities: tuple[Security, ...], calendar: SessionEvidence
) -> tuple[dict[str, PanelFeatureMatrix], dict[str, object]]:
    if any(row.realization_date >= CUTOFF for row in base.rows):
        raise ValueError("M6.1 accepts realized development rows only")
    bars = {s.instrument_id: {b.timestamp.date(): b for b in s.bars} for s in securities}
    histories = {s.instrument_id: s.history for s in securities}
    indices = {day: i for i, day in enumerate(calendar.scheduled)}
    ranks = causal_ranks(securities, calendar, set(base.observation_dates))
    engine = AdvancedFeatureEngine()
    lost: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    technical_rows = []
    reference_rows = []
    ranked_rows = []
    technical_dates: Counter[date] = Counter()
    for row in base.rows:
        uid, day = row.instrument_id, row.observation_date
        window, reason = session_window(
            calendar.scheduled,
            indices[day],
            INPUT_BARS,
            calendar.confirmed,
            bars[uid],
            histories[uid],
        )
        if reason:
            lost[reason] += 1
            continue
        raw = engine.calculate(uid, day, window)
        if any(v is None for v in raw):
            lost["undefined_indicator"] += 1
            missing.update(
                name for name, value in zip(TECH_NAMES, raw, strict=True) if value is None
            )
            continue
        values = cast(tuple[Decimal, ...], raw)
        for name, value in zip(base.feature_names, row.feature_values, strict=True):
            if values[TECH_NAMES.index(name)] != value:
                raise ValueError(f"Shared feature changed: {name}")
        technical_dates[day] += 1
        rank = tuple(column.get(uid) for column in ranks[day])
        if any(v is None for v in rank):
            lost["rank_breadth_or_input"] += 1
            missing.update(
                name for name, value in zip(RANK_NAMES, rank, strict=True) if value is None
            )
            continue
        reference_rows.append(row)
        technical_rows.append(replace(row, feature_values=values))
        ranked_rows.append(replace(row, feature_values=values + cast(tuple[Decimal, ...], rank)))
    if not reference_rows:
        raise ValueError("No common development rows with adequate feature history and breadth")
    reference = replace(
        base,
        rows=tuple(reference_rows),
        instrument_ids=tuple(sorted({row.instrument_id for row in reference_rows})),
        observation_start=reference_rows[0].observation_date,
        observation_end=reference_rows[-1].observation_date,
        instrument_summaries=(),
    )
    technical_definitions = tuple(f.definition for f in TECHNICAL)
    panels = {
        "A": reference,
        "B": replace(
            reference,
            rows=tuple(technical_rows),
            feature_names=TECH_NAMES,
            feature_definitions=technical_definitions,
        ),
        "D": replace(
            reference,
            rows=tuple(ranked_rows),
            feature_names=TECH_NAMES + RANK_NAMES,
            feature_definitions=technical_definitions + RANK_DEFINITIONS,
        ),
    }
    return panels, {
        "exclusions": dict(lost),
        "undefined_by_column_after_warm_up": dict(missing),
        "technical_rows_before_rank_filter": sum(technical_dates.values()),
        "technical_dates_before_rank_filter": len(technical_dates),
    }


def diagnostics(panel: PanelFeatureMatrix) -> dict[str, object]:
    x = np.asarray(panel.feature_matrix, dtype=float)
    y = np.array([float(row.target_value) for row in panel.rows])
    folds = WalkForwardSplitter().split_panel(panel, WALK).folds

    def correlation(a: np.ndarray, b: np.ndarray) -> float | None:
        return float(np.corrcoef(a, b)[0, 1]) if len(a) >= 2 and np.ptp(a) and np.ptp(b) else None

    associations = []
    for fold in folds:
        fx = np.asarray([row.feature_values for row in fold.test_rows], dtype=float)
        fy = np.asarray([row.target_value for row in fold.test_rows], dtype=float)
        associations.append([correlation(fx[:, i], fy) for i in range(x.shape[1])])
    return {
        "columns": {
            name: {
                "quantiles_0_25_50_75_100": np.quantile(x[:, i], [0, 0.25, 0.5, 0.75, 1]).tolist(),
                "mean": float(x[:, i].mean()),
                "std": float(x[:, i].std()),
                "missing_matched": int((~np.isfinite(x[:, i])).sum()),
                "zero_variance": bool(np.ptp(x[:, i]) == 0),
                "pearson_target": correlation(x[:, i], y),
                "pearson_target_by_test_fold": [a[i] for a in associations],
            }
            for i, name in enumerate(panel.feature_names)
        },
        "high_correlation": [
            (name, panel.feature_names[j], r)
            for i, name in enumerate(panel.feature_names)
            for j in range(i)
            if (r := correlation(x[:, i], x[:, j])) is not None and abs(r) >= 0.9
        ],
    }


def population(panel: PanelFeatureMatrix) -> dict[str, object]:
    breadth = Counter(panel.observation_dates)
    return {
        "rows": len(panel.rows),
        "dates": len(breadth),
        "instruments": [str(i) for i in panel.instrument_ids],
        "breadth_min_median_max": [
            min(breadth.values()),
            median(breadth.values()),
            max(breadth.values()),
        ],
        "by_instrument_year": dict(
            sorted(
                Counter(f"{r.instrument_id}/{r.observation_date.year}" for r in panel.rows).items()
            )
        ),
    }


def main() -> None:
    cohort, exclusions, calendar, securities, audit = load_frozen_inputs()
    report, full = assess(securities, calendar, date(2017, 9, 29), date(2023, 12, 31))
    if full is None:
        raise ValueError("Frozen development input is empty")
    base = development(full)
    if fingerprint(base.rows) != DATASET_HASH or fingerprint(audit) != AUDIT_HASH:
        raise ValueError("Original M5.3 development panel or audit differs from frozen evidence")
    findings = cast(dict[str, dict[str, object]], report["instruments"])
    eligible = tuple(s for s in securities if not findings[s.isin]["problems"])
    panels, losses = build_matched(base, eligible, calendar)
    days = tuple(d for d in calendar.scheduled if d < CUTOFF)
    sessions = SessionEvidence(
        days[0], days[-1], days, calendar.confirmed.intersection(days), calendar.reference
    )
    config = ResearchConfig(
        evaluation_partition="test",
        overlap_policy="earliest_fold",
        bootstrap=DateBlockBootstrapConfig(sessions=sessions),
    )
    design = {
        "definitions": {k: p.feature_definitions for k, p in panels.items()},
        "walk": WALK,
        "research": config,
        "ridge_alpha": 1,
        "models": ["linear_regression", "ridge_regression", "zero_return", "train_mean"],
        "ablation": ABLATIONS,
        "cohort": cohort,
        "exclusions": exclusions,
    }
    freeze = {
        "design": design,
        "design_hash": fingerprint(design),
        "panels": {k: fingerprint(p.rows) for k, p in panels.items()},
        "base_hash": DATASET_HASH,
    }
    path = DATA / "m61-freeze.json"
    encoded = dump(freeze)
    if path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise ValueError("M6.1 frozen configuration or panel changed")
    path.write_text(encoded, encoding="utf-8")
    print("Frozen configuration", freeze["design_hash"], flush=True)

    regimes = TrailingReturnRegimeClassifier("return_window_20")
    service = PredictionResearchService()
    suites = {
        k: service.run(p, WALK, config=config, regime_classifier=regimes) for k, p in panels.items()
    }
    folds = WalkForwardSplitter().split_panel(panels["A"], WALK).folds
    majority: dict[tuple[UUID, date], tuple[int, int]] = {}
    for fold in folds:
        counts = Counter(sign(float(r.target_value)) for r in fold.train_rows)
        direction = max((1, -1, 0), key=lambda value: counts[value])
        for row in fold.test_rows:
            majority.setdefault(
                (row.instrument_id, row.observation_date),
                (direction, sign(float(row.target_value))),
            )
    lookup = {
        k: {e.model_config.model_name: e for e in suite.experiments} for k, suite in suites.items()
    }
    grid, length = date_grid(panels["A"], days)
    comparisons = {}
    for k, experiments in lookup.items():
        for name, exp in experiments.items():
            keys = {(p.instrument_id, p.observation_date) for p in exp.out_of_sample_predictions}
            if keys != majority.keys() or len(keys) != len(exp.out_of_sample_predictions):
                raise ValueError("Model test populations differ")
            if k != "A" and exp.model_config.model_type in (
                "linear_regression",
                "ridge_regression",
            ):
                comparisons[f"{k}_vs_A_{name}"] = compare_reports(
                    exp, lookup["A"][name], config, grid, length
                )
                if k == "D":
                    comparisons[f"D_vs_B_{name}"] = compare_reports(
                        exp, lookup["B"][name], config, grid, length
                    )
    ablation = service.ablate(
        panels["B"],
        WALK,
        RidgeRegressionBaselineModel(alpha=1.0),
        exclude_groups=ABLATIONS,
        regime_classifier=regimes,
        config=config,
    )
    result = {
        "design_hash": freeze["design_hash"],
        "panels": freeze["panels"],
        "original": population(base),
        "matched": population(panels["D"]),
        "losses": losses,
        "original_folds": len(WalkForwardSplitter().split_panel(base, WALK).folds),
        "folds": [
            {
                name: [rows[0].observation_date, rows[-1].observation_date, len(rows)]
                for name, rows in (
                    ("train", f.train_rows),
                    ("validation", f.val_rows),
                    ("test", f.test_rows),
                )
            }
            for f in folds
        ],
        "majority_accuracy": sum(a == b for a, b in majority.values()) / len(majority),
        "diagnostics": diagnostics(panels["D"]),
        "cohort_identities": {str(s.instrument_id): s.isin for s in securities},
        "suites": suites,
        "matched_comparisons": comparisons,
        "technical_ridge_ablation": ablation,
    }
    digest = fingerprint(result)
    (DATA / "m61-results.json").write_text(
        json.dumps(json.loads(dump({"results_hash": digest, "result": result})), indent=2),
        encoding="utf-8",
    )
    print("Results fingerprint", digest)


if __name__ == "__main__":
    main()
