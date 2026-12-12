"""Reproduce M6.2 on the verified M6.1 development population."""

import json
import platform
from collections import Counter
from dataclasses import replace
from datetime import date
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from typing import Any, cast

from scripts.run_m53 import CUTOFF, DATA, development, dump, fingerprint, load_frozen_inputs, sign
from scripts.run_m61 import AUDIT_HASH, DATASET_HASH, WALK, build_matched

from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.research import DateBlockBootstrapConfig, ResearchConfig, SessionEvidence
from app.domain.prediction.validation import ModelConfig, ValidationExperimentReport
from app.services.prediction.historical_readiness import assess
from app.services.prediction.predictive_validator import (
    PredictiveValidationService,
    TrailingReturnRegimeClassifier,
)
from app.services.prediction.research import PredictionResearchService
from app.services.prediction.research_comparison import compare_reports, date_grid
from app.services.prediction.tree_models import (
    FIXED,
    SEED,
    SPACES,
    TreeRegressor,
    ValidationSelection,
)
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter

PANEL_HASHES = {
    "A": "a80a897611c9442fba917e9a243b522d006e0e959a42bb131ef049cdecb715be",
    "B": "45dcc485482db5394a8f63c4969f110a594260d2d815c98a3ae5fc1f9c09955b",
    "D": "aa0f39436d9352c313dd1b89e0dbddc18d44249f7e2d3eb0e08bcdfebcdec049",
}
REFERENCE_HASH = "40dc6c10dea16087ecda8af8e4697caeed1574253d535c9db83b720afc40feb1"


def load_panels() -> tuple[dict[str, PanelFeatureMatrix], SessionEvidence]:
    _, _, calendar, securities, audit = load_frozen_inputs()
    report, full = assess(securities, calendar, date(2017, 9, 29), date(2023, 12, 31))
    if full is None or fingerprint(audit) != AUDIT_HASH:
        raise ValueError("M5.3 input mismatch")
    base = development(full)
    if fingerprint(base.rows) != DATASET_HASH:
        raise ValueError("M5.3 development fingerprint mismatch")
    findings = cast(dict[str, dict[str, object]], report["instruments"])
    panels, _ = build_matched(
        base, tuple(s for s in securities if not findings[s.isin]["problems"]), calendar
    )
    if {k: fingerprint(p.rows) for k, p in panels.items()} != PANEL_HASHES:
        raise ValueError("M6.1 panel fingerprint mismatch")
    days = tuple(d for d in calendar.scheduled if d < CUTOFF)
    return panels, SessionEvidence(
        days[0], days[-1], days, calendar.confirmed.intersection(days), calendar.reference
    )


def require_matched(
    report: ValidationExperimentReport, reference: ValidationExperimentReport
) -> None:
    left, right = report.out_of_sample_predictions, reference.out_of_sample_predictions
    if (
        len(left) != len(right)
        or not left
        or any(
            a.predicted_return is None
            or a.realization_date >= CUTOFF
            or replace(a, predicted_return=b.predicted_return) != b
            for a, b in zip(left, right, strict=True)
        )
    ):
        raise ValueError("Incomplete or mismatched development predictions")


def write_freeze(path: Path, design: dict[str, Any]) -> str:
    digest = fingerprint(design)
    encoded = dump({"design": design, "hash": digest})
    if path.exists() and path.read_text() != encoded:
        raise ValueError("Existing M6.2 experiment design differs")
    path.write_text(encoded)
    return digest


def measured(value: float | None) -> float:
    if value is None:
        raise ValueError("Expected a defined metric on the frozen evaluation sample")
    return value


def main() -> None:
    original = json.loads((DATA / "m61-results.json").read_text())["result"]
    if fingerprint(original) != REFERENCE_HASH:
        raise ValueError("Restore original M6.1 reference results")
    panels, sessions = load_panels()
    config = ResearchConfig(
        evaluation_partition="test",
        overlap_policy="earliest_fold",
        bootstrap=DateBlockBootstrapConfig(sessions=sessions),
    )
    design = {
        "panels": PANEL_HASHES,
        "features": {k: p.feature_names for k, p in panels.items()},
        "seed": SEED,
        "threads": 1,
        "spaces": SPACES,
        "fixed": FIXED,
        "walk": WALK,
        "research": config,
        "selection": "minimum validation RMSE; first candidate on exact ties; train only",
        "permutation": "three validation row permutations; common orders; seed plus fold index",
        "regime": "return_window_20",
        "versions": {
            n: version(n) for n in ("numpy", "scipy", "scikit-learn", "xgboost", "lightgbm")
        },
        "python": platform.python_version(),
    }
    design_hash = write_freeze(DATA / "m62-freeze.json", design)
    folds = WalkForwardSplitter().split_panel(panels["A"], WALK).folds
    if len(folds) != 6:
        raise ValueError("Expected six matched development folds")
    hits = total = 0
    for fold in folds:
        counts = Counter(sign(float(r.target_value)) for r in fold.train_rows)
        direction = max((1, -1, 0), key=counts.__getitem__)
        hits += sum(sign(float(r.target_value)) == direction for r in fold.test_rows)
        total += len(fold.test_rows)
    if total != 7459 or hits / total != original["majority_accuracy"]:
        raise ValueError("Training-majority reference changed")

    result: dict[str, Any] = {
        "design_hash": design_hash,
        "majority": {"hits": hits, "total": total, "accuracy": hits / total},
        "references": {},
        "trees": {},
    }
    timings = {}
    lines = [
        "M6.2 development experiments. Errors and bias in percentage points; accuracy in percent.",
        f"Training-majority: {hits}/{total} = {100 * hits / total:.4f}%",
    ]
    regimes = TrailingReturnRegimeClassifier("return_window_20")
    for k, panel in panels.items():
        grid, minimum = date_grid(panel, sessions.scheduled)
        suite = PredictionResearchService().run(
            panel, WALK, config=config, regime_classifier=regimes
        )
        if fingerprint(suite) != fingerprint(original["suites"][k]):
            raise ValueError(f"Reference reproduction failed for {k}")
        result["references"][k] = suite
        ref = suite.experiments[0]
        lines.append(f"\n{k} references (MAE, RMSE, accuracy)")
        for e in suite.experiments:
            m = e.aggregate_regression_metrics
            lines.append(
                f"{e.model_config.model_name}: {100 * measured(m.mae):.5f} {100 * measured(m.rmse):.5f} {100 * measured(m.directional_accuracy):.3f}"
            )
        for family in SPACES:
            label = f"{k}/{family}"
            selector = ValidationSelection(family)
            exp = PredictiveValidationService().validate_model(
                panel,
                WALK,
                TreeRegressor(family),
                evaluation_partition="test",
                regime_classifier=regimes,
                validation_fit=selector.fit,
            )
            exp = replace(
                exp,
                model_config=ModelConfig(
                    family,
                    family,
                    (("selection", "per-fold validation RMSE"), ("design", design_hash)),
                ),
            )
            require_matched(exp, ref)
            paired = {
                e.model_config.model_name: compare_reports(exp, e, config, grid, minimum)
                for e in suite.experiments
            }
            result["trees"][label] = {
                "report": exp,
                "fold_selection": selector.folds,
                "comparisons": paired,
            }
            timings[label] = selector.fit_seconds
            metrics = exp.aggregate_regression_metrics
            ic = exp.aggregate_cross_sectional_metrics
            lines.append(
                f"\n{label}: MAE {100 * measured(metrics.mae):.5f}, RMSE {100 * measured(metrics.rmse):.5f}, accuracy {100 * measured(metrics.directional_accuracy):.3f}, bias {100 * measured(metrics.prediction_bias):.4f}, R2 {metrics.r2}, IC {ic.mean_rank_ic}, IC SD {ic.rank_ic_std}, coverage {metrics.coverage}"
            )
            for name, c in paired.items():
                a = c.aggregate
                gains = [
                    measured(f.performance.relative_rmse_improvement) for f in c.temporal.folds
                ]
                lines.append(
                    f"vs {name}: MAE {100 * measured(a.relative_mae_improvement):+.3f}%, RMSE {100 * measured(a.relative_rmse_improvement):+.3f}%, relative R2 {measured(a.reference_relative_r2_oos):.5f}, median fold RMSE improvement {100 * median(gains):+.3f}%, wins {sum(g > 0 for g in gains)}/6"
                )
            for reg in exp.regime_evaluations:
                lines.append(
                    f"{reg.regime_label}: RMSE {100 * measured(reg.regression_metrics.rmse):.4f}, IC {reg.cross_sectional_metrics.mean_rank_ic}"
                )
            for i, (f, sel) in enumerate(zip(exp.fold_results, selector.folds, strict=True)):
                index = sel["candidate"]
                lines.append(
                    f"Fold {i + 1} candidate {index + 1}: train/validation/test RMSE {sel['train_rmse'] * 100:.3f}/{sel['validation_rmse'][index] * 100:.3f}/{100 * measured(f.regression_metrics.rmse):.3f}; parameters {sel['parameters']}"
                )
            for method in ("native", "permutation"):
                top = Counter(max(s[method], key=s[method].get) for s in selector.folds)
                avg = {n: mean(s[method][n] for s in selector.folds) for n in panel.feature_names}
                lines.append(
                    f"{method}: top in each fold {dict(top)}; top means {sorted(avg.items(), key=lambda item: -item[1])[:3]}"
                )
            lines.append(f"Candidate training time {sum(map(sum, selector.fit_seconds)):.2f}s")
            print(label, "complete", flush=True)
    digest = fingerprint(result)
    (DATA / "m62-results.json").write_text(
        dump({"results_hash": digest, "result": result, "fit_seconds": timings})
    )
    (DATA / "m62-summary.txt").write_text(
        "\n".join(lines + [f"\nDesign {design_hash}", f"Results {digest}"]), encoding="utf-8"
    )
    print(design_hash, digest)


if __name__ == "__main__":
    main()
