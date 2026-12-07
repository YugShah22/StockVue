"""Run the frozen M5.3 development experiment from backend."""

import csv
import hashlib
import io
import json
import platform
import time
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from datetime import date
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import cast
from uuid import UUID

from scripts.assess_historical import calendar_evidence, load_securities
from scripts.ingest_historical import verify_target
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import settings
from app.domain.prediction.panel_dataset import PanelFeatureMatrix
from app.domain.prediction.research import DateBlockBootstrapConfig, ResearchConfig, SessionEvidence
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.historical_readiness import Security, assess
from app.services.prediction.historical_readiness import SessionEvidence as Calendar
from app.services.prediction.models import (
    LinearRegressionBaselineModel,
    RidgeRegressionBaselineModel,
)
from app.services.prediction.predictive_validator import TrailingReturnRegimeClassifier
from app.services.prediction.research import PredictionResearchService
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter

DATA = Path(__file__).resolve().parents[1] / "data"
HASHES = {
    "nse-restricted-cohort.csv": "FE1E5BD7BD163E70E664A3635167A5ADC08243AE50DA93A2D7EF018840CFB7FF",
    "nse-restricted-exclusions.csv": "4A861276CCFE96C2E879FF53D9E4C68CF7CF46833AB344C7082C1ED64609986E",
    "nse-index-session-dates-2017-08-01-to-2024-10-31.txt": "9DC504AD84C82A590D26D2EE0CB71A49F82AF56F6AB933592B7B8F61A5718327",
}
CUTOFF = date(2024, 1, 1)


def encode(obj: object) -> object:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: getattr(obj, f.name)
            for f in fields(obj)
            if f.name not in ("created_at", "experiment_id", "predictions")
        }
    if isinstance(obj, frozenset):
        return sorted(obj)
    return str(obj)


def dump(obj: object) -> str:
    return json.dumps(obj, default=encode, sort_keys=True, allow_nan=False)


def fingerprint(obj: object) -> str:
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def development(panel: PanelFeatureMatrix) -> PanelFeatureMatrix:
    rows = tuple(r for r in panel.rows if r.observation_date <= r.realization_date < CUTOFF)
    if not rows:
        raise ValueError("No realized development rows")
    return replace(
        panel,
        rows=rows,
        observation_end=max(r.observation_date for r in rows),
        instrument_summaries=(),
        instrument_ids=tuple(sorted({r.instrument_id for r in rows})),
    )


def sign(value: float) -> int:
    return int(value > 0) - int(value < 0)


def required(path: Path) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"Missing M5.3 input {path}. See README reproduction requirements.")
    return path.read_bytes()


def frozen(name: str) -> str:
    manifest = name.endswith(".csv")
    raw = required((Path(__file__).parent if manifest else DATA) / name)
    if manifest:
        raw = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest().upper() != HASHES[name]:
        raise ValueError(f"Frozen evidence changed: {name}")
    return raw.decode("utf-8-sig")


def load_frozen_inputs() -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    Calendar,
    tuple[Security, ...],
    list[tuple[str, str, int, str]],
]:
    cohort = list(csv.DictReader(io.StringIO(frozen("nse-restricted-cohort.csv"))))
    exclusions = list(csv.DictReader(io.StringIO(frozen("nse-restricted-exclusions.csv"))))
    names = {row["research_isin"]: row["symbol"] for row in cohort}
    excluded = {(row["symbol"], date.fromisoformat(row["session"])) for row in exclusions}
    raw = frozen("nse-index-session-dates-2017-08-01-to-2024-10-31.txt")
    sessions = tuple(sorted(set(map(date.fromisoformat, raw.splitlines())) | {date(2024, 3, 2)}))
    audit = cast(list[tuple[str, str, int, str]], json.loads(required(DATA / "m53-split.json")))
    verify_target(settings.ENVIRONMENT, settings.database_url)
    engine = create_engine(settings.database_url, connect_args={"connect_timeout": 5})
    with engine.connect() as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        if tuple(
            connection.exec_driver_sql("SELECT current_database(),current_schema()").one()
        ) != ("stockvue", "public"):
            raise ValueError("Expected stockvue.public")
        with Session(connection) as session:
            short = calendar_evidence(session)
            if tuple(d for d in sessions if short.start <= d <= short.end) != short.scheduled:
                raise ValueError("Research calendar mismatch")
            securities = tuple(s for s in load_securities(session) if s.isin in names)
    if len(securities) != len(names) or {s.isin for s in securities} != set(names):
        raise ValueError("Missing or duplicate frozen cohort instruments in stockvue")
    filtered = tuple(
        replace(
            s, bars=tuple(b for b in s.bars if (names[s.isin], b.timestamp.date()) not in excluded)
        )
        for s in securities
    )
    calendar = Calendar(
        sessions[0],
        sessions[-1],
        sessions,
        frozenset(sessions),
        "NSE historicalOR/indicesHistory plus NSE/MSD/60677",
    )
    return cohort, exclusions, calendar, filtered, audit


def main() -> None:
    start = time.monotonic()
    cohort, exclusions, calendar, filtered, audit = load_frozen_inputs()
    sessions = calendar.scheduled
    report, full = assess(filtered, calendar, date(2017, 9, 29), date(2024, 9, 30))
    if full is None:
        raise ValueError("No eligible panel. Restore frozen membership, bars and calendar.")
    panel = development(full)
    if (
        len(panel.rows),
        len(set(panel.observation_dates)),
        sum(r.observation_date >= CUTOFF for r in full.rows),
        report["holdout_dates"],
        len(full.rows),
    ) != (14011, 1528, 2002, 187, 16207):
        raise ValueError("Frozen population changed")
    days = tuple(d for d in sessions if d < CUTOFF)
    evidence = SessionEvidence(days[0], days[-1], days, frozenset(days), calendar.reference)
    fin = next(s for s in filtered if s.isin == "INE918I01026")
    closes = {str(b.timestamp.date()): str(b.close) for b in fin.bars}
    i = days.index(date(2022, 9, 13))
    if [a[0] for a in audit] != list(map(str, days[i - 40 : i + 41])) or any(
        closes[d] != c for d, c, _, _ in audit
    ):
        raise ValueError("Split window changed")
    walk = WalkForwardConfig("expanding", 504, 126, 126, 126, True, 2)
    options = ResearchConfig(
        evaluation_partition="test",
        overlap_policy="earliest_fold",
        bootstrap=DateBlockBootstrapConfig(sessions=evidence),
    )
    models = [LinearRegressionBaselineModel(), RidgeRegressionBaselineModel(alpha=1.0)]
    regimes = TrailingReturnRegimeClassifier(panel.feature_names[0])
    config = {
        "walk": walk,
        "research": options,
        "features": panel.feature_definitions,
        "target": panel.target_definition,
        "models": [m.model_config for m in models],
        "baselines": ["zero_return", "train_mean"],
        "regime": regimes.regime_definition,
        "ablation": "leave each feature out",
        "majority_tie_order": [1, -1, 0],
    }
    metadata = {
        "config": config,
        "config_hash": fingerprint(config),
        "dataset_hash": fingerprint(panel.rows),
        "sources": HASHES,
        "cohort": cohort,
        "exclusions": exclusions,
        "split_hash": fingerprint(audit),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "sqlalchemy": version("sqlalchemy"),
        "limitations": "Scheduled entrants only. Retrospective pilot. September 2021 notice unread. Partial action history. Bajaj Finserv action factor 5 versus NSE 10, adjusted closes verified. Price returns exclude dividends.",
    }
    freeze = DATA / "m53-freeze.json"
    for key, expected_hash in {
        "config_hash": "0de2fde30cd036186292283da7e99b75c8edede1cd959fa3b71372fff99face9",
        "dataset_hash": "1a1138331a9a51f481a6dd56ce9df8c231059d692ecec57c47dfdb38091c06a6",
        "split_hash": "d44fbe048239eadde516b8922dc97ad81db8acdbf6abecd914a78315f6df8e60",
    }.items():
        if metadata[key] != expected_hash:
            raise ValueError(f"Frozen M5.3 {key} mismatch. Restore the original inputs.")
    freeze.write_text(dump(metadata))
    folds = WalkForwardSplitter().split_panel(panel, walk).folds
    expected: dict[tuple[UUID, date], tuple[Decimal, date, int]] = {}
    majority = []
    for fold in folds:
        counts = Counter(sign(float(r.target_value)) for r in fold.train_rows)
        direction = max((1, -1, 0), key=lambda k: counts[k])
        majority.append(direction)
        for r in fold.test_rows:
            expected.setdefault(
                (r.instrument_id, r.observation_date),
                (r.target_value, r.realization_date, direction),
            )
    service = PredictionResearchService()
    suite = service.run(panel, walk, models, config=options, regime_classifier=regimes)
    ablations = [
        service.ablate(
            panel,
            walk,
            m,
            exclude_groups={n: (n,) for n in panel.feature_names},
            config=options,
            regime_classifier=regimes,
        )
        for m in models
    ]
    for exp in (*suite.experiments, *(v.experiment for a in ablations for v in a.variants)):
        actual = {
            (p.instrument_id, p.observation_date): (p.actual_return, p.realization_date)
            for p in exp.out_of_sample_predictions
        }
        if len(actual) != len(exp.out_of_sample_predictions) or actual != {
            k: v[:2] for k, v in expected.items()
        }:
            raise ValueError("Evaluation keys or targets differ")
    results = {
        "suite": suite,
        "ablations": ablations,
        "majority": majority,
        "majority_accuracy": sum(sign(float(v)) == d for v, _, d in expected.values())
        / len(expected),
        "directions": Counter(sign(float(v)) for v, _, _ in expected.values()),
    }
    digest = fingerprint(results)
    (DATA / "m53-results.json").write_text(
        dump(
            {
                "metadata": metadata,
                "results": results,
                "results_hash": digest,
                "seconds": time.monotonic() - start,
            }
        )
    )
    print(digest)


if __name__ == "__main__":
    main()
