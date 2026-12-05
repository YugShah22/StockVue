from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from scripts import run_m53
from scripts.run_m53 import CUTOFF, development, fingerprint, sign

from tests.unit.test_m3_predictive_validation import _make_synthetic_linear_panel


def test_development_excludes_crossing_and_holdout_rows() -> None:
    panel = _make_synthetic_linear_panel()
    delta = CUTOFF - panel.rows[0].observation_date - timedelta(days=40)
    rows = tuple(
        replace(
            r,
            observation_date=r.observation_date + delta,
            realization_date=r.realization_date + delta,
        )
        for r in panel.rows
    )
    shifted = replace(
        panel,
        rows=rows,
        observation_start=rows[0].observation_date,
        observation_end=rows[-1].observation_date,
        instrument_summaries=(),
    )
    filtered = development(shifted)
    assert any(r.observation_date < CUTOFF <= r.realization_date for r in rows)
    assert filtered.rows == tuple(r for r in rows if r.realization_date < CUTOFF)
    assert fingerprint(filtered.rows) == fingerprint(development(shifted).rows)
    assert [sign(x) for x in (-1, 0, 1)] == [-1, 0, 1]


def test_checkout_manifests() -> None:
    assert len(run_m53.frozen("nse-restricted-cohort.csv").splitlines()) == 16
    assert len(run_m53.frozen("nse-restricted-exclusions.csv").splitlines()) == 6


def test_external_calendar_is_required_and_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_m53, "DATA", tmp_path)
    name = "nse-index-session-dates-2017-08-01-to-2024-10-31.txt"
    with pytest.raises(FileNotFoundError, match="Missing M5.3 input"):
        run_m53.frozen(name)
    (tmp_path / name).write_text("2024-03-02")
    with pytest.raises(ValueError, match="Frozen evidence changed"):
        run_m53.frozen(name)
