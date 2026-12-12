from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from scripts.run_m62 import require_matched, write_freeze

from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.services.prediction.models import FittedReturnModel, TrainingMeanBaselineModel
from app.services.prediction.predictive_validator import PredictiveValidationService
from app.services.prediction.tree_models import SPACES, TreeRegressor, ValidationSelection
from app.services.prediction.walk_forward_splitter import WalkForwardSplitter
from tests.unit.test_m3_predictive_validation import _make_synthetic_linear_panel


@pytest.mark.parametrize("family", list(SPACES))
def test_selects_validation_minimum_and_reproduces_forecasts(family: str) -> None:
    rng = np.random.default_rng(35)
    x = rng.normal(size=(320, 2))
    y = np.square(x[:, 0]) - x[:, 1]
    v, vy = x[-80:], y[-80:]
    names = ("x", "z")
    fitted = [
        TreeRegressor(family, i).fit(x[:-80], y[:-80], names) for i in range(len(SPACES[family]))
    ]
    independent = [np.linalg.norm(model.predict(v) - vy) / np.sqrt(len(v)) for model in fitted]
    selector = ValidationSelection(family)
    result = selector.fit(x[:-80], y[:-80], v, vy, names)
    np.testing.assert_allclose(selector.folds[0]["validation_rmse"], independent)
    winner = int(np.argmin(independent))
    assert selector.folds[0]["candidate"] == winner
    np.testing.assert_array_equal(result.predict(v), fitted[winner].predict(v))
    assert set(selector.folds[0]["permutation"]) == set(names)
    with pytest.raises(ValueError, match="non-finite"):
        result.predict(np.full_like(v, np.nan))
    with pytest.raises(ValueError, match="sample count"):
        TreeRegressor(family).fit(x, y[1:], names)


def test_validation_callback_receives_training_scaled_validation_rows_only() -> None:
    source = _make_synthetic_linear_panel(num_dates=110)
    delta = timedelta(days=1200)
    panel = replace(
        source,
        rows=tuple(
            replace(
                r,
                observation_date=r.observation_date - delta,
                realization_date=r.realization_date - delta,
            )
            for r in source.rows
        ),
    )
    walk = WalkForwardConfig("expanding", 40, 32, 32, 32, True, 2)
    folds = WalkForwardSplitter().split_panel(panel, walk).folds
    assert len(folds) == 1
    f = folds[0]
    train = np.array([r.feature_values for r in f.train_rows], dtype=float)
    val = np.array([r.feature_values for r in f.val_rows], dtype=float)
    model = TrainingMeanBaselineModel()

    def check(
        x: np.ndarray, y: np.ndarray, v: np.ndarray, vy: np.ndarray, names: tuple[str, ...]
    ) -> FittedReturnModel:
        np.testing.assert_allclose(x, (train - train.mean(axis=0)) / train.std(axis=0), atol=1e-12)
        np.testing.assert_allclose(v, (val - train.mean(axis=0)) / train.std(axis=0), atol=1e-12)
        np.testing.assert_array_equal(vy, [float(r.target_value) for r in f.val_rows])
        assert max(r.realization_date for r in f.val_rows) < min(
            r.observation_date for r in f.test_rows
        )
        return model.fit(x, y, names)

    validator = PredictiveValidationService()
    ref = validator.validate_model(panel, walk, model, evaluation_partition="test")
    report = validator.validate_model(
        panel, walk, model, evaluation_partition="test", validation_fit=check
    )
    require_matched(report, ref)
    assert report.aggregate_regression_metrics == ref.aggregate_regression_metrics
    pred = report.out_of_sample_predictions[0]
    for altered in (
        replace(pred, predicted_return=None),
        replace(pred, realization_date=pred.realization_date + timedelta(days=1200)),
        replace(pred, fold_index=5),
    ):
        with pytest.raises(ValueError, match="mismatched"):
            require_matched(
                replace(
                    report,
                    out_of_sample_predictions=(altered, *report.out_of_sample_predictions[1:]),
                ),
                ref,
            )


def test_freeze_detects_changed_search_space(tmp_path: Path) -> None:
    path = tmp_path / "design.json"
    digest = write_freeze(path, {"seed": 62, "space": SPACES})
    assert write_freeze(path, {"space": SPACES, "seed": 62}) == digest
    with pytest.raises(ValueError, match="differs"):
        write_freeze(path, {"seed": 62, "space": {}})
