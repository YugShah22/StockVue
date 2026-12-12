"""CPU tree regressors and prespecified validation RMSE selection."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from app.domain.prediction.validation import ModelConfig
from app.services.prediction.models import (
    FittedReturnModel,
    ReturnModel,
    _validate_fit_inputs,
    _validate_predict_inputs,
)

SEED = 62
# Increasing depth, capacity and tree count. Exact ties retain the first candidate.
SPACES = {
    "forest": [
        {"n_estimators": n, "max_depth": d, "min_samples_leaf": leaf, "max_features": f}
        for n, d, leaf, f in ((48, 2, 80, 0.65), (64, 4, 40, 0.8), (80, 6, 20, 1.0))
    ],
    "xgboost": [
        {
            "n_estimators": n,
            "learning_rate": lr,
            "max_depth": d,
            "min_child_weight": w,
            "subsample": s,
            "reg_lambda": r,
        }
        for n, lr, d, w, s, r in (
            (32, 0.03, 1, 80, 1.0, 8.0),
            (48, 0.04, 2, 40, 0.9, 4.0),
            (64, 0.05, 3, 20, 0.8, 2.0),
        )
    ],
    "lightgbm": [
        {
            "n_estimators": n,
            "learning_rate": lr,
            "num_leaves": leaf,
            "max_depth": d,
            "min_child_samples": c,
            "reg_lambda": r,
        }
        for n, lr, leaf, d, c, r in (
            (32, 0.03, 2, 1, 80, 8.0),
            (48, 0.04, 4, 2, 40, 4.0),
            (64, 0.05, 8, 3, 20, 2.0),
        )
    ],
}
FIXED: dict[str, dict[str, Any]] = {
    "forest": {"criterion": "squared_error", "bootstrap": True},
    "xgboost": {
        "tree_method": "hist",
        "device": "cpu",
        "objective": "reg:squarederror",
        "importance_type": "gain",
    },
    "lightgbm": {
        "device_type": "cpu",
        "objective": "regression",
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
        "importance_type": "gain",
    },
}


@dataclass(frozen=True)
class FittedTree(FittedReturnModel):
    estimator: Any
    names: tuple[str, ...]
    config: ModelConfig
    native: tuple[float, ...]

    @property
    def model_config(self) -> ModelConfig:
        return self.config

    @property
    def fitted_parameters(self) -> tuple[tuple[str, float], ...]:
        return tuple(zip(self.names, self.native, strict=True))

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = _validate_predict_inputs(X, len(self.names))
        # Native LightGBM booster avoids sklearn's generated column-name warning.
        predictor = (
            self.estimator.booster_ if self.config.model_type == "lightgbm" else self.estimator
        )
        values = np.asarray(
            predictor.predict(x, num_threads=1)
            if self.config.model_type == "lightgbm"
            else predictor.predict(x),
            dtype=float,
        )
        if values.shape != (len(x),) or not np.isfinite(values).all():
            raise ValueError("Incomplete tree predictions")
        return values


class TreeRegressor(ReturnModel):
    def __init__(self, family: str, candidate: int = 0) -> None:
        if family not in SPACES or not 0 <= candidate < len(SPACES[family]):
            raise ValueError("Unknown tree configuration")
        self.family, self.candidate = family, candidate

    @property
    def model_config(self) -> ModelConfig:
        return ModelConfig(
            self.family, self.family, tuple((k, str(v)) for k, v in self.parameters.items())
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            **FIXED[self.family],
            **SPACES[self.family][self.candidate],
            "random_state": SEED,
            "n_jobs": 1,
        }

    def fit(
        self, X_train: np.ndarray, y_train: np.ndarray, feature_names: tuple[str, ...]
    ) -> FittedTree:
        _validate_fit_inputs(X_train, y_train, feature_names)
        factory: Any = {
            "forest": RandomForestRegressor,
            "xgboost": XGBRegressor,
            "lightgbm": LGBMRegressor,
        }[self.family]
        estimator = factory(**self.parameters).fit(X_train, y_train)
        native = np.asarray(estimator.feature_importances_, dtype=float)
        if native.sum():
            native = native / native.sum()
        return FittedTree(estimator, feature_names, self.model_config, tuple(map(float, native)))


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.square(actual - forecast)) ** 0.5)


class ValidationSelection:
    def __init__(self, family: str) -> None:
        self.family = family
        self.folds: list[dict[str, Any]] = []
        self.fit_seconds: list[list[float]] = []

    def fit(
        self, x: np.ndarray, y: np.ndarray, v: np.ndarray, vy: np.ndarray, names: tuple[str, ...]
    ) -> FittedTree:
        _validate_fit_inputs(v, vy, names)
        scores = []
        times = []
        models = []
        for index in range(len(SPACES[self.family])):
            start = perf_counter()
            fitted = TreeRegressor(self.family, index).fit(x, y, names)
            times.append(perf_counter() - start)
            scores.append(rmse(vy, fitted.predict(v)))
            models.append(fitted)
        winner = min(range(len(scores)), key=scores.__getitem__)
        selected = models[winner]
        # Common seeded row permutations across columns and candidates, validation only.
        permutations = np.random.default_rng(SEED + len(self.folds)).permuted(
            np.tile(np.arange(len(v)), (3, 1)), axis=1
        )
        importance = {}
        for col, name in enumerate(names):
            altered = v.copy()
            errors = []
            for order in permutations:
                altered[:, col] = v[order, col]
                errors.append(rmse(vy, selected.predict(altered)) - scores[winner])
            importance[name] = float(np.mean(errors))
        self.folds.append(
            {
                "candidate": winner,
                "validation_rmse": scores,
                "train_rmse": rmse(y, selected.predict(x)),
                "parameters": TreeRegressor(self.family, winner).parameters,
                "native": dict(selected.fitted_parameters),
                "permutation": importance,
            }
        )
        self.fit_seconds.append(times)
        return selected
