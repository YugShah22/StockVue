"""Baseline statistical return-prediction models for M3 predictive validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from app.domain.prediction.validation import ModelConfig


def _validate_fit_inputs(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: tuple[str, ...],
) -> tuple[int, int]:
    if not isinstance(X_train, np.ndarray) or not isinstance(y_train, np.ndarray):
        raise TypeError("X_train and y_train must be numpy.ndarray instances")
    if X_train.ndim != 2:
        raise ValueError(f"X_train must be 2D, got {X_train.ndim}D")
    if y_train.ndim != 1:
        raise ValueError(f"y_train must be 1D, got {y_train.ndim}D")
    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"X_train sample count ({X_train.shape[0]}) does not match y_train ({y_train.shape[0]})"
        )
    if X_train.shape[0] == 0:
        raise ValueError("Cannot fit model on empty training data")
    if X_train.shape[1] != len(feature_names):
        raise ValueError(
            f"X_train feature count ({X_train.shape[1]}) does not match feature_names ({len(feature_names)})"
        )
    if not bool(np.all(np.isfinite(X_train))):
        raise ValueError("X_train contains non-finite values (NaN or Inf)")
    if not bool(np.all(np.isfinite(y_train))):
        raise ValueError("y_train contains non-finite values (NaN or Inf)")
    return int(X_train.shape[0]), int(X_train.shape[1])


def _validate_predict_inputs(X: np.ndarray, expected_features: int) -> np.ndarray:
    if not isinstance(X, np.ndarray):
        raise TypeError(f"X must be a numpy.ndarray, got {type(X).__name__}")
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got {X.ndim}D")
    if X.shape[1] != expected_features:
        raise ValueError(
            f"X feature count ({X.shape[1]}) does not match fitted model ({expected_features})"
        )
    if not bool(np.all(np.isfinite(X))):
        raise ValueError("X contains non-finite values (NaN or Inf)")
    return np.asarray(X, dtype=np.float64)


class FittedReturnModel(ABC):
    """Immutable fitted predictor bound to one training fold."""

    @property
    @abstractmethod
    def model_config(self) -> ModelConfig: ...

    @property
    @abstractmethod
    def fitted_parameters(self) -> tuple[tuple[str, float], ...]: ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...


class ReturnModel(ABC):
    """Stateless baseline estimator interface fitted independently inside each fold."""

    @property
    @abstractmethod
    def model_config(self) -> ModelConfig: ...

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FittedReturnModel: ...


@dataclass(frozen=True)
class _FittedConstantReturnModel(FittedReturnModel):
    _config: ModelConfig
    _constant_value: float
    _n_features: int
    _param_name: str

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    @property
    def fitted_parameters(self) -> tuple[tuple[str, float], ...]:
        return ((self._param_name, self._constant_value),)

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_predict_inputs(X, self._n_features)
        out = np.full((arr.shape[0],), self._constant_value, dtype=np.float64)
        out.flags.writeable = False
        return out


class ZeroReturnBaselineModel(ReturnModel):
    """Naive benchmark predicting identically zero return."""

    def __init__(self, model_name: str = "zero_return") -> None:
        self._config = ModelConfig(model_name=model_name, model_type="zero_return")

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FittedReturnModel:
        _, n_features = _validate_fit_inputs(X_train, y_train, feature_names)
        return _FittedConstantReturnModel(
            _config=self._config,
            _constant_value=0.0,
            _n_features=n_features,
            _param_name="constant",
        )


class TrainingMeanBaselineModel(ReturnModel):
    """Benchmark predicting the fold's in-sample training target mean."""

    def __init__(self, model_name: str = "train_mean") -> None:
        self._config = ModelConfig(model_name=model_name, model_type="train_mean")

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FittedReturnModel:
        _, n_features = _validate_fit_inputs(X_train, y_train, feature_names)
        mean_y = float(np.mean(y_train, dtype=np.float64))
        return _FittedConstantReturnModel(
            _config=self._config,
            _constant_value=mean_y,
            _n_features=n_features,
            _param_name="train_mean",
        )


@dataclass(frozen=True)
class _FittedLinearModel(FittedReturnModel):
    _config: ModelConfig
    _intercept: float
    _weights: np.ndarray
    _feature_names: tuple[str, ...]

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    @property
    def fitted_parameters(self) -> tuple[tuple[str, float], ...]:
        params: list[tuple[str, float]] = [("intercept", self._intercept)]
        for name, weight in zip(self._feature_names, self._weights, strict=True):
            params.append((f"coef_{name}", float(weight)))
        return tuple(params)

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = _validate_predict_inputs(X, len(self._feature_names))
        preds = arr @ self._weights + self._intercept
        out = np.ascontiguousarray(preds, dtype=np.float64)
        out.flags.writeable = False
        return out


class LinearRegressionBaselineModel(ReturnModel):
    """Ordinary least squares linear baseline with unpenalized intercept via SVD."""

    def __init__(self, model_name: str = "linear_regression") -> None:
        self._config = ModelConfig(
            model_name=model_name,
            model_type="linear_regression",
            parameters=(("fit_intercept", "True"),),
        )

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FittedReturnModel:
        n_samples, _ = _validate_fit_inputs(X_train, y_train, feature_names)
        X_f = np.asarray(X_train, dtype=np.float64)
        y_f = np.asarray(y_train, dtype=np.float64)
        design = np.column_stack([np.ones(n_samples, dtype=np.float64), X_f])
        beta, _, _, _ = np.linalg.lstsq(design, y_f, rcond=None)
        intercept = float(beta[0])
        weights = np.ascontiguousarray(beta[1:], dtype=np.float64).copy()
        weights.flags.writeable = False
        return _FittedLinearModel(
            _config=self._config,
            _intercept=intercept,
            _weights=weights,
            _feature_names=feature_names,
        )


class RidgeRegressionBaselineModel(ReturnModel):
    """L2-regularized linear baseline solving ``(X_c^T X_c + alpha I) w = X_c^T y_c``."""

    def __init__(self, alpha: float = 1.0, model_name: str | None = None) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError(f"alpha must be numeric, got {type(alpha).__name__}")
        alpha_f = float(alpha)
        if not np.isfinite(alpha_f) or alpha_f <= 0.0:
            raise ValueError(
                f"RidgeRegressionBaselineModel alpha must be finite and > 0, got {alpha}"
            )
        self._alpha = alpha_f
        resolved_name = model_name if model_name is not None else f"ridge_alpha_{alpha_f:g}"
        self._config = ModelConfig(
            model_name=resolved_name,
            model_type="ridge_regression",
            parameters=(("alpha", f"{alpha_f:g}"), ("fit_intercept", "True")),
        )

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def model_config(self) -> ModelConfig:
        return self._config

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: tuple[str, ...],
    ) -> FittedReturnModel:
        _, n_features = _validate_fit_inputs(X_train, y_train, feature_names)
        X_f = np.asarray(X_train, dtype=np.float64)
        y_f = np.asarray(y_train, dtype=np.float64)

        x_mean = np.mean(X_f, axis=0, dtype=np.float64)
        y_mean = float(np.mean(y_f, dtype=np.float64))
        X_centered = X_f - x_mean
        y_centered = y_f - y_mean

        gram = X_centered.T @ X_centered
        gram += self._alpha * np.eye(n_features, dtype=np.float64)
        rhs = X_centered.T @ y_centered
        weights = np.linalg.solve(gram, rhs)
        intercept = y_mean - float(x_mean @ weights)

        weights_buf = np.ascontiguousarray(weights, dtype=np.float64).copy()
        weights_buf.flags.writeable = False
        return _FittedLinearModel(
            _config=self._config,
            _intercept=intercept,
            _weights=weights_buf,
            _feature_names=feature_names,
        )
