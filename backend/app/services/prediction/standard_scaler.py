"""Phase 5.5.2: Leakage-Safe Feature Standardization.

This module provides a custom NumPy-based StandardScaler that strictly enforces the
fundamental quantitative machine learning invariant:
    Fit on training data only. Never fit on validation, test, or inference data.

Key Architecture Components:
- StandardScaler: Stateless factory / entry-point service to fit training data.
- FittedStandardScaler: Immutable container holding learned parameters (means, scales),
  schema metadata, and transform methods. Learned parameters cannot mutate once fitted.
- PreprocessedSplit: Immutable container for standardized train/validation/test feature
  arrays and unscaled targets, with schema and array integrity validation.
- PreprocessedInferenceDataset: Immutable container for standardized inference feature
  arrays, strictly omitting targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.domain.features.feature_definition import FeatureDefinition
from app.services.prediction.ml_dataset_adapter import NumpyInferenceDataset, NumpySplit


@dataclass(frozen=True)
class FittedStandardScaler:
    """Immutable representation of a fitted StandardScaler.

    Parameters (means and population scales) are calculated exclusively from
    training data (NumpySplit.X_train) and frozen. All transformations against
    train, val, test, or future inference datasets reuse these exact parameters.
    """

    means: np.ndarray  # shape (D,), float64, C-contiguous, writeable=False
    scales: np.ndarray  # shape (D,), float64, C-contiguous, writeable=False
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]
    n_samples_seen: int

    def __post_init__(self) -> None:
        # 1. Validate n_samples_seen
        if isinstance(self.n_samples_seen, bool) or not isinstance(self.n_samples_seen, int):
            raise TypeError(
                f"n_samples_seen must be an int, got {type(self.n_samples_seen).__name__}"
            )
        if self.n_samples_seen <= 0:
            raise ValueError(
                f"n_samples_seen must be a positive integer, got {self.n_samples_seen}"
            )

        # 2. Validate feature schema
        if not isinstance(self.feature_names, (tuple, list)):
            raise TypeError(
                f"feature_names must be a tuple or list of str, got {type(self.feature_names).__name__}"
            )
        f_names = tuple(self.feature_names)
        for i, name in enumerate(f_names):
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"feature_names[{i}] must be a non-empty string, got {name!r}")
        if len(set(f_names)) != len(f_names):
            raise ValueError(f"feature_names must be unique; found duplicates in {f_names}")
        if len(f_names) == 0:
            raise ValueError("FittedStandardScaler must contain at least one feature")
        object.__setattr__(self, "feature_names", f_names)

        if not isinstance(self.feature_definitions, (tuple, list)):
            raise TypeError(
                f"feature_definitions must be a tuple or list of FeatureDefinition, got {type(self.feature_definitions).__name__}"
            )
        f_defs = tuple(self.feature_definitions)
        for i, d in enumerate(f_defs):
            if not isinstance(d, FeatureDefinition):
                raise TypeError(
                    f"feature_definitions[{i}] must be a FeatureDefinition, got {type(d).__name__}"
                )
        if len(f_names) != len(f_defs):
            raise ValueError(
                f"feature_names length ({len(f_names)}) must equal "
                f"feature_definitions length ({len(f_defs)})"
            )
        object.__setattr__(self, "feature_definitions", f_defs)

        num_features = len(f_names)

        # 3. Validate means array
        if not isinstance(self.means, np.ndarray):
            raise TypeError(f"means must be a numpy ndarray, got {type(self.means).__name__}")
        if self.means.dtype != np.float64:
            raise ValueError(f"means dtype must be float64, got {self.means.dtype}")
        if self.means.ndim != 1:
            raise ValueError(f"means must be a 1D array, got {self.means.ndim}D")
        if self.means.shape[0] != num_features:
            raise ValueError(
                f"means length ({self.means.shape[0]}) does not match feature count ({num_features})"
            )
        if not self.means.flags.c_contiguous:
            raise ValueError("means must be C-contiguous")
        if self.means.base is not None:
            raise ValueError("means must own its memory buffer (base is not None)")
        if self.means.flags.writeable:
            raise ValueError("means array must have writeable=False")
        if not bool(np.all(np.isfinite(self.means))):
            raise ValueError("means contains non-finite values (NaN, +inf, or -inf)")

        # 4. Validate scales array
        if not isinstance(self.scales, np.ndarray):
            raise TypeError(f"scales must be a numpy ndarray, got {type(self.scales).__name__}")
        if self.scales.dtype != np.float64:
            raise ValueError(f"scales dtype must be float64, got {self.scales.dtype}")
        if self.scales.ndim != 1:
            raise ValueError(f"scales must be a 1D array, got {self.scales.ndim}D")
        if self.scales.shape[0] != num_features:
            raise ValueError(
                f"scales length ({self.scales.shape[0]}) does not match feature count ({num_features})"
            )
        if not self.scales.flags.c_contiguous:
            raise ValueError("scales must be C-contiguous")
        if self.scales.base is not None:
            raise ValueError("scales must own its memory buffer (base is not None)")
        if self.scales.flags.writeable:
            raise ValueError("scales array must have writeable=False")
        if not bool(np.all(np.isfinite(self.scales))):
            raise ValueError("scales contains non-finite values (NaN, +inf, or -inf)")
        if not bool(np.all(self.scales > 0.0)):
            raise ValueError("scales elements must all be strictly positive")

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)

    @classmethod
    def fit(cls, split: NumpySplit) -> FittedStandardScaler:
        """Fit scaler parameters exclusively on training data from a NumpySplit.

        Parameters
        ----------
        split:
            A validated NumpySplit. Only split.X_train and schema metadata are read.
            split.X_val, split.X_test, and all target arrays are strictly ignored.

        Returns
        -------
        FittedStandardScaler:
            An immutable, frozen fitted scaler.
        """
        if not isinstance(split, NumpySplit):
            raise TypeError(f"split must be a NumpySplit instance, got {type(split).__name__}")

        return cls.fit_array(
            split.X_train,
            feature_names=split.feature_names,
            feature_definitions=split.feature_definitions,
        )

    @classmethod
    def fit_array(
        cls,
        X_train: np.ndarray,
        feature_names: tuple[str, ...],
        feature_definitions: tuple[FeatureDefinition, ...],
    ) -> FittedStandardScaler:
        """Fit scaler parameters exclusively on a 2D training feature matrix."""
        if not isinstance(X_train, np.ndarray):
            raise TypeError(f"X_train must be a numpy ndarray, got {type(X_train).__name__}")
        if X_train.ndim != 2:
            raise ValueError(f"X_train must be a 2D array, got {X_train.ndim}D")

        n_samples = X_train.shape[0]
        if n_samples == 0:
            raise ValueError("Training dataset cannot be empty; cannot fit scaler on 0 samples")

        num_features = len(feature_names)
        if num_features == 0:
            raise ValueError("Dataset must contain at least one feature")
        if X_train.shape[1] != num_features:
            raise ValueError(
                f"X_train feature width ({X_train.shape[1]}) does not match "
                f"feature_names count ({num_features})"
            )

        if not bool(np.all(np.isfinite(X_train))):
            raise ValueError("X_train contains non-finite values (NaN, +inf, or -inf)")

        means = np.mean(X_train, axis=0, dtype=np.float64)
        stds = np.std(X_train, axis=0, ddof=0, dtype=np.float64)
        scales = np.where(stds == 0.0, 1.0, stds).astype(np.float64, copy=False)

        means_buf = np.ascontiguousarray(means, dtype=np.float64).copy()
        means_buf.flags.writeable = False

        scales_buf = np.ascontiguousarray(scales, dtype=np.float64).copy()
        scales_buf.flags.writeable = False

        return cls(
            means=means_buf,
            scales=scales_buf,
            feature_names=feature_names,
            feature_definitions=feature_definitions,
            n_samples_seen=n_samples,
        )

    def _verify_schema_compatibility(
        self,
        feature_names: tuple[str, ...],
        feature_definitions: tuple[FeatureDefinition, ...],
    ) -> None:
        """Verify that incoming dataset features strictly match the fitted schema."""
        if len(feature_names) != len(self.feature_names):
            raise ValueError(
                f"Feature count mismatch: scaler expects {len(self.feature_names)} features, "
                f"got {len(feature_names)}"
            )

        if tuple(feature_names) != self.feature_names:
            raise ValueError(
                f"Feature names mismatch or reordered: scaler expects {self.feature_names}, "
                f"got {tuple(feature_names)}"
            )

        if tuple(feature_definitions) != self.feature_definitions:
            raise ValueError("Feature definitions mismatch against fitted scaler schema")

    def _transform_array(self, X: np.ndarray) -> np.ndarray:
        """Transform a feature array using the frozen means and scales."""
        if X.shape[0] == 0:
            out = np.empty((0, len(self.feature_names)), dtype=np.float64, order="C")
            out.flags.writeable = False
            return out

        # Standardize: z = (x - mean) / scale
        res = (X - self.means) / self.scales
        out = np.ascontiguousarray(res, dtype=np.float64)
        out.flags.writeable = False
        return out

    def transform_features(
        self,
        X: np.ndarray,
        feature_names: tuple[str, ...],
        feature_definitions: tuple[FeatureDefinition, ...],
    ) -> np.ndarray:
        """Validate schema + finiteness and standardize a raw feature array."""
        if not isinstance(X, np.ndarray):
            raise TypeError(f"X must be a numpy ndarray, got {type(X).__name__}")
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got {X.ndim}D")
        self._verify_schema_compatibility(feature_names, feature_definitions)
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"X feature width ({X.shape[1]}) does not match scaler ({len(self.feature_names)})"
            )
        if not bool(np.all(np.isfinite(X))):
            raise ValueError("X contains non-finite values (NaN, +inf, or -inf)")
        return self._transform_array(X)

    def transform_split(self, split: NumpySplit) -> PreprocessedSplit:
        """Standardize all partitions of a NumpySplit using training-fitted parameters.

        Transforms X_train, X_val, and X_test using the exact same means and scales.
        Target arrays y_train, y_val, and y_test are preserved without modification.
        """
        if not isinstance(split, NumpySplit):
            raise TypeError(f"split must be a NumpySplit instance, got {type(split).__name__}")

        self._verify_schema_compatibility(split.feature_names, split.feature_definitions)

        # Verify finite values on input partitions without modifying inputs
        for part_name, x_arr in (
            ("X_train", split.X_train),
            ("X_val", split.X_val),
            ("X_test", split.X_test),
        ):
            if not bool(np.all(np.isfinite(x_arr))):
                raise ValueError(f"{part_name} contains non-finite values")

        X_train_trans = self._transform_array(split.X_train)
        X_val_trans = self._transform_array(split.X_val)
        X_test_trans = self._transform_array(split.X_test)

        # Target arrays remain unscaled and read-only
        y_train = np.ascontiguousarray(split.y_train, dtype=np.float64).copy()
        y_train.flags.writeable = False
        y_val = np.ascontiguousarray(split.y_val, dtype=np.float64).copy()
        y_val.flags.writeable = False
        y_test = np.ascontiguousarray(split.y_test, dtype=np.float64).copy()
        y_test.flags.writeable = False

        return PreprocessedSplit(
            X_train=X_train_trans,
            y_train=y_train,
            X_val=X_val_trans,
            y_val=y_val,
            X_test=X_test_trans,
            y_test=y_test,
            feature_names=self.feature_names,
            feature_definitions=self.feature_definitions,
            source_split=split,
            scaler=self,
        )

    def transform_inference(
        self, inference_dataset: NumpyInferenceDataset
    ) -> PreprocessedInferenceDataset:
        """Standardize an unlabeled inference dataset using training-fitted parameters.

        Transforms X using the exact same means and scales. Target arrays are strictly omitted.
        """
        if not isinstance(inference_dataset, NumpyInferenceDataset):
            raise TypeError(
                f"inference_dataset must be a NumpyInferenceDataset instance, got {type(inference_dataset).__name__}"
            )

        self._verify_schema_compatibility(
            inference_dataset.feature_names, inference_dataset.feature_definitions
        )

        if not bool(np.all(np.isfinite(inference_dataset.X))):
            raise ValueError("inference_dataset.X contains non-finite values")

        X_trans = self._transform_array(inference_dataset.X)

        return PreprocessedInferenceDataset(
            X=X_trans,
            feature_names=self.feature_names,
            feature_definitions=self.feature_definitions,
            source_dataset=inference_dataset,
            scaler=self,
        )


class StandardScaler:
    """Entry point for fitting feature standard scalers on training partitions."""

    def fit(self, split: NumpySplit) -> FittedStandardScaler:
        """Fit scaler parameters on split.X_train only."""
        return FittedStandardScaler.fit(split)


@dataclass(frozen=True)
class PreprocessedSplit:
    """Immutable numerical representation of a standardized train/val/test split.

    Attributes:
        X_train: Standardized training feature array, shape (N_train, D), float64, read-only.
        y_train: Original unscaled training targets, shape (N_train,), float64, read-only.
        X_val: Standardized validation feature array, shape (N_val, D), float64, read-only.
        y_val: Original unscaled validation targets, shape (N_val,), float64, read-only.
        X_test: Standardized test feature array, shape (N_test, D), float64, read-only.
        y_test: Original unscaled test targets, shape (N_test,), float64, read-only.
        feature_names: Schema feature names, tuple[str, ...].
        feature_definitions: Schema feature definitions, tuple[FeatureDefinition, ...].
        source_split: Original untransformed NumpySplit reference.
        scaler: FittedStandardScaler used to transform this split.
    """

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]
    source_split: NumpySplit
    scaler: FittedStandardScaler

    def __post_init__(self) -> None:
        if not isinstance(self.source_split, NumpySplit):
            raise TypeError(
                f"source_split must be a NumpySplit, got {type(self.source_split).__name__}"
            )
        if not isinstance(self.scaler, FittedStandardScaler):
            raise TypeError(
                f"scaler must be a FittedStandardScaler, got {type(self.scaler).__name__}"
            )

        # Normalize feature_names
        if not isinstance(self.feature_names, (tuple, list)):
            raise TypeError(
                f"feature_names must be a tuple or list of str, got {type(self.feature_names).__name__}"
            )
        f_names = tuple(self.feature_names)
        for i, name in enumerate(f_names):
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"feature_names[{i}] must be a non-empty string, got {name!r}")
        if len(set(f_names)) != len(f_names):
            raise ValueError(f"feature_names must be unique; found duplicates in {f_names}")
        if len(f_names) == 0:
            raise ValueError("PreprocessedSplit must contain at least one feature")
        object.__setattr__(self, "feature_names", f_names)

        # Normalize feature_definitions
        if not isinstance(self.feature_definitions, (tuple, list)):
            raise TypeError(
                f"feature_definitions must be a tuple or list of FeatureDefinition, got {type(self.feature_definitions).__name__}"
            )
        f_defs = tuple(self.feature_definitions)
        for i, d in enumerate(f_defs):
            if not isinstance(d, FeatureDefinition):
                raise TypeError(
                    f"feature_definitions[{i}] must be a FeatureDefinition, got {type(d).__name__}"
                )
        if len(f_names) != len(f_defs):
            raise ValueError(
                f"feature_names length ({len(f_names)}) must equal "
                f"feature_definitions length ({len(f_defs)})"
            )
        object.__setattr__(self, "feature_definitions", f_defs)

        # Schema alignment with scaler
        if f_names != self.scaler.feature_names:
            raise ValueError("PreprocessedSplit.feature_names must match scaler.feature_names")
        if f_defs != self.scaler.feature_definitions:
            raise ValueError(
                "PreprocessedSplit.feature_definitions must match scaler.feature_definitions"
            )

        # Schema alignment with source_split
        if f_names != self.source_split.feature_names:
            raise ValueError(
                "PreprocessedSplit.feature_names must match source_split.feature_names"
            )
        if f_defs != self.source_split.feature_definitions:
            raise ValueError(
                "PreprocessedSplit.feature_definitions must match source_split.feature_definitions"
            )

        num_features = len(f_names)

        # Validate array properties
        for name in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"):
            arr = getattr(self, name)
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"PreprocessedSplit.{name} must be a numpy ndarray, got {type(arr).__name__}"
                )
            if arr.dtype != np.float64:
                raise ValueError(f"PreprocessedSplit.{name} dtype must be float64, got {arr.dtype}")
            if not arr.flags.c_contiguous:
                raise ValueError(f"PreprocessedSplit.{name} must be C-contiguous")
            if arr.base is not None:
                raise ValueError(
                    f"PreprocessedSplit.{name} must own its memory buffer (base is not None; non-owning views rejected)"
                )
            if arr.flags.writeable:
                raise ValueError(f"PreprocessedSplit.{name} array must have writeable=False")
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(
                    f"PreprocessedSplit.{name} contains non-finite values (NaN, +inf, or -inf)"
                )

        # Validate dimensions and shapes
        for x_name, y_name, expected_rows in (
            ("X_train", "y_train", len(self.source_split.split_result.train_rows)),
            ("X_val", "y_val", len(self.source_split.split_result.val_rows)),
            ("X_test", "y_test", len(self.source_split.split_result.test_rows)),
        ):
            x_arr = getattr(self, x_name)
            y_arr = getattr(self, y_name)

            if x_arr.ndim != 2:
                raise ValueError(
                    f"PreprocessedSplit.{x_name} must be a 2D array, got {x_arr.ndim}D"
                )
            if y_arr.ndim != 1:
                raise ValueError(
                    f"PreprocessedSplit.{y_name} must be a 1D array, got {y_arr.ndim}D"
                )
            if x_arr.shape[0] != expected_rows:
                raise ValueError(
                    f"PreprocessedSplit.{x_name} row count ({x_arr.shape[0]}) does not match "
                    f"split row count ({expected_rows})"
                )
            if y_arr.shape[0] != expected_rows:
                raise ValueError(
                    f"PreprocessedSplit.{y_name} row count ({y_arr.shape[0]}) does not match "
                    f"split row count ({expected_rows})"
                )
            if x_arr.shape[1] != num_features:
                raise ValueError(
                    f"PreprocessedSplit.{x_name} feature width ({x_arr.shape[1]}) does not match "
                    f"feature count ({num_features})"
                )

        # Target integrity: must be numerically identical to source_split targets
        if not np.array_equal(self.y_train, self.source_split.y_train):
            raise ValueError("PreprocessedSplit.y_train does not match source_split.y_train")
        if not np.array_equal(self.y_val, self.source_split.y_val):
            raise ValueError("PreprocessedSplit.y_val does not match source_split.y_val")
        if not np.array_equal(self.y_test, self.source_split.y_test):
            raise ValueError("PreprocessedSplit.y_test does not match source_split.y_test")

        # Feature values standardization verification (Approach A)
        for part, x_arr, src_x in (
            ("train", self.X_train, self.source_split.X_train),
            ("val", self.X_val, self.source_split.X_val),
            ("test", self.X_test, self.source_split.X_test),
        ):
            expected_x = (src_x - self.scaler.means) / self.scaler.scales
            if not np.array_equal(x_arr, expected_x):
                raise ValueError(
                    f"PreprocessedSplit.X_{part} values do not match standardization of source_split with scaler"
                )

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)

    @property
    def n_train(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def n_val(self) -> int:
        return int(self.X_val.shape[0])

    @property
    def n_test(self) -> int:
        return int(self.X_test.shape[0])

    @property
    def total_rows(self) -> int:
        return self.n_train + self.n_val + self.n_test


@dataclass(frozen=True)
class PreprocessedInferenceDataset:
    """Immutable numerical representation of a standardized inference dataset.

    Contains exclusively standardized features and schema metadata. Target arrays are strictly omitted.
    """

    X: np.ndarray  # shape (N, D), float64, C-contiguous, writeable=False
    feature_names: tuple[str, ...]
    feature_definitions: tuple[FeatureDefinition, ...]
    source_dataset: NumpyInferenceDataset
    scaler: FittedStandardScaler

    def __post_init__(self) -> None:
        if not isinstance(self.source_dataset, NumpyInferenceDataset):
            raise TypeError(
                f"source_dataset must be a NumpyInferenceDataset, got {type(self.source_dataset).__name__}"
            )
        if not isinstance(self.scaler, FittedStandardScaler):
            raise TypeError(
                f"scaler must be a FittedStandardScaler, got {type(self.scaler).__name__}"
            )

        # Normalize feature_names
        if not isinstance(self.feature_names, (tuple, list)):
            raise TypeError(
                f"feature_names must be a tuple or list of str, got {type(self.feature_names).__name__}"
            )
        f_names = tuple(self.feature_names)
        for i, name in enumerate(f_names):
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"feature_names[{i}] must be a non-empty string, got {name!r}")
        if len(set(f_names)) != len(f_names):
            raise ValueError(f"feature_names must be unique; found duplicates in {f_names}")
        if len(f_names) == 0:
            raise ValueError("PreprocessedInferenceDataset must contain at least one feature")
        object.__setattr__(self, "feature_names", f_names)

        # Normalize feature_definitions
        if not isinstance(self.feature_definitions, (tuple, list)):
            raise TypeError(
                f"feature_definitions must be a tuple or list of FeatureDefinition, got {type(self.feature_definitions).__name__}"
            )
        f_defs = tuple(self.feature_definitions)
        for i, d in enumerate(f_defs):
            if not isinstance(d, FeatureDefinition):
                raise TypeError(
                    f"feature_definitions[{i}] must be a FeatureDefinition, got {type(d).__name__}"
                )
        if len(f_names) != len(f_defs):
            raise ValueError(
                f"feature_names length ({len(f_names)}) must equal "
                f"feature_definitions length ({len(f_defs)})"
            )
        object.__setattr__(self, "feature_definitions", f_defs)

        # Schema alignment with scaler
        if f_names != self.scaler.feature_names:
            raise ValueError(
                "PreprocessedInferenceDataset.feature_names must match scaler.feature_names"
            )
        if f_defs != self.scaler.feature_definitions:
            raise ValueError(
                "PreprocessedInferenceDataset.feature_definitions must match scaler.feature_definitions"
            )

        # Schema alignment with source_dataset
        if f_names != self.source_dataset.feature_names:
            raise ValueError(
                "PreprocessedInferenceDataset.feature_names must match source_dataset.feature_names"
            )
        if f_defs != self.source_dataset.feature_definitions:
            raise ValueError(
                "PreprocessedInferenceDataset.feature_definitions must match source_dataset.feature_definitions"
            )

        num_features = len(f_names)

        if not isinstance(self.X, np.ndarray):
            raise TypeError(
                f"PreprocessedInferenceDataset.X must be a numpy ndarray, got {type(self.X).__name__}"
            )
        if self.X.dtype != np.float64:
            raise ValueError(
                f"PreprocessedInferenceDataset.X dtype must be float64, got {self.X.dtype}"
            )
        if not self.X.flags.c_contiguous:
            raise ValueError("PreprocessedInferenceDataset.X must be C-contiguous")
        if self.X.base is not None:
            raise ValueError(
                "PreprocessedInferenceDataset.X must own its memory buffer (base is not None; non-owning views rejected)"
            )
        if self.X.flags.writeable:
            raise ValueError("PreprocessedInferenceDataset.X must have writeable=False")
        if not bool(np.all(np.isfinite(self.X))):
            raise ValueError(
                "PreprocessedInferenceDataset.X contains non-finite values (NaN, +inf, or -inf)"
            )

        if self.X.ndim != 2:
            raise ValueError(
                f"PreprocessedInferenceDataset.X must be a 2D array, got {self.X.ndim}D"
            )
        if self.X.shape[0] != self.source_dataset.X.shape[0]:
            raise ValueError(
                f"PreprocessedInferenceDataset.X row count ({self.X.shape[0]}) does not match "
                f"source_dataset row count ({self.source_dataset.X.shape[0]})"
            )
        if self.X.shape[1] != num_features:
            raise ValueError(
                f"PreprocessedInferenceDataset.X feature width ({self.X.shape[1]}) does not match "
                f"feature count ({num_features})"
            )

        # Feature values standardization verification (Approach A)
        expected_x = (self.source_dataset.X - self.scaler.means) / self.scaler.scales
        if not np.array_equal(self.X, expected_x):
            raise ValueError(
                "PreprocessedInferenceDataset.X values do not match standardization of source_dataset with scaler"
            )

    @property
    def feature_count(self) -> int:
        return len(self.feature_names)

    @property
    def row_count(self) -> int:
        return int(self.X.shape[0])
