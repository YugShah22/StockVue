"""Walk-forward NumPy adapter for Phase 5.5.3.

Converts :class:`~app.domain.prediction.walk_forward_fold.WalkForwardFold`
objects into fully preprocessed NumPy containers.

Architecture Note
-----------------
:func:`to_numpy_split` from :mod:`app.services.prediction.ml_dataset_adapter`
cannot be used here because it validates that ``split_result.total_rows`` equals
the **entire** ``FeatureMatrix`` row count and recomputes raw partition sizes
from ``SplitConfig`` fractions against that total.  For a walk-forward fold,
the partition rows are a window slice, not a fraction-based division of the full
matrix, so those assertions systematically fail.

Instead, :func:`_to_fold_numpy_split` bypasses :func:`to_numpy_split` and
constructs a :class:`~app.services.prediction.ml_dataset_adapter.NumpySplit`
directly.  This is safe because :class:`~app.services.prediction.ml_dataset_adapter.NumpySplit.__post_init__`
only reads ``split_result.train_rows``, ``split_result.val_rows``, and
``split_result.test_rows`` (for shape and source-value validation); it does
**not** read ``split_result.config``, ``split_result.boundary``, or
``split_result.total_rows``.

A synthetic :class:`~app.domain.prediction.split_result.SplitResult` is
constructed with:

* ``train_rows``, ``val_rows``, ``test_rows`` — the fold's actual partition rows.
* ``total_rows`` — the count of *retained* rows (train + val + test).
* ``config`` — a ``SplitConfig`` with fractions derived from the retained counts
  (``test_fraction = 1.0 - train_fraction - val_fraction`` to avoid float
  accumulation).  ``purge_overlap=False, embargo_bars=0`` so the synthetic
  fractions never trigger a purge-verification path if
  :func:`to_numpy_split` were hypothetically called.
* ``boundary`` — constructed from actual fold row dates.
* Audit counts — taken directly from the fold.

The synthetic ``SplitResult`` must **never** be passed to :func:`to_numpy_split`.
It is used exclusively as a carrier for the ``NumpySplit`` container.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.prediction.dataset import FeatureMatrix
from app.domain.prediction.split_config import SplitConfig
from app.domain.prediction.split_result import SplitBoundary, SplitResult
from app.domain.prediction.walk_forward_fold import WalkForwardFold
from app.services.prediction.dataset_builder import generate_feature_name
from app.services.prediction.ml_dataset_adapter import (
    NumpySplit,
    _rows_to_numpy_arrays,
)
from app.services.prediction.standard_scaler import (
    FittedStandardScaler,
    PreprocessedSplit,
    StandardScaler,
)


def _build_synthetic_split_result(fold: WalkForwardFold) -> SplitResult:
    """Construct a minimal SplitResult from a WalkForwardFold.

    The returned SplitResult is suitable for use as the ``split_result`` field
    of a :class:`~app.services.prediction.ml_dataset_adapter.NumpySplit`.
    It must **never** be passed to :func:`~app.services.prediction.ml_dataset_adapter.to_numpy_split`.

    Accounting Invariant & Fraction Derivation
    -----------------------------------------
    To satisfy the fundamental ``SplitResult`` domain invariant:

    .. code-block:: text

        retained_rows + total_removed_rows == total_rows

    the fold's total removed rows (purged + embargoed) across validation and test
    partitions are accounted for.  The raw pre-purge window sizes are:

    .. code-block:: text

        raw_train   = len(train_rows)
        raw_val     = len(val_rows)  + val_rows_purged  + val_rows_embargoed
        raw_test    = len(test_rows) + test_rows_purged + test_rows_embargoed
        total_rows  = raw_train + raw_val + raw_test

    Fractions are derived from these raw window sizes:

    .. code-block:: text

        train_fr = raw_train / total_rows
        val_fr   = raw_val   / total_rows
        test_fr  = 1.0 - train_fr - val_fr   (avoids float accumulation)

    ``SplitConfig`` validates that fractions sum to 1.0 within tolerance 1e-9.
    """
    n_train = len(fold.train_rows)
    val_removed = fold.val_rows_purged + fold.val_rows_embargoed
    test_removed = fold.test_rows_purged + fold.test_rows_embargoed
    raw_train = n_train
    raw_val = len(fold.val_rows) + val_removed
    raw_test = len(fold.test_rows) + test_removed
    total_rows = raw_train + raw_val + raw_test

    train_fr = raw_train / total_rows
    val_fr = raw_val / total_rows
    test_fr = 1.0 - train_fr - val_fr  # avoids float accumulation

    synthetic_config = SplitConfig(
        train_fraction=train_fr,
        val_fraction=val_fr,
        test_fraction=test_fr,
        purge_overlap=fold.config.purge_overlap,
        embargo_bars=fold.config.embargo_bars,
    )

    synthetic_boundary = SplitBoundary(
        last_train_observation_date=fold.train_rows[-1].observation_date,
        first_val_observation_date=fold.val_rows[0].observation_date,
        last_val_observation_date=fold.val_rows[-1].observation_date,
        first_test_observation_date=fold.test_rows[0].observation_date,
    )

    return SplitResult(
        train_rows=fold.train_rows,
        val_rows=fold.val_rows,
        test_rows=fold.test_rows,
        config=synthetic_config,
        boundary=synthetic_boundary,
        val_rows_purged=fold.val_rows_purged,
        val_rows_embargoed=fold.val_rows_embargoed,
        test_rows_purged=fold.test_rows_purged,
        test_rows_embargoed=fold.test_rows_embargoed,
        total_rows=total_rows,
    )


def _to_fold_numpy_split(fold: WalkForwardFold, matrix: FeatureMatrix) -> NumpySplit:
    """Convert a WalkForwardFold into a NumpySplit.

    Bypasses :func:`~app.services.prediction.ml_dataset_adapter.to_numpy_split`
    to avoid its full-matrix fraction-based validation, while enforcing strict
    provenance and schema validation against the source FeatureMatrix.

    Parameters
    ----------
    fold:
        The walk-forward fold to convert.
    matrix:
        The source FeatureMatrix.  Must have identical instrument identity,
        schema (feature names and definitions), row count, and exact row values
        corresponding to the fold's partition slices.

    Raises
    ------
    ValueError
        If ``matrix`` is incompatible with ``fold`` in instrument ID, schema,
        total row count, or partition row contents.
    """
    if matrix.instrument_id != fold.source_matrix_instrument_id:
        raise ValueError(
            f"matrix.instrument_id ({matrix.instrument_id}) does not match "
            f"fold.source_matrix_instrument_id ({fold.source_matrix_instrument_id})"
        )

    if len(matrix.rows) != fold.source_matrix_total_rows:
        raise ValueError(
            f"matrix row count ({len(matrix.rows)}) does not match "
            f"fold.source_matrix_total_rows ({fold.source_matrix_total_rows})"
        )

    if matrix.feature_names != fold.feature_names:
        raise ValueError(
            f"matrix.feature_names ({matrix.feature_names}) does not match "
            f"fold.feature_names ({fold.feature_names})"
        )

    if matrix.feature_definitions != fold.feature_definitions:
        raise ValueError("matrix.feature_definitions does not match fold.feature_definitions")

    # Verify schema names against definitions
    for idx, (name, defn) in enumerate(
        zip(matrix.feature_names, matrix.feature_definitions, strict=True)
    ):
        expected_name = generate_feature_name(defn)
        if name != expected_name:
            raise ValueError(
                f"FeatureMatrix feature_name at index {idx} ('{name}') does not match "
                f"expected generated name ('{expected_name}')"
            )

    # Verify partition rows correspond exactly to the appropriate source matrix observations
    expected_train = matrix.rows[fold.train_window_start_index : fold.train_window_end_index]
    if fold.train_rows != expected_train:
        raise ValueError("fold.train_rows does not match source matrix rows at training window")

    val_slice = matrix.rows[fold.val_window_start_index : fold.val_window_end_index]
    val_removed = fold.val_rows_purged + fold.val_rows_embargoed
    expected_val = val_slice[val_removed:]
    if fold.val_rows != expected_val:
        raise ValueError(
            "fold.val_rows does not match source matrix rows at validation window after purge/embargo"
        )

    test_slice = matrix.rows[fold.test_window_start_index : fold.test_window_end_index]
    test_removed = fold.test_rows_purged + fold.test_rows_embargoed
    expected_test = test_slice[test_removed:]
    if fold.test_rows != expected_test:
        raise ValueError(
            "fold.test_rows does not match source matrix rows at test window after purge/embargo"
        )

    num_features = len(matrix.feature_names)

    X_train, y_train = _rows_to_numpy_arrays(fold.train_rows, num_features, "train")
    X_val, y_val = _rows_to_numpy_arrays(fold.val_rows, num_features, "val")
    X_test, y_test = _rows_to_numpy_arrays(fold.test_rows, num_features, "test")

    synthetic_sr = _build_synthetic_split_result(fold)

    return NumpySplit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=matrix.feature_names,
        feature_definitions=matrix.feature_definitions,
        split_result=synthetic_sr,
    )


@dataclass(frozen=True)
class FoldPreprocessedSplit:
    """Immutable container for a fully preprocessed walk-forward fold.

    Bundles the raw NumpySplit, the independently fitted scaler, and the
    standardized PreprocessedSplit for a single fold.

    The scaler is fitted **exclusively** on ``numpy_split.X_train`` (the
    training partition of this fold).  It must never be reused across folds.

    Attributes
    ----------
    fold_index:
        0-based fold attempt index (matches ``source_fold.fold_index``).
    numpy_split:
        Raw (unscaled) NumpySplit for this fold.
    preprocessed_split:
        Standardized arrays produced by applying ``scaler`` to ``numpy_split``.
    scaler:
        The FittedStandardScaler fitted on ``numpy_split.X_train``.
        ``scaler.n_samples_seen == len(source_fold.train_rows)``.
    source_fold:
        The originating WalkForwardFold.
    """

    fold_index: int
    numpy_split: NumpySplit
    preprocessed_split: PreprocessedSplit
    scaler: FittedStandardScaler
    source_fold: WalkForwardFold

    def __post_init__(self) -> None:
        if not isinstance(self.numpy_split, NumpySplit):
            raise TypeError(
                f"FoldPreprocessedSplit.numpy_split must be a NumpySplit, "
                f"got {type(self.numpy_split).__name__}"
            )
        if not isinstance(self.preprocessed_split, PreprocessedSplit):
            raise TypeError(
                f"FoldPreprocessedSplit.preprocessed_split must be a PreprocessedSplit, "
                f"got {type(self.preprocessed_split).__name__}"
            )
        if not isinstance(self.scaler, FittedStandardScaler):
            raise TypeError(
                f"FoldPreprocessedSplit.scaler must be a FittedStandardScaler, "
                f"got {type(self.scaler).__name__}"
            )
        if not isinstance(self.source_fold, WalkForwardFold):
            raise TypeError(
                f"FoldPreprocessedSplit.source_fold must be a WalkForwardFold, "
                f"got {type(self.source_fold).__name__}"
            )

        if isinstance(self.fold_index, bool) or not isinstance(self.fold_index, int):
            raise TypeError(
                f"FoldPreprocessedSplit.fold_index must be an int, "
                f"got {type(self.fold_index).__name__}"
            )

        # Referential integrity
        if self.preprocessed_split.source_split is not self.numpy_split:
            raise ValueError(
                "FoldPreprocessedSplit.preprocessed_split.source_split must be "
                "the same object as numpy_split"
            )
        if self.preprocessed_split.scaler is not self.scaler:
            raise ValueError(
                "FoldPreprocessedSplit.preprocessed_split.scaler must be the same object as scaler"
            )
        if self.scaler.n_samples_seen != len(self.source_fold.train_rows):
            raise ValueError(
                f"FoldPreprocessedSplit.scaler.n_samples_seen ({self.scaler.n_samples_seen}) "
                f"must equal len(source_fold.train_rows) ({len(self.source_fold.train_rows)})"
            )
        if self.fold_index != self.source_fold.fold_index:
            raise ValueError(
                f"FoldPreprocessedSplit.fold_index ({self.fold_index}) must equal "
                f"source_fold.fold_index ({self.source_fold.fold_index})"
            )


def to_fold_preprocessed_split(
    fold: WalkForwardFold, matrix: FeatureMatrix
) -> FoldPreprocessedSplit:
    """Convert a WalkForwardFold into a fully preprocessed FoldPreprocessedSplit.

    Steps:

    1. Validate that ``matrix.instrument_id == fold.source_matrix_instrument_id``.
    2. Build a :class:`~app.services.prediction.ml_dataset_adapter.NumpySplit`
       directly from fold partition rows (bypassing
       :func:`~app.services.prediction.ml_dataset_adapter.to_numpy_split`).
    3. Fit a :class:`~app.services.prediction.standard_scaler.StandardScaler`
       exclusively on ``X_train``.
    4. Apply the fitted scaler to all three partitions.
    5. Return a :class:`FoldPreprocessedSplit`.

    The scaler fitted here is independent for every fold.  Call this function
    once per fold inside a loop over ``WalkForwardResult.folds``.

    Parameters
    ----------
    fold:
        A :class:`~app.domain.prediction.walk_forward_fold.WalkForwardFold`
        returned by :class:`~app.services.prediction.walk_forward_splitter.WalkForwardSplitter`.
    matrix:
        The source :class:`~app.domain.prediction.dataset.FeatureMatrix`.

    Returns
    -------
    FoldPreprocessedSplit
        Immutable container with raw and standardized arrays plus the fitted scaler.

    Raises
    ------
    ValueError
        If ``matrix.instrument_id != fold.source_matrix_instrument_id``.
    """
    numpy_split = _to_fold_numpy_split(fold, matrix)
    scaler = StandardScaler().fit(numpy_split)
    preprocessed = scaler.transform_split(numpy_split)
    return FoldPreprocessedSplit(
        fold_index=fold.fold_index,
        numpy_split=numpy_split,
        preprocessed_split=preprocessed,
        scaler=scaler,
        source_fold=fold,
    )
