"""Walk-forward validation configuration domain model for Phase 5.5.3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class WalkForwardConfig:
    """Immutable configuration for a walk-forward cross-validation run.

    Window sizes and the step size are all specified as observation counts
    (integer row indices into the source FeatureMatrix), not as fractions or
    calendar days.

    Window Modes
    ------------
    ``"expanding"``
        The training window grows by ``step_size`` observations on every fold.
        Fold *k* uses rows ``[0 : train_window_size + k * step_size]``.
    ``"rolling"``
        The training window stays fixed at ``train_window_size`` observations and
        slides forward by ``step_size`` on every fold.
        Fold *k* uses rows ``[k * step_size : k * step_size + train_window_size]``.

    Purge and Embargo
    -----------------
    These parameters mirror the semantics in :class:`~app.domain.prediction.split_config.SplitConfig`.

    ``purge_overlap=True``
        Rows at the head of the validation (or test) segment whose
        ``observation_date`` is strictly before the maximum ``realization_date``
        of the preceding segment are removed.  Equality is *not* purged.
    ``embargo_bars``
        After purging, an additional ``embargo_bars`` rows are removed from the
        head of the segment.  Embargo rows are counted separately and are never
        double-counted with purged rows.

    Test-Window Overlap
    -------------------
    When ``step_size < test_window_size``, consecutive test windows overlap by
    ``test_window_size - step_size`` observations.  This introduces statistical
    dependence between fold evaluation metrics but does **not** cause data leakage
    into training.  Set ``step_size >= test_window_size`` for non-overlapping test
    windows.

    Attributes
    ----------
    window_mode:
        ``"expanding"`` or ``"rolling"``.
    train_window_size:
        Observations in the initial (expanding) or fixed (rolling) training
        window.  Must be >= 1.
    val_window_size:
        Observations in the raw validation window before purge/embargo.  Must be >= 1.
    test_window_size:
        Observations in the raw test window before purge/embargo.  Must be >= 1.
    step_size:
        Number of observations to advance the window on each fold.  Must be >= 1.
    purge_overlap:
        Whether to purge target-overlapping rows at partition boundaries.
    embargo_bars:
        Number of rows to embargo after purging.  Must be >= 0.
    min_train_samples:
        Minimum number of rows required in the raw training window.  Folds where
        ``len(train_raw) < min_train_samples`` are skipped.  Must be >= 1 and
        <= ``train_window_size``.
    """

    window_mode: Literal["expanding", "rolling"]
    train_window_size: int
    val_window_size: int
    test_window_size: int
    step_size: int
    purge_overlap: bool = True
    embargo_bars: int = 0
    min_train_samples: int = 1

    def __post_init__(self) -> None:
        # window_mode
        if self.window_mode not in ("expanding", "rolling"):
            raise ValueError(
                f"WalkForwardConfig.window_mode must be 'expanding' or 'rolling', "
                f"got {self.window_mode!r}"
            )

        # Integer fields — reject booleans (bool is a subclass of int)
        for attr_name in (
            "train_window_size",
            "val_window_size",
            "test_window_size",
            "step_size",
            "embargo_bars",
            "min_train_samples",
        ):
            val = getattr(self, attr_name)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(
                    f"WalkForwardConfig.{attr_name} must be an int, got {type(val).__name__}"
                )

        # Positive fields
        for attr_name in ("train_window_size", "val_window_size", "test_window_size", "step_size"):
            val = getattr(self, attr_name)
            if val < 1:
                raise ValueError(f"WalkForwardConfig.{attr_name} must be >= 1, got {val}")

        if self.embargo_bars < 0:
            raise ValueError(
                f"WalkForwardConfig.embargo_bars must be >= 0, got {self.embargo_bars}"
            )

        if self.min_train_samples < 1:
            raise ValueError(
                f"WalkForwardConfig.min_train_samples must be >= 1, got {self.min_train_samples}"
            )

        if self.min_train_samples > self.train_window_size:
            raise ValueError(
                f"WalkForwardConfig.min_train_samples ({self.min_train_samples}) must be "
                f"<= train_window_size ({self.train_window_size})"
            )

        if not isinstance(self.purge_overlap, bool):
            raise TypeError(
                f"WalkForwardConfig.purge_overlap must be a bool, got {type(self.purge_overlap).__name__}"
            )
