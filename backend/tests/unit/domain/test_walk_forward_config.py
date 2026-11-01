"""Unit tests for Phase 5.5.3 WalkForwardConfig domain model."""

from typing import Any

import pytest

from app.domain.prediction.walk_forward_config import WalkForwardConfig


class TestWalkForwardConfig:
    def test_valid_expanding_config(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=20,
            val_window_size=5,
            test_window_size=5,
            step_size=5,
            purge_overlap=True,
            embargo_bars=1,
            min_train_samples=10,
        )
        assert cfg.window_mode == "expanding"
        assert cfg.train_window_size == 20
        assert cfg.val_window_size == 5
        assert cfg.test_window_size == 5
        assert cfg.step_size == 5
        assert cfg.purge_overlap is True
        assert cfg.embargo_bars == 1
        assert cfg.min_train_samples == 10

    def test_valid_rolling_config(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="rolling",
            train_window_size=30,
            val_window_size=10,
            test_window_size=10,
            step_size=2,
        )
        assert cfg.window_mode == "rolling"
        assert cfg.train_window_size == 30
        assert cfg.val_window_size == 10
        assert cfg.test_window_size == 10
        assert cfg.step_size == 2
        assert cfg.purge_overlap is True
        assert cfg.embargo_bars == 0
        assert cfg.min_train_samples == 1

    def test_rejects_invalid_window_mode(self) -> None:
        with pytest.raises(ValueError, match="must be 'expanding' or 'rolling'"):
            WalkForwardConfig(
                window_mode="invalid",  # type: ignore[arg-type]
                train_window_size=10,
                val_window_size=5,
                test_window_size=5,
                step_size=5,
            )

    @pytest.mark.parametrize(
        ("field", "bad_val"),
        [
            ("train_window_size", 0),
            ("train_window_size", -1),
            ("val_window_size", 0),
            ("val_window_size", -5),
            ("test_window_size", 0),
            ("test_window_size", -2),
            ("step_size", 0),
            ("step_size", -1),
        ],
    )
    def test_rejects_non_positive_window_and_step_sizes(self, field: str, bad_val: int) -> None:
        kwargs: dict[str, Any] = {
            "window_mode": "expanding",
            "train_window_size": 10,
            "val_window_size": 5,
            "test_window_size": 5,
            "step_size": 5,
        }
        kwargs[field] = bad_val
        with pytest.raises(ValueError, match="must be >= 1"):
            WalkForwardConfig(**kwargs)

    def test_rejects_negative_embargo_bars(self) -> None:
        with pytest.raises(ValueError, match="embargo_bars must be >= 0"):
            WalkForwardConfig(
                window_mode="expanding",
                train_window_size=10,
                val_window_size=5,
                test_window_size=5,
                step_size=5,
                embargo_bars=-1,
            )

    def test_rejects_non_positive_min_train_samples(self) -> None:
        with pytest.raises(ValueError, match="min_train_samples must be >= 1"):
            WalkForwardConfig(
                window_mode="expanding",
                train_window_size=10,
                val_window_size=5,
                test_window_size=5,
                step_size=5,
                min_train_samples=0,
            )

    def test_rejects_min_train_samples_greater_than_train_window_size(self) -> None:
        with pytest.raises(ValueError, match="must be <= train_window_size"):
            WalkForwardConfig(
                window_mode="expanding",
                train_window_size=10,
                val_window_size=5,
                test_window_size=5,
                step_size=5,
                min_train_samples=11,
            )

    @pytest.mark.parametrize(
        ("field", "bad_type_val"),
        [
            ("train_window_size", True),
            ("train_window_size", False),
            ("train_window_size", 10.5),
            ("train_window_size", "10"),
            ("val_window_size", True),
            ("val_window_size", 5.0),
            ("test_window_size", False),
            ("test_window_size", "5"),
            ("step_size", True),
            ("step_size", 2.5),
            ("embargo_bars", True),
            ("embargo_bars", 1.0),
            ("min_train_samples", True),
            ("min_train_samples", 5.0),
        ],
    )
    def test_rejects_non_int_or_boolean_integer_fields(self, field: str, bad_type_val: Any) -> None:
        kwargs: dict[str, Any] = {
            "window_mode": "expanding",
            "train_window_size": 10,
            "val_window_size": 5,
            "test_window_size": 5,
            "step_size": 5,
        }
        kwargs[field] = bad_type_val
        with pytest.raises(TypeError, match="must be an int"):
            WalkForwardConfig(**kwargs)

    def test_rejects_non_boolean_purge_overlap(self) -> None:
        with pytest.raises(TypeError, match="purge_overlap must be a bool"):
            WalkForwardConfig(
                window_mode="expanding",
                train_window_size=10,
                val_window_size=5,
                test_window_size=5,
                step_size=5,
                purge_overlap=1,  # type: ignore[arg-type]
            )
