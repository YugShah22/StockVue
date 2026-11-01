"""Unit tests for Phase 5.5.3 WalkForwardFold and WalkForwardBoundary domain models."""

from datetime import date
from decimal import Decimal
from uuid import UUID, uuid4

import pytest

from app.domain.features.feature_category import FeatureCategory
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.dataset import DatasetRow
from app.domain.prediction.walk_forward_config import WalkForwardConfig
from app.domain.prediction.walk_forward_fold import WalkForwardBoundary, WalkForwardFold

_INST_ID = UUID("00000000-0000-0000-0000-000000000001")


def _make_feature_def(name: str = "feat_1") -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        category=FeatureCategory.TECHNICAL,
        description="Feature",
        parameters={},
    )


def _make_row(
    obs_day: int,
    real_day: int,
    feat_val: str = "1.0",
    target_val: str = "0.01",
    inst_id: UUID = _INST_ID,
) -> DatasetRow:
    return DatasetRow(
        instrument_id=inst_id,
        observation_date=date(2026, 1, obs_day),
        realization_date=date(2026, 1, real_day),
        feature_values=(Decimal(feat_val),),
        target_value=Decimal(target_val),
    )


def _make_valid_fold(
    fold_index: int = 0,
    config: WalkForwardConfig | None = None,
    train_count: int = 3,
    val_count: int = 2,
    test_count: int = 2,
    inst_id: UUID = _INST_ID,
) -> WalkForwardFold:
    if config is None:
        config = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=3,
            val_window_size=2,
            test_window_size=2,
            step_size=1,
            min_train_samples=2,
        )

    # obs_days: 1..train_count, then val, then test
    current_day = 1
    train_rows = []
    for _ in range(train_count):
        train_rows.append(_make_row(current_day, current_day + 1, inst_id=inst_id))
        current_day += 1

    val_rows = []
    for _ in range(val_count):
        val_rows.append(_make_row(current_day, current_day + 1, inst_id=inst_id))
        current_day += 1

    test_rows = []
    for _ in range(test_count):
        test_rows.append(_make_row(current_day, current_day + 1, inst_id=inst_id))
        current_day += 1

    boundary = WalkForwardBoundary(
        first_train_observation_date=train_rows[0].observation_date,
        last_train_observation_date=train_rows[-1].observation_date,
        first_val_observation_date=val_rows[0].observation_date,
        last_val_observation_date=val_rows[-1].observation_date,
        first_test_observation_date=test_rows[0].observation_date,
        last_test_observation_date=test_rows[-1].observation_date,
    )

    f_def = _make_feature_def()
    return WalkForwardFold(
        fold_index=fold_index,
        train_rows=tuple(train_rows),
        val_rows=tuple(val_rows),
        test_rows=tuple(test_rows),
        val_rows_purged=0,
        val_rows_embargoed=0,
        test_rows_purged=0,
        test_rows_embargoed=0,
        boundary=boundary,
        config=config,
        source_matrix_instrument_id=inst_id,
        source_matrix_total_rows=train_count + val_count + test_count,
        train_window_start_index=0,
        train_window_end_index=train_count,
        val_window_start_index=train_count,
        val_window_end_index=train_count + val_count,
        test_window_start_index=train_count + val_count,
        test_window_end_index=train_count + val_count + test_count,
        feature_names=("feat_1",),
        feature_definitions=(f_def,),
    )


class TestWalkForwardBoundary:
    def test_valid_boundary(self) -> None:
        b = WalkForwardBoundary(
            first_train_observation_date=date(2026, 1, 1),
            last_train_observation_date=date(2026, 1, 5),
            first_val_observation_date=date(2026, 1, 6),
            last_val_observation_date=date(2026, 1, 8),
            first_test_observation_date=date(2026, 1, 9),
            last_test_observation_date=date(2026, 1, 12),
        )
        assert b.first_train_observation_date == date(2026, 1, 1)
        assert b.last_test_observation_date == date(2026, 1, 12)


class TestWalkForwardFold:
    def test_valid_fold_creation(self) -> None:
        fold = _make_valid_fold()
        assert fold.fold_index == 0
        assert len(fold.train_rows) == 3
        assert len(fold.val_rows) == 2
        assert len(fold.test_rows) == 2
        assert fold.source_matrix_instrument_id == _INST_ID

    def test_rejects_negative_fold_index(self) -> None:
        fold = _make_valid_fold()
        with pytest.raises(ValueError, match="fold_index must be >= 0"):
            WalkForwardFold(
                fold_index=-1,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_non_int_fold_index(self) -> None:
        fold = _make_valid_fold()
        with pytest.raises(TypeError, match="fold_index must be an int"):
            WalkForwardFold(
                fold_index=True,  # type: ignore[arg-type]
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_empty_partitions(self) -> None:
        fold = _make_valid_fold()
        with pytest.raises(ValueError, match="train_rows must not be empty"):
            WalkForwardFold(
                fold_index=0,
                train_rows=(),
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

        with pytest.raises(ValueError, match="val_rows must not be empty"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=(),
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

        with pytest.raises(ValueError, match="test_rows must not be empty"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=(),
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_train_rows_less_than_min_train_samples(self) -> None:
        cfg = WalkForwardConfig(
            window_mode="expanding",
            train_window_size=5,
            val_window_size=2,
            test_window_size=2,
            step_size=1,
            min_train_samples=4,
        )
        fold = _make_valid_fold(config=cfg, train_count=4)
        # min_train_samples is 4, but we pass only 2 rows -> should raise
        with pytest.raises(ValueError, match="less than config.min_train_samples"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows[:2],
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=WalkForwardBoundary(
                    first_train_observation_date=fold.train_rows[0].observation_date,
                    last_train_observation_date=fold.train_rows[1].observation_date,
                    first_val_observation_date=fold.val_rows[0].observation_date,
                    last_val_observation_date=fold.val_rows[-1].observation_date,
                    first_test_observation_date=fold.test_rows[0].observation_date,
                    last_test_observation_date=fold.test_rows[-1].observation_date,
                ),
                config=cfg,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=2,
                val_window_start_index=2,
                val_window_end_index=4,
                test_window_start_index=4,
                test_window_end_index=6,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_non_chronological_partition_ordering(self) -> None:
        fold = _make_valid_fold()
        # Train date >= first val date
        bad_val = (
            _make_row(3, 4),
            _make_row(4, 5),
        )  # row(3) has obs_day=3, but train[-1] is obs_day=3
        b = WalkForwardBoundary(
            first_train_observation_date=fold.train_rows[0].observation_date,
            last_train_observation_date=fold.train_rows[-1].observation_date,
            first_val_observation_date=bad_val[0].observation_date,
            last_val_observation_date=bad_val[-1].observation_date,
            first_test_observation_date=fold.test_rows[0].observation_date,
            last_test_observation_date=fold.test_rows[-1].observation_date,
        )
        with pytest.raises(
            ValueError, match="last train observation_date .* must be < first val observation_date"
        ):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=bad_val,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=b,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_boundary_date_mismatch(self) -> None:
        fold = _make_valid_fold()
        b = WalkForwardBoundary(
            first_train_observation_date=date(2026, 1, 9),  # Wrong!
            last_train_observation_date=fold.train_rows[-1].observation_date,
            first_val_observation_date=fold.val_rows[0].observation_date,
            last_val_observation_date=fold.val_rows[-1].observation_date,
            first_test_observation_date=fold.test_rows[0].observation_date,
            last_test_observation_date=fold.test_rows[-1].observation_date,
        )
        with pytest.raises(ValueError, match="first_train_observation_date .* does not match"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=b,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_negative_audit_counts(self) -> None:
        fold = _make_valid_fold()
        with pytest.raises(ValueError, match="val_rows_purged must be >= 0"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=-1,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_invalid_window_indices(self) -> None:
        fold = _make_valid_fold()
        # train_window_end_index <= train_window_start_index
        with pytest.raises(
            ValueError, match="train_window_end_index .* must be > train_window_start_index"
        ):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=3,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

        # test_window_start_index < train_window_end_index
        with pytest.raises(
            ValueError, match="test_window_start_index .* must be >= train_window_end_index"
        ):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=4,
                val_window_start_index=4,
                val_window_end_index=5,
                test_window_start_index=3,  # Inverted! < train_end (4)
                test_window_end_index=6,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

        # test_window_start_index < val_window_end_index (while >= train_window_end_index)
        with pytest.raises(
            ValueError, match="test_window_start_index .* must be >= val_window_end_index"
        ):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=4,  # >= train_end (3) but < val_end (5)
                test_window_end_index=6,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

        # val_window_start_index < train_window_end_index
        with pytest.raises(
            ValueError, match="val_window_start_index .* must be >= train_window_end_index"
        ):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=4,
                val_window_start_index=2,  # Inverted!
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

        # test_window_end_index > source_matrix_total_rows
        with pytest.raises(
            ValueError, match="test_window_end_index .* must be <= source_matrix_total_rows"
        ):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=fold.source_matrix_instrument_id,
                source_matrix_total_rows=6,  # test_end is 7 > 6!
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_mixed_instrument_id_rows(self) -> None:
        fold = _make_valid_fold()
        foreign_id = uuid4()
        bad_val_rows = (
            _make_row(4, 5, inst_id=foreign_id),
            _make_row(5, 6, inst_id=_INST_ID),
        )
        b = WalkForwardBoundary(
            first_train_observation_date=fold.train_rows[0].observation_date,
            last_train_observation_date=fold.train_rows[-1].observation_date,
            first_val_observation_date=bad_val_rows[0].observation_date,
            last_val_observation_date=bad_val_rows[-1].observation_date,
            first_test_observation_date=fold.test_rows[0].observation_date,
            last_test_observation_date=fold.test_rows[-1].observation_date,
        )
        with pytest.raises(ValueError, match="does not match source_matrix_instrument_id"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=bad_val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=b,
                config=fold.config,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=fold.feature_names,
                feature_definitions=fold.feature_definitions,
            )

    def test_rejects_feature_schema_mismatches(self) -> None:
        fold = _make_valid_fold()
        f_def = _make_feature_def()

        # Empty feature_names
        with pytest.raises(ValueError, match="must contain at least one feature"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=(),
                feature_definitions=(),
            )

        # Duplicate feature_names
        with pytest.raises(ValueError, match="must be unique"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=("f1", "f1"),
                feature_definitions=(f_def, f_def),
            )

        # Row feature width mismatch
        with pytest.raises(ValueError, match="feature width .* does not match feature count"):
            WalkForwardFold(
                fold_index=0,
                train_rows=fold.train_rows,  # row has 1 feature value
                val_rows=fold.val_rows,
                test_rows=fold.test_rows,
                val_rows_purged=0,
                val_rows_embargoed=0,
                test_rows_purged=0,
                test_rows_embargoed=0,
                boundary=fold.boundary,
                config=fold.config,
                source_matrix_instrument_id=_INST_ID,
                source_matrix_total_rows=fold.source_matrix_total_rows,
                train_window_start_index=0,
                train_window_end_index=3,
                val_window_start_index=3,
                val_window_end_index=5,
                test_window_start_index=5,
                test_window_end_index=7,
                feature_names=("f1", "f2"),  # 2 features expected!
                feature_definitions=(f_def, f_def),
            )
