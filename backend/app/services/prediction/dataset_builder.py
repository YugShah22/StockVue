import math
from bisect import bisect_right
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Final
from uuid import UUID

from app.domain.entities.corporate_action import CorporateAction
from app.domain.entities.market_bar import MarketBar
from app.domain.entities.quarantined_corporate_action import QuarantinedCorporateAction
from app.domain.enums.corporate_action_type import CorporateActionType
from app.domain.enums.index_code import IndexCode
from app.domain.enums.price_basis import PriceBasis
from app.domain.features.feature_calculation_context import FeatureCalculationContext
from app.domain.features.feature_definition import FeatureDefinition
from app.domain.prediction.calculators.forward_return_calculator import (
    ForwardReturnCalculator,
)
from app.domain.prediction.calculators.total_return_calculator import (
    TotalReturnCalculator,
)
from app.domain.prediction.dataset import DatasetRow, FeatureMatrix
from app.domain.prediction.inference_matrix import InferenceMatrix
from app.domain.prediction.inference_row import InferenceRow
from app.domain.prediction.target_definition import TargetDefinition
from app.domain.prediction.universe import UniverseFilter, UniverseSelector, coerce_universe_filter
from app.domain.repositories.corporate_action_repository import (
    CorporateActionRepository,
)
from app.domain.repositories.index_constituent_repository import (
    IndexConstituentRepository,
)
from app.domain.repositories.quarantined_corporate_action_repository import (
    QuarantinedCorporateActionRepository,
)
from app.domain.services.adjusted_price_service import AdjustedPriceService
from app.services.features.feature_engine import FeatureEngine

_SCALAR_RESERVED_WORDS: Final[frozenset[str]] = frozenset({"True", "False", "None"})
_DEFAULT_WINDOWS: Final[dict[str, tuple[int, int]]] = {
    # feature_name -> (default_window, extra_bars_needed)
    "return": (1, 1),
    "sma": (20, 0),
    "rsi": (14, 1),
    "atr": (14, 1),
    "bollinger_bands": (20, 0),
    "price_to_sma": (20, 0),
    "atr_pct": (14, 1),
    "bollinger_pct_b": (20, 0),
    "volatility": (20, 1),
}


def _estimate_max_feature_lookback(features: Sequence[FeatureDefinition]) -> int:
    """Estimate maximum historical bars consumed by a feature set."""
    max_bars = 1
    for defn in features:
        default_w, extra = _DEFAULT_WINDOWS.get(defn.name, (20, 1))
        raw_w = defn.parameters.get("window", default_w)
        w = (
            raw_w
            if isinstance(raw_w, int) and not isinstance(raw_w, bool) and raw_w > 0
            else default_w
        )
        max_bars = max(max_bars, w + extra)
    return max_bars


def _is_simple_scalar_identifier(val: str) -> bool:
    """Return True if val can be represented unquoted without delimiter or keyword ambiguity."""
    return val.isidentifier() and "_" not in val and val not in _SCALAR_RESERVED_WORDS


def _canonicalize_parameter_value(val: Any, is_top_level: bool = False) -> str:
    """Recursively produce a stable, collision-resistant string for a parameter value."""
    if isinstance(val, bool):
        return "True" if val else "False"

    if isinstance(val, (int, float, Decimal)):
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"Non-finite float parameter value is not allowed: {val}")
        if isinstance(val, Decimal) and not val.is_finite():
            raise ValueError(f"Non-finite Decimal parameter value is not allowed: {val}")
        return str(val)

    if val is None:
        return "None"

    if isinstance(val, (date, datetime)):
        return val.isoformat()

    if isinstance(val, str):
        if is_top_level and _is_simple_scalar_identifier(val):
            return val
        escaped = val.replace("\\", "\\\\").replace("'", "\\'")
        return f"'{escaped}'"

    if isinstance(val, dict):
        items: list[str] = []
        for k in sorted(val.keys(), key=str):
            if not isinstance(k, (str, int)):
                raise TypeError(
                    f"Unsupported parameter dictionary key type: {type(k).__name__} ({k!r})"
                )
            if isinstance(k, str) and not k:
                raise ValueError("Nested parameter dictionary key cannot be empty")
            k_repr = k if (isinstance(k, str) and _is_simple_scalar_identifier(k)) else repr(k)
            v_repr = _canonicalize_parameter_value(val[k], is_top_level=False)
            items.append(f"{k_repr}:{v_repr}")
        return "{" + ", ".join(items) + "}"

    if isinstance(val, (list, tuple)):
        items = [_canonicalize_parameter_value(x, is_top_level=False) for x in val]
        return (
            "[" + ", ".join(items) + "]" if isinstance(val, list) else "(" + ", ".join(items) + ")"
        )

    if isinstance(val, (set, frozenset)):
        items = sorted(_canonicalize_parameter_value(x, is_top_level=False) for x in val)
        prefix = "set" if isinstance(val, set) else "frozenset"
        return prefix + "{" + ", ".join(items) + "}"

    raise TypeError(
        f"Unsupported parameter value type for feature naming: {type(val).__name__} ({val!r})"
    )


def generate_feature_name(definition: FeatureDefinition) -> str:
    """Generate a deterministic, unique column name for a FeatureDefinition."""
    if not definition.parameters:
        return definition.name
    parts = [definition.name]
    for k in sorted(definition.parameters.keys(), key=str):
        if not isinstance(k, str):
            raise TypeError(f"Parameter key must be a string, got {type(k).__name__}")
        if not k:
            raise ValueError("Parameter key cannot be empty")
        if not k.isidentifier() or "_" in k or k in _SCALAR_RESERVED_WORDS:
            raise ValueError(
                f"Top-level parameter key must be a single-word identifier without underscores, got {k!r}"
            )
        val = definition.parameters[k]
        val_str = _canonicalize_parameter_value(val, is_top_level=True)
        parts.append(f"{k}_{val_str}")
    return "_".join(parts)


class DatasetBuilder:
    """Constructs point-in-time machine-learning training and inference datasets.

    Guarantees:
    1. Point-in-time split adjustment for feature bars (only splits with
       ``execution_date <= observation_date`` are visible on ``observation_date``).
    2. Split-adjusted ``forward_return`` targets and split+dividend ``total_return`` targets.
    3. Exact training/inference feature parity.
    4. Exclusion of observation/target windows affected by quarantined structural events
       (demergers, rights issues, etc.).
    """

    def __init__(
        self,
        feature_engine: FeatureEngine,
        target_calculator: ForwardReturnCalculator | None = None,
        corporate_action_repository: CorporateActionRepository | None = None,
        total_return_calculator: TotalReturnCalculator | None = None,
        quarantined_action_repository: QuarantinedCorporateActionRepository | None = None,
        index_constituent_repository: IndexConstituentRepository | None = None,
        universe_selector: UniverseSelector | None = None,
    ) -> None:
        if not isinstance(feature_engine, FeatureEngine):
            raise TypeError(
                f"feature_engine must be a FeatureEngine instance, got {type(feature_engine).__name__}"
            )
        if target_calculator is not None and not isinstance(
            target_calculator, ForwardReturnCalculator
        ):
            raise TypeError(
                f"target_calculator must be a ForwardReturnCalculator instance, got {type(target_calculator).__name__}"
            )
        if corporate_action_repository is not None and not isinstance(
            corporate_action_repository, CorporateActionRepository
        ):
            raise TypeError(
                f"corporate_action_repository must be a CorporateActionRepository instance, "
                f"got {type(corporate_action_repository).__name__}"
            )
        if total_return_calculator is not None and not isinstance(
            total_return_calculator, TotalReturnCalculator
        ):
            raise TypeError(
                f"total_return_calculator must be a TotalReturnCalculator instance, "
                f"got {type(total_return_calculator).__name__}"
            )
        if quarantined_action_repository is not None and not isinstance(
            quarantined_action_repository, QuarantinedCorporateActionRepository
        ):
            raise TypeError(
                f"quarantined_action_repository must be a QuarantinedCorporateActionRepository instance, "
                f"got {type(quarantined_action_repository).__name__}"
            )
        if index_constituent_repository is not None and not isinstance(
            index_constituent_repository, IndexConstituentRepository
        ):
            raise TypeError(
                "index_constituent_repository must be an IndexConstituentRepository instance, "
                f"got {type(index_constituent_repository).__name__}"
            )
        if universe_selector is not None and not isinstance(universe_selector, UniverseSelector):
            raise TypeError(
                f"universe_selector must be a UniverseSelector instance, got {type(universe_selector).__name__}"
            )
        self._feature_engine = feature_engine
        self._target_calculator = target_calculator or ForwardReturnCalculator()
        self._corporate_action_repository = corporate_action_repository
        self._total_return_calculator = total_return_calculator or TotalReturnCalculator()
        self._quarantined_action_repository = quarantined_action_repository
        self._index_constituent_repository = index_constituent_repository
        self._universe_selector = (
            universe_selector
            if universe_selector is not None
            else (
                UniverseSelector(index_constituent_repository)
                if index_constituent_repository is not None
                else None
            )
        )

    @property
    def feature_engine(self) -> FeatureEngine:
        return self._feature_engine

    @property
    def target_calculator(self) -> ForwardReturnCalculator:
        return self._target_calculator

    @property
    def corporate_action_repository(self) -> CorporateActionRepository | None:
        return self._corporate_action_repository

    @property
    def total_return_calculator(self) -> TotalReturnCalculator:
        return self._total_return_calculator

    @property
    def quarantined_action_repository(self) -> QuarantinedCorporateActionRepository | None:
        return self._quarantined_action_repository

    @property
    def index_constituent_repository(self) -> IndexConstituentRepository | None:
        return self._index_constituent_repository

    @property
    def universe_selector(self) -> UniverseSelector | None:
        return self._universe_selector

    def _apply_universe_filter(
        self,
        instrument_id: UUID,
        candidate_dates: list[date],
        universe: UniverseFilter | IndexCode | str | None,
    ) -> list[date]:
        if universe is None:
            return candidate_dates
        resolved_universe = coerce_universe_filter(universe)
        if self._universe_selector is None:
            raise ValueError(
                "Universe filtering requires index_constituent_repository or universe_selector "
                "to be configured on DatasetBuilder."
            )
        return self._universe_selector.filter_observation_dates(
            instrument_id,
            candidate_dates,
            resolved_universe,
        )

    def _resolve_corporate_actions(
        self,
        instrument_id: UUID,
        sorted_bars: Sequence[MarketBar],
        corporate_actions: Sequence[CorporateAction] | None,
        *,
        require_source: bool,
    ) -> list[CorporateAction]:
        if corporate_actions is not None:
            if not isinstance(corporate_actions, Sequence) or isinstance(
                corporate_actions, (str, bytes)
            ):
                raise TypeError("corporate_actions must be a sequence of CorporateAction")
            for i, a in enumerate(corporate_actions):
                if not isinstance(a, CorporateAction):
                    raise TypeError(
                        f"corporate_actions[{i}] must be a CorporateAction instance, got {type(a).__name__}"
                    )
            return [a for a in corporate_actions if a.instrument_id == instrument_id]

        if self._corporate_action_repository is not None:
            if not sorted_bars:
                return []
            last_bar_date = sorted_bars[-1].timestamp.date()
            repo_actions = self._corporate_action_repository.get_by_instrument(
                instrument_id=instrument_id,
                end_date=last_bar_date,
            )
            if repo_actions is None:
                raise ValueError(
                    f"CorporateActionRepository returned None for instrument {instrument_id}"
                )
            return [a for a in repo_actions if a.instrument_id == instrument_id]

        if require_source:
            raise ValueError(
                "Target 'total_return' requires corporate actions: pass corporate_actions "
                "to build_dataset() or configure a corporate_action_repository on DatasetBuilder."
            )
        return []

    def _resolve_quarantined_actions(
        self,
        instrument_id: UUID,
        sorted_bars: Sequence[MarketBar],
        quarantined_actions: Sequence[QuarantinedCorporateAction] | None,
    ) -> list[QuarantinedCorporateAction]:
        if quarantined_actions is not None:
            if not isinstance(quarantined_actions, Sequence) or isinstance(
                quarantined_actions, (str, bytes)
            ):
                raise TypeError(
                    "quarantined_actions must be a sequence of QuarantinedCorporateAction"
                )
            for i, q in enumerate(quarantined_actions):
                if not isinstance(q, QuarantinedCorporateAction):
                    raise TypeError(
                        f"quarantined_actions[{i}] must be a QuarantinedCorporateAction instance, "
                        f"got {type(q).__name__}"
                    )
            return [q for q in quarantined_actions if q.instrument_id == instrument_id]

        if self._quarantined_action_repository is not None and sorted_bars:
            last_bar_date = sorted_bars[-1].timestamp.date()
            repo_q = self._quarantined_action_repository.get_by_instrument(
                instrument_id=instrument_id,
                end_date=last_bar_date,
            )
            return [q for q in repo_q if q.instrument_id == instrument_id]

        return []

    @staticmethod
    def _build_split_epoch_getter(
        sorted_bars: list[MarketBar],
        resolved_actions: Sequence[CorporateAction],
    ) -> tuple[list[CorporateAction], list[date], dict[int, list[MarketBar]]]:
        split_actions = sorted(
            [a for a in resolved_actions if a.action_type == CorporateActionType.SPLIT],
            key=lambda a: a.execution_date,
        )
        split_dates = [s.execution_date for s in split_actions]
        epoch_cache: dict[int, list[MarketBar]] = {}
        return split_actions, split_dates, epoch_cache

    @staticmethod
    def _get_pit_adjusted_history(
        sorted_bars: list[MarketBar],
        obs_idx: int,
        obs_date: date,
        split_actions: list[CorporateAction],
        split_dates: list[date],
        epoch_cache: dict[int, list[MarketBar]],
    ) -> list[MarketBar]:
        if not split_actions:
            return sorted_bars[: obs_idx + 1]

        effective_count = bisect_right(split_dates, obs_date)
        if effective_count not in epoch_cache:
            if effective_count == 0:
                epoch_cache[0] = sorted_bars
            else:
                epoch_cache[effective_count] = AdjustedPriceService.adjust(
                    sorted_bars,
                    split_actions[:effective_count],
                    as_of_date=obs_date,
                )
        return epoch_cache[effective_count][: obs_idx + 1]

    @staticmethod
    def _validate_bar_provenance(
        instrument_id: UUID,
        sorted_bars: Sequence[MarketBar],
    ) -> None:
        if not sorted_bars:
            return
        bases = {b.price_basis for b in sorted_bars}
        if PriceBasis.UNKNOWN in bases:
            raise ValueError(
                f"Instrument {instrument_id} contains MarketBar rows with 'unknown' price_basis "
                "provenance. Re-ingest bars or explicitly classify provenance before dataset "
                "construction."
            )
        if len(bases) > 1:
            raise ValueError(
                f"Instrument {instrument_id} mixes incompatible MarketBar price bases: "
                f"{sorted(b.value for b in bases)}. Cannot safely construct dataset."
            )

    @staticmethod
    def _has_quarantined_in_range(
        quarantined_dates: Sequence[date],
        start_exclusive: date,
        end_inclusive: date,
    ) -> bool:
        return any(start_exclusive < qd <= end_inclusive for qd in quarantined_dates)

    def build_dataset(
        self,
        instrument_id: UUID,
        bars: Sequence[MarketBar],
        features: Sequence[FeatureDefinition],
        target: TargetDefinition,
        observation_dates: Sequence[date] | None = None,
        corporate_actions: Sequence[CorporateAction] | None = None,
        quarantined_actions: Sequence[QuarantinedCorporateAction] | None = None,
        universe: UniverseFilter | IndexCode | str | None = None,
    ) -> FeatureMatrix:
        """Construct a complete, point-in-time FeatureMatrix for an instrument."""
        if not isinstance(instrument_id, UUID):
            raise TypeError(
                f"instrument_id must be a UUID instance, got {type(instrument_id).__name__}"
            )
        if not isinstance(target, TargetDefinition):
            raise TypeError(
                f"target must be a TargetDefinition instance, got {type(target).__name__}"
            )
        if not isinstance(features, Sequence) or isinstance(features, (str, bytes)):
            raise TypeError("features must be a sequence of FeatureDefinition")
        if len(features) == 0:
            raise ValueError("At least one FeatureDefinition must be supplied")
        for i, defn in enumerate(features):
            if not isinstance(defn, FeatureDefinition):
                raise TypeError(
                    f"features[{i}] must be a FeatureDefinition instance, got {type(defn).__name__}"
                )

        if not isinstance(bars, Sequence) or isinstance(bars, (str, bytes)):
            raise TypeError("bars must be a sequence of MarketBar")
        for i, b in enumerate(bars):
            if not isinstance(b, MarketBar):
                raise TypeError(f"bars[{i}] must be a MarketBar instance, got {type(b).__name__}")

        inst_bars = [b for b in bars if b.instrument_id == instrument_id]
        sorted_bars = sorted(inst_bars, key=lambda b: b.timestamp)
        self._validate_bar_provenance(instrument_id, sorted_bars)

        resolved_actions = self._resolve_corporate_actions(
            instrument_id=instrument_id,
            sorted_bars=sorted_bars,
            corporate_actions=corporate_actions,
            require_source=(target.name == "total_return"),
        )
        resolved_quarantined = self._resolve_quarantined_actions(
            instrument_id=instrument_id,
            sorted_bars=sorted_bars,
            quarantined_actions=quarantined_actions,
        )
        quarantined_dates = [q.execution_date for q in resolved_quarantined]
        max_lookback = _estimate_max_feature_lookback(features)

        feature_names: list[str] = []
        seen_names: set[str] = set()
        for defn in features:
            col_name = generate_feature_name(defn)
            if col_name in seen_names:
                raise ValueError(
                    f"Duplicate feature configuration or column name collision detected: '{col_name}'"
                )
            seen_names.add(col_name)
            feature_names.append(col_name)

        req_dates: list[date] | None = None
        if observation_dates is not None:
            if not isinstance(observation_dates, Sequence) or isinstance(
                observation_dates, (str, bytes)
            ):
                raise TypeError("observation_dates must be a sequence of date")
            req_dates = []
            for i, d in enumerate(observation_dates):
                if isinstance(d, datetime):
                    raise TypeError(f"observation_dates[{i}] must be a date, not a datetime")
                if not isinstance(d, date):
                    raise TypeError(
                        f"observation_dates[{i}] must be a date instance, got {type(d).__name__}"
                    )
                req_dates.append(d)
            if len(req_dates) != len(set(req_dates)):
                raise ValueError("Duplicate observation dates requested")

        bar_dates = [b.timestamp.date() for b in sorted_bars]
        if len(bar_dates) != len(set(bar_dates)):
            raise ValueError(
                f"Duplicate market observation dates found for instrument {instrument_id}. "
                f"Deduplicate the input bars before constructing a dataset."
            )

        if req_dates is None:
            candidate_dates = bar_dates
        else:
            bar_date_set = set(bar_dates)
            sorted_req_dates = sorted(req_dates)
            candidate_dates = [d for d in sorted_req_dates if d in bar_date_set]

        candidate_dates = self._apply_universe_filter(instrument_id, candidate_dates, universe)

        date_to_idx = {b.timestamp.date(): i for i, b in enumerate(sorted_bars)}
        split_actions, split_dates, epoch_cache = self._build_split_epoch_getter(
            sorted_bars, resolved_actions
        )

        rows: list[DatasetRow] = []
        dropped_incomplete_feature_count = 0
        dropped_incomplete_target_count = 0

        for obs_date in candidate_dates:
            obs_idx = date_to_idx[obs_date]

            # Exclude rows whose feature lookback window crosses a quarantined event
            if quarantined_dates:
                lookback_start_idx = max(0, obs_idx - max_lookback + 1)
                lookback_start_date = sorted_bars[lookback_start_idx].timestamp.date()
                if self._has_quarantined_in_range(
                    quarantined_dates, lookback_start_date, obs_date
                ) or (obs_idx == 0 and obs_date in quarantined_dates):
                    dropped_incomplete_feature_count += 1
                    continue

            history_bars = self._get_pit_adjusted_history(
                sorted_bars=sorted_bars,
                obs_idx=obs_idx,
                obs_date=obs_date,
                split_actions=split_actions,
                split_dates=split_dates,
                epoch_cache=epoch_cache,
            )

            ctx = FeatureCalculationContext(
                instrument_id=instrument_id,
                as_of_date=obs_date,
                market_bars=history_bars,
            )

            row_features: list[Decimal] = []
            has_missing_feature = False

            for defn in features:
                f_val = self._feature_engine.calculate(defn, ctx)
                if f_val is None or not f_val.value.is_finite():
                    has_missing_feature = True
                    break
                row_features.append(f_val.value)

            if has_missing_feature:
                dropped_incomplete_feature_count += 1
                continue

            h = target.horizon_bars
            future_idx = obs_idx + h
            realization_date = (
                sorted_bars[future_idx].timestamp.date() if future_idx < len(sorted_bars) else None
            )

            # Exclude rows whose target horizon crosses a quarantined corporate event
            if quarantined_dates and (
                (
                    realization_date is not None
                    and realization_date > obs_date
                    and self._has_quarantined_in_range(
                        quarantined_dates, obs_date, realization_date
                    )
                )
                or (realization_date is None and any(q > obs_date for q in quarantined_dates))
            ):
                dropped_incomplete_target_count += 1
                continue

            if realization_date is not None and realization_date > obs_date:
                horizon_actions = [
                    a for a in resolved_actions if obs_date < a.execution_date <= realization_date
                ]
            else:
                horizon_actions = []

            if target.name == "total_return":
                target_val = self._total_return_calculator.calculate(
                    definition=target,
                    instrument_id=instrument_id,
                    bars=sorted_bars,
                    observation_date=obs_date,
                    corporate_actions=horizon_actions,
                )
            else:
                horizon_splits = [
                    a for a in horizon_actions if a.action_type == CorporateActionType.SPLIT
                ]
                if horizon_splits:
                    target_val = self._target_calculator.calculate(
                        definition=target,
                        instrument_id=instrument_id,
                        bars=sorted_bars,
                        observation_date=obs_date,
                        corporate_actions=horizon_splits,
                    )
                else:
                    target_val = self._target_calculator.calculate(
                        definition=target,
                        instrument_id=instrument_id,
                        bars=sorted_bars,
                        observation_date=obs_date,
                    )

            if realization_date is None or realization_date <= obs_date:
                dropped_incomplete_target_count += 1
                continue

            if target_val is None or not target_val.value.is_finite():
                dropped_incomplete_target_count += 1
                continue

            row = DatasetRow(
                instrument_id=instrument_id,
                observation_date=obs_date,
                realization_date=target_val.realization_date,
                feature_values=tuple(row_features),
                target_value=target_val.value,
            )
            rows.append(row)

        return FeatureMatrix(
            instrument_id=instrument_id,
            feature_names=tuple(feature_names),
            feature_definitions=tuple(features),
            target_definition=target,
            rows=tuple(rows),
            dropped_incomplete_feature_count=dropped_incomplete_feature_count,
            dropped_incomplete_target_count=dropped_incomplete_target_count,
        )

    def build_inference_dataset(
        self,
        instrument_id: UUID,
        bars: Sequence[MarketBar],
        features: Sequence[FeatureDefinition],
        observation_dates: Sequence[date] | None = None,
        corporate_actions: Sequence[CorporateAction] | None = None,
        quarantined_actions: Sequence[QuarantinedCorporateAction] | None = None,
        universe: UniverseFilter | IndexCode | str | None = None,
    ) -> InferenceMatrix:
        """Construct an unlabeled, point-in-time InferenceMatrix for model inference."""
        if not isinstance(instrument_id, UUID):
            raise TypeError(
                f"instrument_id must be a UUID instance, got {type(instrument_id).__name__}"
            )
        if not isinstance(features, Sequence) or isinstance(features, (str, bytes)):
            raise TypeError("features must be a sequence of FeatureDefinition")
        if len(features) == 0:
            raise ValueError("At least one FeatureDefinition must be supplied")
        for i, defn in enumerate(features):
            if not isinstance(defn, FeatureDefinition):
                raise TypeError(
                    f"features[{i}] must be a FeatureDefinition instance, got {type(defn).__name__}"
                )

        if not isinstance(bars, Sequence) or isinstance(bars, (str, bytes)):
            raise TypeError("bars must be a sequence of MarketBar")
        for i, b in enumerate(bars):
            if not isinstance(b, MarketBar):
                raise TypeError(f"bars[{i}] must be a MarketBar instance, got {type(b).__name__}")

        inst_bars = [b for b in bars if b.instrument_id == instrument_id]
        sorted_bars = sorted(inst_bars, key=lambda b: b.timestamp)
        self._validate_bar_provenance(instrument_id, sorted_bars)

        resolved_actions = self._resolve_corporate_actions(
            instrument_id=instrument_id,
            sorted_bars=sorted_bars,
            corporate_actions=corporate_actions,
            require_source=False,
        )
        resolved_quarantined = self._resolve_quarantined_actions(
            instrument_id=instrument_id,
            sorted_bars=sorted_bars,
            quarantined_actions=quarantined_actions,
        )
        quarantined_dates = [q.execution_date for q in resolved_quarantined]
        max_lookback = _estimate_max_feature_lookback(features)

        feature_names: list[str] = []
        seen_names: set[str] = set()
        for defn in features:
            col_name = generate_feature_name(defn)
            if col_name in seen_names:
                raise ValueError(
                    f"Duplicate feature configuration or column name collision detected: '{col_name}'"
                )
            seen_names.add(col_name)
            feature_names.append(col_name)

        req_dates: list[date] | None = None
        if observation_dates is not None:
            if not isinstance(observation_dates, Sequence) or isinstance(
                observation_dates, (str, bytes)
            ):
                raise TypeError("observation_dates must be a sequence of date")
            req_dates = []
            for i, d in enumerate(observation_dates):
                if isinstance(d, datetime):
                    raise TypeError(f"observation_dates[{i}] must be a date, not a datetime")
                if not isinstance(d, date):
                    raise TypeError(
                        f"observation_dates[{i}] must be a date instance, got {type(d).__name__}"
                    )
                req_dates.append(d)
            if len(req_dates) != len(set(req_dates)):
                raise ValueError("Duplicate observation dates requested")

        bar_dates = [b.timestamp.date() for b in sorted_bars]
        if len(bar_dates) != len(set(bar_dates)):
            raise ValueError(
                f"Duplicate market observation dates found for instrument {instrument_id}. "
                f"Deduplicate the input bars before constructing a dataset."
            )

        if req_dates is None:
            candidate_dates = bar_dates
        else:
            bar_date_set = set(bar_dates)
            sorted_req_dates = sorted(req_dates)
            candidate_dates = [d for d in sorted_req_dates if d in bar_date_set]

        candidate_dates = self._apply_universe_filter(instrument_id, candidate_dates, universe)

        date_to_idx = {b.timestamp.date(): i for i, b in enumerate(sorted_bars)}
        split_actions, split_dates, epoch_cache = self._build_split_epoch_getter(
            sorted_bars, resolved_actions
        )

        rows: list[InferenceRow] = []
        dropped_incomplete_feature_count = 0

        for obs_date in candidate_dates:
            obs_idx = date_to_idx[obs_date]

            if quarantined_dates:
                lookback_start_idx = max(0, obs_idx - max_lookback + 1)
                lookback_start_date = sorted_bars[lookback_start_idx].timestamp.date()
                if self._has_quarantined_in_range(
                    quarantined_dates, lookback_start_date, obs_date
                ) or (obs_idx == 0 and obs_date in quarantined_dates):
                    dropped_incomplete_feature_count += 1
                    continue

            history_bars = self._get_pit_adjusted_history(
                sorted_bars=sorted_bars,
                obs_idx=obs_idx,
                obs_date=obs_date,
                split_actions=split_actions,
                split_dates=split_dates,
                epoch_cache=epoch_cache,
            )

            ctx = FeatureCalculationContext(
                instrument_id=instrument_id,
                as_of_date=obs_date,
                market_bars=history_bars,
            )

            row_features: list[Decimal] = []
            has_missing_feature = False

            for defn in features:
                f_val = self._feature_engine.calculate(defn, ctx)
                if f_val is None or not f_val.value.is_finite():
                    has_missing_feature = True
                    break
                row_features.append(f_val.value)

            if has_missing_feature:
                dropped_incomplete_feature_count += 1
                continue

            row = InferenceRow(
                instrument_id=instrument_id,
                observation_date=obs_date,
                feature_values=tuple(row_features),
            )
            rows.append(row)

        return InferenceMatrix(
            instrument_id=instrument_id,
            feature_names=tuple(feature_names),
            feature_definitions=tuple(features),
            rows=tuple(rows),
            dropped_incomplete_feature_count=dropped_incomplete_feature_count,
        )
