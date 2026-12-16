from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from asian_asteroid_destroyers.chromosomes import compile_subsystem
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.targeting import TargetingEngine

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import (
        ControllerChromosome,
        NodeRole,
        SubsystemNode,
    )
    from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.sa import SituationalAwareness
    from asian_asteroid_destroyers.targeting import (
        AsteroidKinematicsBatch,
        PrimaryTargetSummary,
        PrimaryThreatSummary,
        ShipContextSnapshot,
    )

__all__ = ["DagExecutionResult", "FuzzyDagExecutor"]

_EMPTY_F64: Final[npt.NDArray[np.float64]] = np.empty(0, dtype=np.float64)

_SHIP_CONTROL_ROLES: Final[frozenset[NodeRole]] = frozenset(
    {"thrust", "turn_rate", "fire", "mine"}
)

_SHIP_CONTEXT_KEY_TO_SLOT: Final[dict[str, int]] = {
    "ship_speed_norm": 0,
    "ship_turn_rate_norm": 1,
    "ammo_ratio_norm": 2,
    "asteroid_count_norm": 3,
}

_SUMMARY_SHIP_KEYS: Final[frozenset[str]] = frozenset(
    {
        "max_threat",
        "field_threat_norm",
        "threat_bearing_signed",
        "threat_danger_time_norm",
        "threat_evade_turn_signed",
        "best_target_score",
        "target_aim_error_norm",
        "target_aim_error_signed",
        "target_aim_align_unit",
        "target_lead_error_signed",
        "target_range_norm",
        "target_in_bounds_intercept_feasibility_norm",
    }
)


class _InputKind(IntEnum):
    PER_ASTEROID_FEATURE = auto()
    PER_ASTEROID_NODE = auto()
    SHIP_CONTEXT = auto()
    SUMMARY_SHIP = auto()
    PER_ASTEROID_AGGREGATED_TO_SHIP = auto()
    SHIP_NODE = auto()


class _AggregationKind(IntEnum):
    MAX = auto()
    MEAN = auto()
    TARGET = auto()
    THREAT = auto()


class _ResolvedInput(NamedTuple):
    kind: _InputKind
    key: str
    slot: int
    aggregation_kind: _AggregationKind | None = None


class _CompiledDagNode(NamedTuple):
    node: SubsystemNode
    engine: TSKInferenceEngine
    inputs: tuple[_ResolvedInput, ...]
    slot: int
    does_require_summaries_before: bool
    has_summary_input: bool
    has_aggregated_input: bool


class DagExecutionResult(NamedTuple):
    """Outputs produced by evaluating the fuzzy DAG for a single simulation tick."""

    ship_outputs: dict[str, float]
    role_ship_outputs: dict[NodeRole, float]
    per_asteroid_outputs: dict[str, npt.NDArray[np.float64]]
    kinematics: AsteroidKinematicsBatch
    threat_summary: PrimaryThreatSummary
    target_summary: PrimaryTargetSummary


def _parse_aggregated_key(
    key: str,
    per_asteroid_node_slots: dict[str, int],
) -> tuple[int, _AggregationKind] | None:
    if "__" in key:
        base_name, suffix = key.split("__", 1)
        slot = per_asteroid_node_slots.get(base_name)
        if slot is None:
            return None
        if suffix == "max":
            return slot, _AggregationKind.MAX
        if suffix == "mean":
            return slot, _AggregationKind.MEAN
        if suffix == "target":
            return slot, _AggregationKind.TARGET
        if suffix == "threat":
            return slot, _AggregationKind.THREAT
        raise KeyError(
            f"Unsupported per-asteroid aggregation '{suffix}' on '{key}'."
        )
    slot = per_asteroid_node_slots.get(key)
    if slot is not None:
        return slot, _AggregationKind.MAX
    return None


class FuzzyDagExecutor:
    """Compiles and executes a topologically ordered `ControllerChromosome` DAG."""

    __slots__: tuple[str, ...] = (
        "_nodes",
        "_settings",
        "_targeting_engine",
        "_max_per_asteroid_inputs",
        "_per_asteroid_slot_names",
        "_ship_slot_names",
        "_ship_role_to_slot",
        "_does_need_final_summaries",
        "_does_need_asteroid_features",
        "_threat_buffer",
        "_target_buffer",
        "_batch_buffer",
        "_ship_input_buffers",
        "_per_asteroid_slot_arrays",
        "_ship_slot_values",
        "_per_asteroid_outputs",
        "_ship_outputs",
        "_node_output_map",
    )

    _nodes: Final[tuple[_CompiledDagNode, ...]]
    _settings: Final[KesslerGameSettings]
    _targeting_engine: Final[TargetingEngine]

    _max_per_asteroid_inputs: Final[int]
    _per_asteroid_slot_names: Final[tuple[str, ...]]
    _ship_slot_names: Final[tuple[str, ...]]
    _ship_role_to_slot: Final[dict[NodeRole, int]]
    _does_need_final_summaries: Final[bool]
    _does_need_asteroid_features: Final[bool]

    _threat_buffer: npt.NDArray[np.float64]
    _target_buffer: npt.NDArray[np.float64]
    _batch_buffer: npt.NDArray[np.float64] | None
    _ship_input_buffers: Final[dict[int, list[float]]]

    _per_asteroid_slot_arrays: Final[list[npt.NDArray[np.float64] | None]]
    _ship_slot_values: Final[list[float]]
    _per_asteroid_outputs: Final[dict[str, npt.NDArray[np.float64]]]
    _ship_outputs: Final[dict[str, float]]
    _node_output_map: Final[dict[str, npt.NDArray[np.float64]]]

    def __init__(
        self,
        chromosome: ControllerChromosome,
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    ) -> None:
        self._settings = settings
        self._targeting_engine = TargetingEngine(settings=settings)

        compiled_nodes_list: list[_CompiledDagNode] = []

        per_asteroid_node_slots: dict[str, int] = {}
        ship_node_slots: dict[str, int] = {}
        ship_role_to_slot: dict[NodeRole, int] = {}
        per_asteroid_slot_names: list[str] = []
        ship_slot_names: list[str] = []
        ship_input_buffers: dict[int, list[float]] = {}

        max_inputs = 0
        summaries_already_built = False
        needs_asteroid_features = False

        for node in chromosome.nodes:
            engine = compile_subsystem(node.subsystem)

            resolved_inputs: list[_ResolvedInput] = []
            needs_summaries_here = False
            has_summary_input = False
            has_aggregated_input = False

            for key in node.input_keys:
                if node.scope == "per_asteroid":
                    if key in per_asteroid_node_slots:
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.PER_ASTEROID_NODE,
                                key=key,
                                slot=per_asteroid_node_slots[key],
                            )
                        )
                    elif key in ship_node_slots:
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.SHIP_NODE,
                                key=key,
                                slot=ship_node_slots[key],
                            )
                        )
                    elif key in _SHIP_CONTEXT_KEY_TO_SLOT:
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.SHIP_CONTEXT,
                                key=key,
                                slot=_SHIP_CONTEXT_KEY_TO_SLOT[key],
                            )
                        )
                    elif key in _SUMMARY_SHIP_KEYS:
                        has_summary_input = True
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.SUMMARY_SHIP,
                                key=key,
                                slot=-1,
                            )
                        )
                        if not summaries_already_built:
                            needs_summaries_here = True
                    else:
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.PER_ASTEROID_FEATURE,
                                key=key,
                                slot=-1,
                            )
                        )
                        needs_asteroid_features = True
                else:
                    aggregation = _parse_aggregated_key(
                        key,
                        per_asteroid_node_slots,
                    )
                    if aggregation is not None:
                        has_aggregated_input = True
                        aggregation_slot, aggregation_kind = aggregation
                        if (
                            aggregation_kind
                            in (
                                _AggregationKind.TARGET,
                                _AggregationKind.THREAT,
                            )
                            and not summaries_already_built
                        ):
                            needs_summaries_here = True
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.PER_ASTEROID_AGGREGATED_TO_SHIP,
                                key=key,
                                slot=aggregation_slot,
                                aggregation_kind=aggregation_kind,
                            )
                        )
                    elif key in ship_node_slots:
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.SHIP_NODE,
                                key=key,
                                slot=ship_node_slots[key],
                            )
                        )
                    elif key in _SHIP_CONTEXT_KEY_TO_SLOT:
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.SHIP_CONTEXT,
                                key=key,
                                slot=_SHIP_CONTEXT_KEY_TO_SLOT[key],
                            )
                        )
                    elif key in _SUMMARY_SHIP_KEYS:
                        has_summary_input = True
                        resolved_inputs.append(
                            _ResolvedInput(
                                kind=_InputKind.SUMMARY_SHIP,
                                key=key,
                                slot=-1,
                            )
                        )
                        if not summaries_already_built:
                            needs_summaries_here = True
                    else:
                        raise KeyError(
                            f"Ship node '{node.name}' requested unsupported "
                            + f"input key '{key}' for scope='ship'."
                        )

            if needs_summaries_here:
                summaries_already_built = True

            if node.scope == "per_asteroid":
                input_count = len(node.input_keys)
                if input_count > max_inputs:
                    max_inputs = input_count
                slot = len(per_asteroid_slot_names)
                per_asteroid_slot_names.append(node.name)
                per_asteroid_node_slots[node.name] = slot
            else:
                slot = len(ship_slot_names)
                ship_slot_names.append(node.name)
                ship_node_slots[node.name] = slot
                ship_input_buffers[slot] = [0.0] * len(node.input_keys)
                role = node.role
                if role in _SHIP_CONTROL_ROLES:
                    assert role is not None
                    ship_role_to_slot[role] = slot

            compiled_nodes_list.append(
                _CompiledDagNode(
                    node=node,
                    engine=engine,
                    inputs=tuple(resolved_inputs),
                    slot=slot,
                    does_require_summaries_before=needs_summaries_here,
                    has_summary_input=has_summary_input,
                    has_aggregated_input=has_aggregated_input,
                )
            )

        self._nodes = tuple(compiled_nodes_list)
        self._max_per_asteroid_inputs = max_inputs
        per_asteroid_names_tuple = tuple(per_asteroid_slot_names)
        ship_names_tuple = tuple(ship_slot_names)
        self._per_asteroid_slot_names = per_asteroid_names_tuple
        self._ship_slot_names = ship_names_tuple
        self._ship_role_to_slot = ship_role_to_slot
        self._does_need_final_summaries = not summaries_already_built
        self._does_need_asteroid_features = needs_asteroid_features

        self._ship_input_buffers = ship_input_buffers
        self._threat_buffer = _EMPTY_F64
        self._target_buffer = _EMPTY_F64
        self._batch_buffer = None

        self._per_asteroid_slot_arrays = [None] * len(per_asteroid_names_tuple)
        self._ship_slot_values = [0.0] * len(ship_names_tuple)
        self._per_asteroid_outputs = {
            name: _EMPTY_F64 for name in per_asteroid_names_tuple
        }
        self._ship_outputs = dict.fromkeys(ship_names_tuple, 0.0)
        self._node_output_map = {}

    @property
    def settings(self) -> KesslerGameSettings:
        return self._settings

    def execute(self, sa: SituationalAwareness) -> DagExecutionResult:
        """Evaluates all DAG nodes in topological order against `sa`."""
        targeting_engine = self._targeting_engine
        kinematics = targeting_engine.compute_kinematics(sa)
        ship_context = targeting_engine.build_ship_context(sa)
        ship_context_values: tuple[float, float, float, float] = (
            ship_context.ship_speed_norm,
            ship_context.ship_turn_rate_norm,
            ship_context.ammo_ratio_norm,
            ship_context.asteroid_count_norm,
        )

        asteroid_count = sa.asteroid_sizes.size
        per_asteroid_map: dict[str, npt.NDArray[np.float64]] | None
        if asteroid_count == 0:
            per_asteroid_map = None
        else:
            node_output_map = self._node_output_map
            node_output_map.clear()
            if self._does_need_asteroid_features:
                node_output_map.update(
                    targeting_engine.build_feature_map(sa, kinematics)
                )
            per_asteroid_map = node_output_map

        threat_scores, target_scores, batch_buffer = (
            self._ensure_asteroid_buffers(asteroid_count)
        )

        per_asteroid_slot_arrays = self._per_asteroid_slot_arrays
        ship_slot_values = self._ship_slot_values

        summaries: (
            tuple[PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]]
            | None
        ) = None

        for compiled in self._nodes:
            node = compiled.node
            engine = compiled.engine
            node_name = node.name
            slot = compiled.slot

            if compiled.does_require_summaries_before and summaries is None:
                summaries = self._build_summaries(
                    sa,
                    kinematics,
                    threat_scores,
                    target_scores,
                    ship_context,
                )

            if node.scope == "per_asteroid":
                if asteroid_count == 0:
                    per_asteroid_slot_arrays[slot] = _EMPTY_F64
                    continue

                assert batch_buffer is not None
                resolved_inputs = compiled.inputs
                input_count = len(resolved_inputs)
                batch_view = batch_buffer[:, :input_count]

                summary_ship_map: dict[str, float] | None = None
                if compiled.has_summary_input:
                    if summaries is None:
                        summaries = self._build_summaries(
                            sa,
                            kinematics,
                            threat_scores,
                            target_scores,
                            ship_context,
                        )
                    assert summaries is not None
                    summary_ship_map = summaries[2]

                for column_index, item in enumerate(resolved_inputs):
                    kind = item.kind
                    if kind == _InputKind.PER_ASTEROID_FEATURE:
                        if per_asteroid_map is None:
                            raise KeyError(
                                f"Per-asteroid node '{node_name}' requested "
                                + f"feature '{item.key}' with no features."
                            )
                        feature_array = per_asteroid_map.get(item.key)
                        if feature_array is None:
                            raise KeyError(
                                f"Per-asteroid node '{node_name}' requested "
                                + f"unknown input key '{item.key}'."
                            )
                        batch_view[:, column_index] = feature_array
                    elif kind == _InputKind.PER_ASTEROID_NODE:
                        node_array = per_asteroid_slot_arrays[item.slot]
                        assert node_array is not None
                        batch_view[:, column_index] = node_array
                    elif kind == _InputKind.SHIP_CONTEXT:
                        batch_view[:, column_index] = ship_context_values[
                            item.slot
                        ]
                    elif kind == _InputKind.SUMMARY_SHIP:
                        assert summary_ship_map is not None
                        summary_value = summary_ship_map.get(item.key)
                        if summary_value is None:
                            raise KeyError(
                                f"Per-asteroid node '{node_name}' requested "
                                + f"unknown summary key '{item.key}'."
                            )
                        batch_view[:, column_index] = summary_value
                    elif kind == _InputKind.SHIP_NODE:
                        batch_view[:, column_index] = ship_slot_values[
                            item.slot
                        ]
                    elif kind == _InputKind.PER_ASTEROID_AGGREGATED_TO_SHIP:
                        raise KeyError(
                            f"Per-asteroid node '{node_name}' cannot consume "
                            + f"ship-aggregated input '{item.key}'."
                        )

                scores = engine.infer_batch(
                    batch_view,
                    fallback_default=node.fallback_default,
                )
                per_asteroid_slot_arrays[slot] = scores
                if per_asteroid_map is not None:
                    per_asteroid_map[node_name] = scores

                if node.role == "threat":
                    threat_scores = scores
                elif node.role == "target":
                    target_scores = scores

            else:
                if (
                    compiled.has_summary_input or compiled.has_aggregated_input
                ) and summaries is None:
                    summaries = self._build_summaries(
                        sa,
                        kinematics,
                        threat_scores,
                        target_scores,
                        ship_context,
                    )

                active_ship_features = (
                    summaries[2] if summaries is not None else None
                )
                input_vector = self._ship_input_buffers[slot]

                for index, item in enumerate(compiled.inputs):
                    kind = item.kind
                    if kind == _InputKind.SHIP_NODE:
                        input_vector[index] = ship_slot_values[item.slot]
                    elif kind == _InputKind.SHIP_CONTEXT:
                        input_vector[index] = ship_context_values[item.slot]
                    elif kind == _InputKind.SUMMARY_SHIP:
                        assert active_ship_features is not None
                        value = active_ship_features.get(item.key)
                        if value is None:
                            raise KeyError(
                                f"Ship node '{node_name}' requested unknown "
                                + f"input key '{item.key}'."
                            )
                        input_vector[index] = value
                    elif kind == _InputKind.PER_ASTEROID_AGGREGATED_TO_SHIP:
                        input_vector[index] = self._aggregate_per_asteroid(
                            slot=item.slot,
                            aggregation_kind=item.aggregation_kind,
                            asteroid_count=asteroid_count,
                            summaries=summaries,
                            fallback=node.fallback_default,
                        )
                    else:
                        raise KeyError(
                            f"Ship node '{node_name}' requested unsupported "
                            + f"input key '{item.key}' for scope='ship'."
                        )

                scalar_out = engine.infer(
                    input_vector,
                    fallback_default=node.fallback_default,
                )
                ship_slot_values[slot] = scalar_out
                if active_ship_features is not None:
                    active_ship_features[node_name] = scalar_out

        if summaries is None and self._does_need_final_summaries:
            summaries = self._build_summaries(
                sa,
                kinematics,
                threat_scores,
                target_scores,
                ship_context,
            )

        assert summaries is not None

        per_asteroid_outputs = self._per_asteroid_outputs
        for slot_index, name in enumerate(self._per_asteroid_slot_names):
            array = per_asteroid_slot_arrays[slot_index]
            per_asteroid_outputs[name] = (
                array if array is not None else _EMPTY_F64
            )

        ship_outputs = self._ship_outputs
        for slot_index, name in enumerate(self._ship_slot_names):
            ship_outputs[name] = ship_slot_values[slot_index]

        role_outputs: dict[NodeRole, float] = {
            role: ship_slot_values[role_slot]
            for role, role_slot in self._ship_role_to_slot.items()
        }

        return DagExecutionResult(
            ship_outputs=ship_outputs,
            role_ship_outputs=role_outputs,
            per_asteroid_outputs=per_asteroid_outputs,
            kinematics=kinematics,
            threat_summary=summaries[0],
            target_summary=summaries[1],
        )

    def _aggregate_per_asteroid(
        self,
        *,
        slot: int,
        aggregation_kind: _AggregationKind | None,
        asteroid_count: int,
        summaries: tuple[
            PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]
        ]
        | None,
        fallback: float,
    ) -> float:
        if asteroid_count == 0 or aggregation_kind is None:
            return fallback
        array = self._per_asteroid_slot_arrays[slot]
        if array is None or array.size == 0:
            return fallback
        if aggregation_kind == _AggregationKind.MAX:
            return float(np.max(array))
        if aggregation_kind == _AggregationKind.MEAN:
            return float(np.mean(array))
        if (
            aggregation_kind == _AggregationKind.TARGET
            and summaries is not None
        ):
            index = summaries[1].target_index
            if 0 <= index < array.size:
                return array.item(index)
            return fallback
        if (
            aggregation_kind == _AggregationKind.THREAT
            and summaries is not None
        ):
            index = summaries[0].threat_index
            if 0 <= index < array.size:
                return array.item(index)
            return fallback
        return float(np.max(array))

    def _ensure_asteroid_buffers(
        self,
        asteroid_count: int,
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64] | None,
    ]:
        if asteroid_count == 0:
            return _EMPTY_F64, _EMPTY_F64, None

        if self._threat_buffer.shape[0] < asteroid_count:
            new_cap = max(self._threat_buffer.shape[0] * 2, asteroid_count)
            self._threat_buffer = np.empty(new_cap, dtype=np.float64)
        if self._target_buffer.shape[0] < asteroid_count:
            new_cap = max(self._target_buffer.shape[0] * 2, asteroid_count)
            self._target_buffer = np.empty(new_cap, dtype=np.float64)

        threat_scores = self._threat_buffer[:asteroid_count]
        target_scores = self._target_buffer[:asteroid_count]
        threat_scores.fill(0.0)
        target_scores.fill(0.0)

        max_inputs = self._max_per_asteroid_inputs
        if max_inputs <= 0:
            current_batch = self._batch_buffer
            if (
                current_batch is None
                or current_batch.shape[0] < asteroid_count
            ):
                previous_rows = (
                    current_batch.shape[0] if current_batch is not None else 0
                )
                new_rows = max(previous_rows * 2, asteroid_count)
                current_batch = np.empty((new_rows, 0), dtype=np.float64)
                self._batch_buffer = current_batch
            return (
                threat_scores,
                target_scores,
                current_batch[:asteroid_count, :0],
            )

        current_batch = self._batch_buffer
        if (
            current_batch is None
            or current_batch.shape[0] < asteroid_count
            or current_batch.shape[1] < max_inputs
        ):
            previous_rows = (
                current_batch.shape[0] if current_batch is not None else 0
            )
            previous_columns = (
                current_batch.shape[1] if current_batch is not None else 0
            )
            new_rows = max(previous_rows * 2, asteroid_count)
            new_columns = max(previous_columns, max_inputs)
            current_batch = np.empty((new_rows, new_columns), dtype=np.float64)
            self._batch_buffer = current_batch

        return (
            threat_scores,
            target_scores,
            current_batch[:asteroid_count, :max_inputs],
        )

    def _build_summaries(
        self,
        sa: SituationalAwareness,
        kinematics: AsteroidKinematicsBatch,
        threat_scores: npt.NDArray[np.float64],
        target_scores: npt.NDArray[np.float64],
        ship_context: ShipContextSnapshot,
    ) -> tuple[PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]]:
        return self._targeting_engine.summarize(
            sa=sa,
            kinematics=kinematics,
            threat_scores=threat_scores,
            target_scores=target_scores,
            ship_context=ship_context,
        )
