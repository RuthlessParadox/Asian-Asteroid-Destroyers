from __future__ import annotations

from enum import IntEnum, auto
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from asian_asteroid_destroyers.chromosomes import compile_subsystem
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.targeting import TargetingEngine

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import (
        ControllerChromosome,
        NodeRole,
        SubsystemNode,
    )
    from asian_asteroid_destroyers.game_settings import KesslerGameSettings
    from asian_asteroid_destroyers.sa import SituationalAwareness
    from asian_asteroid_destroyers.targeting import (
        AsteroidKinematicsBatch,
        OpponentSummary,
        PrimaryTargetSummary,
        PrimaryThreatSummary,
        ShipContextSnapshot,
    )

__all__ = ["DagExecutionResult", "FuzzyDagExecutor"]

_EMPTY_F64: Final[npt.NDArray[np.float64]] = np.empty(0, dtype=np.float64)

_SHIP_CONTROL_ROLES: Final[frozenset[NodeRole]] = frozenset(
    {"thrust", "turn_rate", "fire", "mine"}
)

_SHIP_CONTEXT_KEYS: Final[tuple[str, ...]] = (
    "ship_speed_norm",
    "ship_turn_rate_norm",
    "ammo_ratio_norm",
    "asteroid_count_norm",
)

_SUMMARY_SHIP_KEYS: Final[tuple[str, ...]] = (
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
)

_OPPONENT_SHIP_KEYS: Final[tuple[str, ...]] = (
    "opponent_threat_norm",
    "opponent_bearing_signed",
    "opponent_evade_turn_signed",
    "opponent_mine_hazard_norm",
)


class _InputKind(IntEnum):
    SCALAR = auto()
    MAX = auto()
    MEAN = auto()
    TARGET = auto()
    THREAT = auto()


class _ShipInputSpec(NamedTuple):
    kind: _InputKind
    slot: int
    fallback: float


class _CompiledAsteroidNode(NamedTuple):
    node: SubsystemNode
    infer_batch: Callable[
        [npt.NDArray[np.float64], float],
        npt.NDArray[np.float64],
    ]
    fallback_default: float
    slot: int
    input_count: int
    feature_sources: tuple[tuple[int, int], ...]
    node_sources: tuple[tuple[int, int], ...]
    scalar_sources: tuple[tuple[int, int], ...]
    needs_summaries_before: bool
    role: NodeRole | None


class _CompiledShipNode(NamedTuple):
    node: SubsystemNode
    infer: Callable[[Sequence[float], float], float]
    fallback_default: float
    slot: int
    input_specs: tuple[_ShipInputSpec, ...]
    needs_summaries_before: bool


class _AsteroidStep(NamedTuple):
    asteroid_node: _CompiledAsteroidNode


class _ShipStep(NamedTuple):
    ship_node: _CompiledShipNode


_CompiledDagStep = _AsteroidStep | _ShipStep


class DagExecutionResult(NamedTuple):
    """Outputs produced by evaluating the fuzzy DAG for a single simulation tick."""

    ship_outputs: dict[str, float]
    role_ship_outputs: dict[NodeRole, float]
    per_asteroid_outputs: dict[str, npt.NDArray[np.float64]]
    kinematics: AsteroidKinematicsBatch
    threat_summary: PrimaryThreatSummary
    target_summary: PrimaryTargetSummary
    opponent_summary: OpponentSummary


def _parse_aggregated_key(
    key: str,
    per_asteroid_node_slots: dict[str, int],
) -> tuple[int, _InputKind] | None:
    if "__" in key:
        base_name, suffix = key.split("__", 1)
        slot = per_asteroid_node_slots.get(base_name)
        if slot is None:
            return None
        if suffix == "max":
            return slot, _InputKind.MAX
        if suffix == "mean":
            return slot, _InputKind.MEAN
        if suffix == "target":
            return slot, _InputKind.TARGET
        if suffix == "threat":
            return slot, _InputKind.THREAT
        raise KeyError(
            f"Unsupported per-asteroid aggregation '{suffix}' on '{key}'."
        )
    slot = per_asteroid_node_slots.get(key)
    if slot is not None:
        return slot, _InputKind.MAX
    return None


class FuzzyDagExecutor:
    """Compiles and executes a topologically ordered `ControllerChromosome` DAG."""

    __slots__: tuple[str, ...] = (
        "_steps",
        "_settings",
        "_targeting_engine",
        "_max_per_asteroid_inputs",
        "_per_asteroid_slot_name_pairs",
        "_ship_slot_name_pairs",
        "_ship_role_slots",
        "_summary_slot_base",
        "_context_slot_base",
        "_opponent_slot_base",
        "_needed_feature_keys",
        "_does_need_final_summaries",
        "_has_threat_role_node",
        "_has_target_role_node",
        "_threat_buffer",
        "_target_buffer",
        "_batch_buffer",
        "_ship_input_buffers",
        "_per_asteroid_slot_arrays",
        "_scalar_slot_values",
        "_per_asteroid_outputs",
        "_ship_outputs",
        "_role_ship_outputs",
    )

    _steps: Final[tuple[_CompiledDagStep, ...]]
    _settings: Final[KesslerGameSettings]
    _targeting_engine: Final[TargetingEngine]

    _max_per_asteroid_inputs: Final[int]
    _per_asteroid_slot_name_pairs: Final[tuple[tuple[int, str], ...]]
    _ship_slot_name_pairs: Final[tuple[tuple[int, str], ...]]
    _ship_role_slots: Final[tuple[tuple[NodeRole, int], ...]]
    _summary_slot_base: Final[int]
    _context_slot_base: Final[int]
    _opponent_slot_base: Final[int]
    _needed_feature_keys: Final[tuple[str, ...]]
    _does_need_final_summaries: Final[bool]
    _has_threat_role_node: Final[bool]
    _has_target_role_node: Final[bool]

    _threat_buffer: npt.NDArray[np.float64]
    _target_buffer: npt.NDArray[np.float64]
    _batch_buffer: npt.NDArray[np.float64] | None
    _ship_input_buffers: Final[list[list[float]]]

    _per_asteroid_slot_arrays: Final[list[npt.NDArray[np.float64] | None]]
    _scalar_slot_values: Final[list[float]]
    _per_asteroid_outputs: Final[dict[str, npt.NDArray[np.float64]]]
    _ship_outputs: Final[dict[str, float]]
    _role_ship_outputs: Final[dict[NodeRole, float]]

    def __init__(
        self,
        chromosome: ControllerChromosome,
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    ) -> None:
        self._settings = settings
        self._targeting_engine = TargetingEngine(settings=settings)

        steps: list[_CompiledDagStep] = []

        per_asteroid_node_slots: dict[str, int] = {}
        ship_node_slots: dict[str, int] = {}
        ship_role_to_slot: dict[NodeRole, int] = {}
        per_asteroid_slot_names: list[str] = []
        ship_slot_names: list[str] = []
        ship_input_buffers: list[list[float]] = []

        feature_key_to_slot: dict[str, int] = {}
        needed_feature_keys: list[str] = []

        max_inputs = 0
        summaries_already_built = False
        has_threat_role_node = False
        has_target_role_node = False

        ship_nodes_count = 0
        for node in chromosome.nodes:
            if node.scope != "per_asteroid":
                slot = len(ship_slot_names)
                ship_slot_names.append(node.name)
                ship_node_slots[node.name] = slot
                ship_input_buffers.append([0.0] * len(node.input_keys))
                role = node.role
                if role in _SHIP_CONTROL_ROLES:
                    assert role is not None
                    ship_role_to_slot[role] = slot
                ship_nodes_count += 1

        summary_base_slot = ship_nodes_count
        context_base_slot = summary_base_slot + len(_SUMMARY_SHIP_KEYS)
        opponent_base_slot = context_base_slot + len(_SHIP_CONTEXT_KEYS)
        total_scalar_slots = opponent_base_slot + len(_OPPONENT_SHIP_KEYS)

        summary_key_to_slot: dict[str, int] = {
            summary_key: summary_base_slot + index
            for index, summary_key in enumerate(_SUMMARY_SHIP_KEYS)
        }
        ship_context_key_to_slot: dict[str, int] = {
            context_key: context_base_slot + index
            for index, context_key in enumerate(_SHIP_CONTEXT_KEYS)
        }
        opponent_key_to_slot: dict[str, int] = {
            opponent_key: opponent_base_slot + index
            for index, opponent_key in enumerate(_OPPONENT_SHIP_KEYS)
        }

        for node in chromosome.nodes:
            engine = compile_subsystem(node.subsystem)
            is_per_asteroid = node.scope == "per_asteroid"
            needs_summaries_here = False

            if is_per_asteroid:
                feature_sources: list[tuple[int, int]] = []
                node_sources: list[tuple[int, int]] = []
                scalar_sources: list[tuple[int, int]] = []

                for column_index, key in enumerate(node.input_keys):
                    per_asteroid_slot = per_asteroid_node_slots.get(key)
                    if per_asteroid_slot is not None:
                        node_sources.append((column_index, per_asteroid_slot))
                        continue

                    ship_slot = ship_node_slots.get(key)
                    if ship_slot is not None:
                        scalar_sources.append((column_index, ship_slot))
                        continue

                    context_slot = ship_context_key_to_slot.get(key)
                    if context_slot is not None:
                        scalar_sources.append((column_index, context_slot))
                        continue

                    opponent_slot = opponent_key_to_slot.get(key)
                    if opponent_slot is not None:
                        scalar_sources.append((column_index, opponent_slot))
                        if not summaries_already_built:
                            needs_summaries_here = True
                        continue

                    summary_slot = summary_key_to_slot.get(key)
                    if summary_slot is not None:
                        scalar_sources.append((column_index, summary_slot))
                        if not summaries_already_built:
                            needs_summaries_here = True
                        continue

                    feature_slot = feature_key_to_slot.get(key)
                    if feature_slot is None:
                        feature_slot = len(needed_feature_keys)
                        feature_key_to_slot[key] = feature_slot
                        needed_feature_keys.append(key)
                    feature_sources.append((column_index, feature_slot))

                if needs_summaries_here:
                    summaries_already_built = True

                input_count = len(node.input_keys)
                if input_count > max_inputs:
                    max_inputs = input_count

                slot = len(per_asteroid_slot_names)
                per_asteroid_slot_names.append(node.name)
                per_asteroid_node_slots[node.name] = slot

                role = node.role
                if role == "threat":
                    has_threat_role_node = True
                elif role == "target":
                    has_target_role_node = True

                asteroid_compiled = _CompiledAsteroidNode(
                    node=node,
                    infer_batch=engine.infer_batch,
                    fallback_default=node.fallback_default,
                    slot=slot,
                    input_count=input_count,
                    feature_sources=tuple(feature_sources),
                    node_sources=tuple(node_sources),
                    scalar_sources=tuple(scalar_sources),
                    needs_summaries_before=needs_summaries_here,
                    role=role,
                )
                steps.append(_AsteroidStep(asteroid_node=asteroid_compiled))
            else:
                input_specs: list[_ShipInputSpec] = []
                fallback = node.fallback_default

                for key in node.input_keys:
                    aggregation = _parse_aggregated_key(
                        key,
                        per_asteroid_node_slots,
                    )
                    if aggregation is not None:
                        aggregation_slot, aggregation_kind = aggregation
                        if (
                            aggregation_kind
                            in (_InputKind.TARGET, _InputKind.THREAT)
                            and not summaries_already_built
                        ):
                            needs_summaries_here = True
                        input_specs.append(
                            _ShipInputSpec(
                                kind=aggregation_kind,
                                slot=aggregation_slot,
                                fallback=fallback,
                            )
                        )
                        continue

                    ship_slot = ship_node_slots.get(key)
                    if ship_slot is not None:
                        input_specs.append(
                            _ShipInputSpec(
                                kind=_InputKind.SCALAR,
                                slot=ship_slot,
                                fallback=fallback,
                            )
                        )
                        continue

                    context_slot = ship_context_key_to_slot.get(key)
                    if context_slot is not None:
                        input_specs.append(
                            _ShipInputSpec(
                                kind=_InputKind.SCALAR,
                                slot=context_slot,
                                fallback=fallback,
                            )
                        )
                        continue

                    opponent_slot = opponent_key_to_slot.get(key)
                    if opponent_slot is not None:
                        input_specs.append(
                            _ShipInputSpec(
                                kind=_InputKind.SCALAR,
                                slot=opponent_slot,
                                fallback=fallback,
                            )
                        )
                        if not summaries_already_built:
                            needs_summaries_here = True
                        continue

                    summary_slot = summary_key_to_slot.get(key)
                    if summary_slot is not None:
                        input_specs.append(
                            _ShipInputSpec(
                                kind=_InputKind.SCALAR,
                                slot=summary_slot,
                                fallback=fallback,
                            )
                        )
                        if not summaries_already_built:
                            needs_summaries_here = True
                        continue

                    raise KeyError(
                        f"Ship node '{node.name}' requested unsupported "
                        + f"input key '{key}' for scope='ship'."
                    )

                if needs_summaries_here:
                    summaries_already_built = True

                slot = ship_node_slots[node.name]
                ship_compiled = _CompiledShipNode(
                    node=node,
                    infer=engine.infer,
                    fallback_default=fallback,
                    slot=slot,
                    input_specs=tuple(input_specs),
                    needs_summaries_before=needs_summaries_here,
                )
                steps.append(_ShipStep(ship_node=ship_compiled))

        self._steps = tuple(steps)
        self._max_per_asteroid_inputs = max_inputs
        self._per_asteroid_slot_name_pairs = tuple(
            enumerate(per_asteroid_slot_names)
        )
        self._ship_slot_name_pairs = tuple(enumerate(ship_slot_names))
        self._ship_role_slots = tuple(ship_role_to_slot.items())
        self._summary_slot_base = summary_base_slot
        self._context_slot_base = context_base_slot
        self._opponent_slot_base = opponent_base_slot
        self._needed_feature_keys = tuple(needed_feature_keys)
        self._does_need_final_summaries = not summaries_already_built
        self._has_threat_role_node = has_threat_role_node
        self._has_target_role_node = has_target_role_node

        self._ship_input_buffers = ship_input_buffers
        self._threat_buffer = _EMPTY_F64
        self._target_buffer = _EMPTY_F64
        self._batch_buffer = None

        self._per_asteroid_slot_arrays = [None] * len(per_asteroid_slot_names)
        self._scalar_slot_values = [0.0] * total_scalar_slots
        self._per_asteroid_outputs = {
            name: _EMPTY_F64 for name in per_asteroid_slot_names
        }
        self._ship_outputs = dict.fromkeys(ship_slot_names, 0.0)
        self._role_ship_outputs = (  # type: ignore[bad-assignment]
            dict.fromkeys(ship_role_to_slot, 0.0)
        )

    @property
    def settings(self) -> KesslerGameSettings:
        return self._settings

    def execute(self, sa: SituationalAwareness) -> DagExecutionResult:
        """Evaluates all DAG nodes in topological order against `sa`."""
        targeting_engine = self._targeting_engine
        kinematics = targeting_engine.compute_kinematics(sa)
        ship_context = targeting_engine.build_ship_context(sa)

        scalar_slots = self._scalar_slot_values
        context_base = self._context_slot_base
        scalar_slots[context_base] = ship_context.ship_speed_norm
        scalar_slots[context_base + 1] = ship_context.ship_turn_rate_norm
        scalar_slots[context_base + 2] = ship_context.ammo_ratio_norm
        scalar_slots[context_base + 3] = ship_context.asteroid_count_norm

        asteroid_count = sa.asteroid_count
        needed_keys = self._needed_feature_keys
        feature_arrays: list[npt.NDArray[np.float64]] | None = None
        if asteroid_count > 0 and needed_keys:
            full_feature_map = targeting_engine.build_feature_map(
                sa,
                kinematics,
            )
            feature_arrays = [full_feature_map[key] for key in needed_keys]

        threat_scores, target_scores, batch_buffer = (
            self._ensure_asteroid_buffers(asteroid_count)
        )

        per_asteroid_slot_arrays = self._per_asteroid_slot_arrays
        ship_input_buffers = self._ship_input_buffers
        ensure_summaries = self._ensure_summaries_populated

        threat_summary: PrimaryThreatSummary | None = None
        target_summary: PrimaryTargetSummary | None = None
        opponent_summary: OpponentSummary | None = None
        threat_index = -1
        target_index = -1

        for step in self._steps:
            if isinstance(step, _AsteroidStep):
                asteroid_node = step.asteroid_node

                if (
                    asteroid_node.needs_summaries_before
                    and threat_summary is None
                ):
                    (
                        threat_summary,
                        target_summary,
                        opponent_summary,
                    ) = ensure_summaries(
                        sa,
                        kinematics,
                        threat_scores,
                        target_scores,
                        ship_context,
                        scalar_slots,
                        asteroid_count,
                    )
                    threat_index = threat_summary.threat_index
                    target_index = target_summary.target_index

                slot = asteroid_node.slot
                if asteroid_count == 0:
                    per_asteroid_slot_arrays[slot] = _EMPTY_F64
                    continue

                assert batch_buffer is not None
                batch_view = batch_buffer[:, : asteroid_node.input_count]

                for (
                    column_index,
                    feature_index,
                ) in asteroid_node.feature_sources:
                    assert feature_arrays is not None
                    batch_view[:, column_index] = feature_arrays[feature_index]

                for column_index, node_slot in asteroid_node.node_sources:
                    node_array = per_asteroid_slot_arrays[node_slot]
                    assert node_array is not None
                    batch_view[:, column_index] = node_array

                for column_index, scalar_slot in asteroid_node.scalar_sources:
                    batch_view[:, column_index] = scalar_slots[scalar_slot]

                scores = asteroid_node.infer_batch(
                    batch_view,
                    asteroid_node.fallback_default,
                )
                per_asteroid_slot_arrays[slot] = scores

                role = asteroid_node.role
                if role == "threat":
                    threat_scores = scores
                elif role == "target":
                    target_scores = scores
            else:
                ship_node = step.ship_node

                if ship_node.needs_summaries_before and threat_summary is None:
                    (
                        threat_summary,
                        target_summary,
                        opponent_summary,
                    ) = ensure_summaries(
                        sa,
                        kinematics,
                        threat_scores,
                        target_scores,
                        ship_context,
                        scalar_slots,
                        asteroid_count,
                    )
                    threat_index = threat_summary.threat_index
                    target_index = target_summary.target_index

                input_vector = ship_input_buffers[ship_node.slot]

                for index, spec in enumerate(ship_node.input_specs):
                    kind = spec.kind
                    if kind == _InputKind.SCALAR:
                        input_vector[index] = scalar_slots[spec.slot]
                        continue

                    if asteroid_count == 0:
                        input_vector[index] = spec.fallback
                        continue

                    array = per_asteroid_slot_arrays[spec.slot]
                    if array is None or array.size == 0:
                        input_vector[index] = spec.fallback
                        continue

                    if kind == _InputKind.MAX:
                        input_vector[index] = array.max().item()  # pyright: ignore[reportAny]
                    elif kind == _InputKind.MEAN:
                        input_vector[index] = array.mean().item()  # pyright: ignore[reportAny]
                    elif kind == _InputKind.TARGET:
                        if 0 <= target_index < array.size:
                            input_vector[index] = array.item(target_index)
                        else:
                            input_vector[index] = spec.fallback
                    elif kind == _InputKind.THREAT:
                        if 0 <= threat_index < array.size:
                            input_vector[index] = array.item(threat_index)
                        else:
                            input_vector[index] = spec.fallback

                scalar_slots[ship_node.slot] = ship_node.infer(
                    input_vector,
                    ship_node.fallback_default,
                )

        if threat_summary is None and self._does_need_final_summaries:
            threat_summary, target_summary, opponent_summary = (
                ensure_summaries(
                    sa,
                    kinematics,
                    threat_scores,
                    target_scores,
                    ship_context,
                    scalar_slots,
                    asteroid_count,
                )
            )

        assert threat_summary is not None
        assert target_summary is not None
        assert opponent_summary is not None

        per_asteroid_outputs = self._per_asteroid_outputs
        for slot_index, name in self._per_asteroid_slot_name_pairs:
            array = per_asteroid_slot_arrays[slot_index]
            per_asteroid_outputs[name] = (
                array if array is not None else _EMPTY_F64
            )

        ship_outputs = self._ship_outputs
        for slot_index, name in self._ship_slot_name_pairs:
            ship_outputs[name] = scalar_slots[slot_index]

        role_outputs = self._role_ship_outputs
        for role, role_slot in self._ship_role_slots:
            role_outputs[role] = scalar_slots[role_slot]

        return DagExecutionResult(
            ship_outputs=ship_outputs,
            role_ship_outputs=role_outputs,
            per_asteroid_outputs=per_asteroid_outputs,
            kinematics=kinematics,
            threat_summary=threat_summary,
            target_summary=target_summary,
            opponent_summary=opponent_summary,
        )

    def _ensure_summaries_populated(
        self,
        sa: SituationalAwareness,
        kinematics: AsteroidKinematicsBatch,
        threat_scores: npt.NDArray[np.float64],
        target_scores: npt.NDArray[np.float64],
        ship_context: ShipContextSnapshot,
        scalar_slots: list[float],
        asteroid_count: int,
    ) -> tuple[PrimaryThreatSummary, PrimaryTargetSummary, OpponentSummary]:
        if asteroid_count > 0:
            if not self._has_threat_role_node:
                threat_scores.fill(0.0)
            if not self._has_target_role_node:
                target_scores.fill(0.0)
        threat_summary, target_summary, opponent_summary, ship_features = (
            self._targeting_engine.summarize(
                sa=sa,
                kinematics=kinematics,
                threat_scores=threat_scores,
                target_scores=target_scores,
                ship_context=ship_context,
            )
        )
        base = self._summary_slot_base
        scalar_slots[base] = threat_summary.max_threat
        scalar_slots[base + 1] = threat_summary.field_threat_norm
        scalar_slots[base + 2] = threat_summary.threat_bearing_signed
        scalar_slots[base + 3] = threat_summary.threat_danger_time_norm
        scalar_slots[base + 4] = threat_summary.threat_evade_turn_signed
        scalar_slots[base + 5] = target_summary.best_target_score
        scalar_slots[base + 6] = target_summary.target_aim_error_norm
        scalar_slots[base + 7] = ship_features["target_aim_error_signed"]
        scalar_slots[base + 8] = target_summary.target_aim_align_unit
        scalar_slots[base + 9] = target_summary.target_lead_error_signed
        scalar_slots[base + 10] = target_summary.target_range_norm
        scalar_slots[base + 11] = (
            target_summary.target_in_bounds_intercept_feasibility_norm
        )

        opponent_base = self._opponent_slot_base
        scalar_slots[opponent_base] = opponent_summary.opponent_threat_norm
        scalar_slots[opponent_base + 1] = (
            opponent_summary.opponent_bearing_signed
        )
        scalar_slots[opponent_base + 2] = (
            opponent_summary.opponent_evade_turn_signed
        )
        scalar_slots[opponent_base + 3] = (
            opponent_summary.opponent_mine_hazard_norm
        )
        return threat_summary, target_summary, opponent_summary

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

        max_inputs = self._max_per_asteroid_inputs
        current_batch = self._batch_buffer
        if max_inputs <= 0:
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
