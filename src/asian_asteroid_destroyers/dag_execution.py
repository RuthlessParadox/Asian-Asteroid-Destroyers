from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from asian_asteroid_destroyers.chromosomes import compile_subsystem
from asian_asteroid_destroyers.game_settings import DEFAULT_GAME_SETTINGS
from asian_asteroid_destroyers.targeting import (
    build_per_asteroid_feature_map,
    build_ship_context_snapshot,
    compute_asteroid_kinematics,
    summarize_threat_and_target,
)

if TYPE_CHECKING:
    import numpy.typing as npt

    from asian_asteroid_destroyers.chromosomes import (
        ControllerChromosome,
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

__all__ = ["CompiledDagNode", "DagExecutionResult", "FuzzyDagExecutor"]


class CompiledDagNode(NamedTuple):
    """Compiled runtime representation of a single node in the fuzzy DAG."""

    node: SubsystemNode
    engine: TSKInferenceEngine


class DagExecutionResult(NamedTuple):
    """Outputs produced by evaluating the fuzzy DAG for a single simulation tick."""

    ship_outputs: dict[str, float]
    per_asteroid_outputs: dict[str, npt.NDArray[np.float64]]
    kinematics: AsteroidKinematicsBatch
    threat_summary: PrimaryThreatSummary
    target_summary: PrimaryTargetSummary


class FuzzyDagExecutor:
    """Compiles and executes a topologically ordered `ControllerChromosome` DAG."""

    __slots__: tuple[str, ...] = (
        "_nodes",
        "_settings",
        "_max_per_asteroid_inputs",
    )
    _nodes: Final[tuple[CompiledDagNode, ...]]
    _settings: Final[KesslerGameSettings]
    _max_per_asteroid_inputs: Final[int]

    def __init__(
        self,
        chromosome: ControllerChromosome,
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    ) -> None:
        self._settings = settings
        compiled_nodes = tuple(
            CompiledDagNode(
                node=node,
                engine=compile_subsystem(node.subsystem),
            )
            for node in chromosome.nodes
        )
        self._nodes = compiled_nodes
        max_inputs = 0
        for compiled in compiled_nodes:
            if compiled.node.scope == "per_asteroid":
                count = len(compiled.node.input_keys)
                if count > max_inputs:
                    max_inputs = count
        self._max_per_asteroid_inputs = max_inputs

    @property
    def settings(self) -> KesslerGameSettings:
        return self._settings

    def _build_summaries(
        self,
        sa: SituationalAwareness,
        kinematics: AsteroidKinematicsBatch,
        threat_scores: npt.NDArray[np.float64],
        target_scores: npt.NDArray[np.float64],
        ship_context: ShipContextSnapshot,
    ) -> tuple[PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]]:
        return summarize_threat_and_target(
            sa=sa,
            kinematics=kinematics,
            threat_scores=threat_scores,
            target_scores=target_scores,
            ship_context=ship_context,
            settings=self._settings,
        )

    def execute(self, sa: SituationalAwareness) -> DagExecutionResult:
        """Evaluates all DAG nodes in topological order against `sa`."""
        settings = self._settings
        kinematics = compute_asteroid_kinematics(sa, settings=settings)
        ship_context = build_ship_context_snapshot(sa, settings=settings)
        per_asteroid_map = build_per_asteroid_feature_map(
            sa,
            kinematics,
            settings=settings,
        )

        per_asteroid_outputs: dict[str, npt.NDArray[np.float64]] = {}
        ship_outputs: dict[str, float] = {}
        broadcast_cache: dict[str, npt.NDArray[np.float64]] = {}

        asteroid_count = sa.asteroid_sizes.size
        threat_scores = np.zeros(asteroid_count, dtype=np.float64)
        target_scores = np.zeros(asteroid_count, dtype=np.float64)

        batch_buffer = (
            np.empty(
                (asteroid_count, self._max_per_asteroid_inputs),
                dtype=np.float64,
            )
            if asteroid_count > 0 and self._max_per_asteroid_inputs > 0
            else None
        )

        summaries: (
            tuple[PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]]
            | None
        ) = None

        for compiled in self._nodes:
            node = compiled.node
            engine = compiled.engine
            node_name = node.name
            input_keys = node.input_keys

            if node.scope == "per_asteroid":
                if asteroid_count == 0:
                    empty = np.empty(0, dtype=np.float64)
                    per_asteroid_outputs[node_name] = empty
                    per_asteroid_map[node_name] = empty
                    continue

                assert batch_buffer is not None
                input_count = len(input_keys)
                batch_view = batch_buffer[:, :input_count]

                for column_index, key in enumerate(input_keys):
                    column_array = per_asteroid_map.get(key)
                    if column_array is None:
                        column_array = broadcast_cache.get(key)
                    if column_array is None:
                        ship_value = ship_outputs.get(key)
                        if ship_value is None:
                            if summaries is None:
                                summaries = self._build_summaries(
                                    sa,
                                    kinematics,
                                    threat_scores,
                                    target_scores,
                                    ship_context,
                                )
                            assert summaries is not None
                            ship_value = summaries[2].get(key)
                            if ship_value is None:
                                raise KeyError(
                                    f"Per-asteroid node '{node_name}' "
                                    + f"requested unknown input key '{key}'."
                                )
                        column_array = np.full(
                            asteroid_count,
                            ship_value,
                            dtype=np.float64,
                        )
                        broadcast_cache[key] = column_array
                    batch_view[:, column_index] = column_array

                scores = engine.infer_batch(
                    batch_view,
                    fallback_default=node.fallback_default,
                )
                per_asteroid_outputs[node_name] = scores
                per_asteroid_map[node_name] = scores

                if node.role == "threat":
                    threat_scores = scores
                elif node.role == "target":
                    target_scores = scores

            else:
                if summaries is None:
                    summaries = self._build_summaries(
                        sa,
                        kinematics,
                        threat_scores,
                        target_scores,
                        ship_context,
                    )
                assert summaries is not None
                active_ship_features = summaries[2]

                input_vector: list[float] = []
                for key in input_keys:
                    if key in ship_outputs:
                        input_vector.append(ship_outputs[key])
                    elif key in active_ship_features:
                        input_vector.append(active_ship_features[key])
                    else:
                        raise KeyError(
                            f"Ship node '{node_name}' requested unknown "
                            + f"input key '{key}'."
                        )

                scalar_out = engine.infer(
                    input_vector,
                    fallback_default=node.fallback_default,
                )
                ship_outputs[node_name] = scalar_out
                active_ship_features[node_name] = scalar_out
                broadcast_cache.pop(node_name, None)

        if summaries is None:
            summaries = self._build_summaries(
                sa,
                kinematics,
                threat_scores,
                target_scores,
                ship_context,
            )

        assert summaries is not None

        return DagExecutionResult(
            ship_outputs=ship_outputs,
            per_asteroid_outputs=per_asteroid_outputs,
            kinematics=kinematics,
            threat_summary=summaries[0],
            target_summary=summaries[1],
        )
