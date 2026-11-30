from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from asian_asteroid_destroyers.chromosomes import (
    compile_subsystem,
    validate_dag_topology,
)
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

    __slots__: tuple[str, ...] = ("_nodes", "_settings")
    _nodes: Final[tuple[CompiledDagNode, ...]]
    _settings: Final[KesslerGameSettings]

    def __init__(
        self,
        chromosome: ControllerChromosome,
        settings: KesslerGameSettings = DEFAULT_GAME_SETTINGS,
    ) -> None:
        validate_dag_topology(chromosome)
        self._settings = settings
        self._nodes = tuple(
            CompiledDagNode(
                node=node,
                engine=compile_subsystem(node.subsystem),
            )
            for node in chromosome.nodes
        )

    @property
    def settings(self) -> KesslerGameSettings:
        return self._settings

    def execute(self, sa: SituationalAwareness) -> DagExecutionResult:
        """Evaluates all DAG nodes in topological order against `sa`."""
        kinematics = compute_asteroid_kinematics(sa, settings=self._settings)
        ship_context = build_ship_context_snapshot(sa, settings=self._settings)
        per_asteroid_map = build_per_asteroid_feature_map(
            sa,
            kinematics,
            settings=self._settings,
        )

        per_asteroid_outputs: dict[str, npt.NDArray[np.float64]] = {}
        ship_outputs: dict[str, float] = {}

        threat_scores = np.zeros(int(sa.asteroid_sizes.size), dtype=np.float64)
        target_scores = np.zeros(int(sa.asteroid_sizes.size), dtype=np.float64)

        threat_summary, target_summary, ship_features = (
            summarize_threat_and_target(
                sa=sa,
                kinematics=kinematics,
                threat_scores=threat_scores,
                target_scores=target_scores,
                ship_context=ship_context,
                settings=self._settings,
            )
        )

        summaries_refreshed = False

        for compiled in self._nodes:
            node = compiled.node
            engine = compiled.engine

            if node.scope == "per_asteroid":
                asteroid_count = int(sa.asteroid_sizes.size)
                if asteroid_count == 0:
                    empty = np.empty(0, dtype=np.float64)
                    per_asteroid_outputs[node.name] = empty
                    per_asteroid_map[node.name] = empty
                    continue

                columns: list[npt.NDArray[np.float64]] = []
                for key in node.input_keys:
                    if key in per_asteroid_map:
                        columns.append(per_asteroid_map[key])
                    elif key in ship_outputs:
                        columns.append(
                            np.full(
                                asteroid_count,
                                ship_outputs[key],
                                dtype=np.float64,
                            )
                        )
                    elif key in ship_features:
                        columns.append(
                            np.full(
                                asteroid_count,
                                ship_features[key],
                                dtype=np.float64,
                            )
                        )
                    else:
                        raise KeyError(
                            f"Per-asteroid node '{node.name}' requested "
                            + f"unknown input key '{key}'."
                        )

                batch_inputs = np.column_stack(columns)
                scores = engine.infer_batch(
                    batch_inputs,
                    fallback_default=node.fallback_default,
                )
                per_asteroid_outputs[node.name] = scores
                per_asteroid_map[node.name] = scores

                if node.name == "asteroid_threat":
                    threat_scores = scores
                elif node.name == "asteroid_target":
                    target_scores = scores

            else:
                if not summaries_refreshed:
                    threat_summary, target_summary, ship_features = (
                        summarize_threat_and_target(
                            sa=sa,
                            kinematics=kinematics,
                            threat_scores=threat_scores,
                            target_scores=target_scores,
                            ship_context=ship_context,
                            settings=self._settings,
                        )
                    )
                    summaries_refreshed = True

                input_vector: list[float] = []
                for key in node.input_keys:
                    if key in ship_outputs:
                        input_vector.append(ship_outputs[key])
                    elif key in ship_features:
                        input_vector.append(ship_features[key])
                    else:
                        raise KeyError(
                            f"Ship node '{node.name}' requested unknown "
                            f"input key '{key}'."
                        )

                scalar_out = engine.infer(
                    input_vector,
                    fallback_default=node.fallback_default,
                )
                ship_outputs[node.name] = scalar_out
                ship_features[node.name] = scalar_out

        if not summaries_refreshed:
            threat_summary, target_summary, _ = summarize_threat_and_target(
                sa=sa,
                kinematics=kinematics,
                threat_scores=threat_scores,
                target_scores=target_scores,
                ship_context=ship_context,
                settings=self._settings,
            )

        return DagExecutionResult(
            ship_outputs=ship_outputs,
            per_asteroid_outputs=per_asteroid_outputs,
            kinematics=kinematics,
            threat_summary=threat_summary,
            target_summary=target_summary,
        )
