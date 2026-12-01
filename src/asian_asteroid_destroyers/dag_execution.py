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
        broadcast_cache: dict[str, npt.NDArray[np.float64]] = {}

        asteroid_count = sa.asteroid_sizes.size
        threat_scores = np.zeros(int(sa.asteroid_sizes.size), dtype=np.float64)
        target_scores = np.zeros(int(sa.asteroid_sizes.size), dtype=np.float64)

        threat_summary: PrimaryThreatSummary | None = None
        target_summary: PrimaryTargetSummary | None = None
        ship_features: dict[str, float] | None = None

        def ensure_summaries() -> tuple[
            PrimaryThreatSummary, PrimaryTargetSummary, dict[str, float]
        ]:
            nonlocal threat_summary, target_summary, ship_features
            if (
                threat_summary is None
                or target_summary is None
                or ship_features is None
            ):
                computed_threat, computed_target, computed_features = (
                    summarize_threat_and_target(
                        sa=sa,
                        kinematics=kinematics,
                        threat_scores=threat_scores,
                        target_scores=target_scores,
                        ship_context=ship_context,
                        settings=self._settings,
                    )
                )
                threat_summary = computed_threat
                target_summary = computed_target
                ship_features = computed_features
            assert threat_summary is not None
            assert target_summary is not None
            assert ship_features is not None
            return threat_summary, target_summary, ship_features

        for compiled in self._nodes:
            node = compiled.node
            engine = compiled.engine

            if node.scope == "per_asteroid":
                if asteroid_count == 0:
                    empty = np.empty(0, dtype=np.float64)
                    per_asteroid_outputs[node.name] = empty
                    per_asteroid_map[node.name] = empty
                    continue

                columns: list[npt.NDArray[np.float64]] = []
                for key in node.input_keys:
                    if key in per_asteroid_map:
                        columns.append(per_asteroid_map[key])
                    elif key in broadcast_cache:
                        columns.append(broadcast_cache[key])
                    elif key in ship_outputs:
                        array = np.full(
                            asteroid_count,
                            ship_outputs[key],
                            dtype=np.float64,
                        )
                        broadcast_cache[key] = array
                        columns.append(array)
                    else:
                        _, _, active_ship_features = ensure_summaries()
                        if key in active_ship_features:
                            array = np.full(
                                asteroid_count,
                                active_ship_features[key],
                                dtype=np.float64,
                            )
                            broadcast_cache[key] = array
                            columns.append(array)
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
                _, _, active_ship_features = ensure_summaries()

                input_vector: list[float] = []
                for key in node.input_keys:
                    if key in ship_outputs:
                        input_vector.append(ship_outputs[key])
                    elif key in active_ship_features:
                        input_vector.append(active_ship_features[key])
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
                active_ship_features[node.name] = scalar_out
                broadcast_cache.pop(node.name, None)

        final_threat, final_target, _ = ensure_summaries()

        return DagExecutionResult(
            ship_outputs=ship_outputs,
            per_asteroid_outputs=per_asteroid_outputs,
            kinematics=kinematics,
            threat_summary=final_threat,
            target_summary=final_target,
        )
