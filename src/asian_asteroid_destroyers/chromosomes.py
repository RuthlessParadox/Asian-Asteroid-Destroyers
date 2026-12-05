from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

import numpy as np

from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

__all__ = [
    "FlatGenome",
    "NodeScope",
    "NodeRole",
    "MFParam",
    "MFParamTriangular",
    "MFParamTrapezoidal",
    "RuleGene",
    "SubsystemChromosome",
    "SubsystemNode",
    "ControllerChromosome",
    "validate_dag_topology",
    "compile_subsystem",
    "flatten_chromosome",
    "hydrate_chromosome_blueprint",
    "create_geometry_repair_maps",
    "create_gate_indices",
    "clamp_gate_array_in_place",
    "clamp_gate_genes",
    "repair_geometry_array_in_place",
    "repair_geometry_invariants",
    "clamp_genome_values_in_place",
    "get_default_controller_template",
]

FlatGenome = list[float]
NodeScope = Literal["per_asteroid", "ship"]
NodeRole = Literal["threat", "target"]


class MFParam(Protocol):
    """Structural contract for evolvable membership function parameter genes."""

    @property
    def gene_count(self) -> int: ...


class MFParamTriangular(NamedTuple):
    """Human-readable parameter gene configuration for a Triangular MF."""

    left: float
    center: float
    right: float

    @property
    def gene_count(self) -> int:
        return 3


class MFParamTrapezoidal(NamedTuple):
    """Human-readable parameter gene configuration for a Trapezoidal MF."""

    left_base: float
    left_peak: float
    right_peak: float
    right_base: float

    @property
    def gene_count(self) -> int:
        return 4


class RuleGene(NamedTuple):
    """Encapsulates a variable-arity TSK rule structure with an activation gate.

    Attributes:
        antecedents: List of tuples mapping (input_matrix_index, mf_index).
        consequent_coefficients: Linear scale weights matching subsystem inputs.
        consequent_offset: Intercept/bias value for the TSK equation.
        activation_gate: Continuous value ∈ [0.0, 1.0]. If > 0.5, rule is active.
    """

    antecedents: list[tuple[int, int]]
    consequent_coefficients: list[float]
    consequent_offset: float
    activation_gate: float


class SubsystemChromosome(NamedTuple):
    """Evolvable chromosome blueprint block for a single TSK inference system."""

    inputs_count: int
    membership_function_pool: list[MFParam]
    rules: list[RuleGene]


class SubsystemNode(NamedTuple):
    """Declarative node within the controller's topologically ordered fuzzy DAG."""

    name: str
    scope: NodeScope
    input_keys: tuple[str, ...]
    subsystem: SubsystemChromosome
    fallback_default: float = 0.0
    role: NodeRole | None = None


class ControllerChromosome(NamedTuple):
    """Topologically ordered DAG of fuzzy subsystems forming the controller."""

    nodes: tuple[SubsystemNode, ...]


def validate_dag_topology(chromosome: ControllerChromosome) -> None:
    """Validates node uniqueness, rule dimensions, and acyclic ordering.

    Nodes are evaluated sequentially in `chromosome.nodes` order. A node may
    depend on external/aggregated context keys or on outputs produced by
    *earlier* nodes in `chromosome.nodes`.
    """
    seen_nodes: set[str] = set()
    seen_roles: set[NodeRole] = set()

    for node in chromosome.nodes:
        if not node.name:
            raise ValueError("SubsystemNode.name must be a non-empty string.")
        if node.name in seen_nodes:
            raise ValueError(f"Duplicate SubsystemNode name '{node.name}'.")

        role = node.role
        if role is not None:
            if role in seen_roles:
                raise ValueError(
                    f"Duplicate SubsystemNode role '{role}' on node "
                    + f"'{node.name}'."
                )
            if role in ("threat", "target") and node.scope != "per_asteroid":
                raise ValueError(
                    f"Node '{node.name}' with role '{role}' must have "
                    + f"scope='per_asteroid', got scope='{node.scope}'."
                )

        subsystem = node.subsystem
        if subsystem.inputs_count <= 0:
            raise ValueError(
                f"Node '{node.name}' must have inputs_count > 0, "
                + f"got {subsystem.inputs_count}."
            )
        if len(node.input_keys) != subsystem.inputs_count:
            raise ValueError(
                f"Node '{node.name}' has {len(node.input_keys)} input_keys "
                + f"but subsystem.inputs_count is {subsystem.inputs_count}."
            )
        if not subsystem.rules:
            raise ValueError(
                f"Node '{node.name}' must define at least one RuleGene."
            )

        pool_size = len(subsystem.membership_function_pool)
        for rule_index, rule in enumerate(subsystem.rules):
            if len(rule.consequent_coefficients) != subsystem.inputs_count:
                raise ValueError(
                    f"Node '{node.name}' rule {rule_index} has "
                    + f"{len(rule.consequent_coefficients)} "
                    + "consequent_coefficients but expected "
                    + f"{subsystem.inputs_count}."
                )
            for input_index, membership_function_index in rule.antecedents:
                if not (0 <= input_index < subsystem.inputs_count):
                    raise ValueError(
                        f"Node '{node.name}' rule {rule_index} references "
                        + f"out-of-range input_index {input_index} for "
                        + f"inputs_count={subsystem.inputs_count}."
                    )
                if not (0 <= membership_function_index < pool_size):
                    raise ValueError(
                        f"Node '{node.name}' rule {rule_index} references "
                        + f"out-of-range mf_index {membership_function_index} "
                        + f"for pool_size={pool_size}."
                    )

        seen_nodes.add(node.name)
        if role is not None:
            seen_roles.add(role)


def compile_subsystem(blueprint: SubsystemChromosome) -> TSKInferenceEngine:
    """Compiles a `SubsystemChromosome` into a vectorized `TSKInferenceEngine`."""
    pool = blueprint.membership_function_pool
    pool_size = len(pool)

    membership_function_types = np.zeros(pool_size, dtype=np.int8)
    membership_function_params = np.zeros((pool_size, 4), dtype=np.float64)

    for index, param in enumerate(pool):
        if isinstance(param, MFParamTriangular):
            membership_function_types[index] = 0
            membership_function_params[index, 0:3] = [
                param.left,
                param.center,
                param.right,
            ]
        elif isinstance(param, MFParamTrapezoidal):
            membership_function_types[index] = 1
            membership_function_params[index, :] = [
                param.left_base,
                param.left_peak,
                param.right_peak,
                param.right_base,
            ]
        else:
            raise ValueError("unknown membership function type")

    rules_count = len(blueprint.rules)
    inputs_count = blueprint.inputs_count

    antecedent_map = np.zeros((rules_count, inputs_count), dtype=np.intp)
    antecedent_active = np.zeros((rules_count, inputs_count), dtype=bool)
    coefficients = np.zeros((rules_count, inputs_count), dtype=np.float64)
    offsets = np.zeros(rules_count, dtype=np.float64)
    activation_masks = np.zeros(rules_count, dtype=np.float64)

    for rule_index, rule in enumerate(blueprint.rules):
        for input_index, membership_function_index in rule.antecedents:
            antecedent_map[rule_index, input_index] = membership_function_index
            antecedent_active[rule_index, input_index] = True

        for input_index, coefficient in enumerate(
            rule.consequent_coefficients
        ):
            coefficients[rule_index, input_index] = coefficient

        offsets[rule_index] = rule.consequent_offset
        activation_masks[rule_index] = (
            1.0 if rule.activation_gate > 0.5 else 0.0
        )

    return TSKInferenceEngine(
        rules_count=rules_count,
        inputs_count=inputs_count,
        antecedent_map=antecedent_map,
        membership_function_types=membership_function_types,
        membership_function_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
        antecedent_active=antecedent_active,
    )


def _flatten_subsystem(
    blueprint: SubsystemChromosome,
    target: FlatGenome,
) -> None:
    for param in blueprint.membership_function_pool:
        if isinstance(param, MFParamTriangular):
            target.extend([param.left, param.center, param.right])
        elif isinstance(param, MFParamTrapezoidal):
            target.extend(
                [
                    param.left_base,
                    param.left_peak,
                    param.right_peak,
                    param.right_base,
                ],
            )
        else:
            raise ValueError("unknown membership function type")

    for rule in blueprint.rules:
        target.extend(rule.consequent_coefficients)
        target.append(rule.consequent_offset)
        target.append(rule.activation_gate)


def flatten_chromosome(chromosome: ControllerChromosome) -> FlatGenome:
    """Flattens all DAG subsystem blueprints into a single float genome."""
    flat_genes: FlatGenome = []
    for node in chromosome.nodes:
        _flatten_subsystem(node.subsystem, flat_genes)
    return flat_genes


def _hydrate_subsystem(
    flat_genes: Sequence[float],
    start_index: int,
    template: SubsystemChromosome,
) -> tuple[SubsystemChromosome, int]:
    """Decodes a single subsystem chunk from a sequential float sequence."""
    index = start_index
    hydrated_membership_functions: list[MFParam] = []

    for membership_function_template in template.membership_function_pool:
        if isinstance(membership_function_template, MFParamTriangular):
            hydrated_membership_functions.append(
                MFParamTriangular(
                    left=flat_genes[index],
                    center=flat_genes[index + 1],
                    right=flat_genes[index + 2],
                )
            )
            index += 3
        elif isinstance(membership_function_template, MFParamTrapezoidal):
            hydrated_membership_functions.append(
                MFParamTrapezoidal(
                    left_base=flat_genes[index],
                    left_peak=flat_genes[index + 1],
                    right_peak=flat_genes[index + 2],
                    right_base=flat_genes[index + 3],
                )
            )
            index += 4
        else:
            raise ValueError("unknown membership function type")

    hydrated_rules: list[RuleGene] = []
    for rule_template in template.rules:
        coefficient_count = len(rule_template.consequent_coefficients)
        coefficients = [
            flat_genes[index + coefficient_index]
            for coefficient_index in range(coefficient_count)
        ]
        index += coefficient_count

        offset = flat_genes[index]
        index += 1

        gate = flat_genes[index]
        index += 1

        hydrated_rules.append(
            RuleGene(
                antecedents=rule_template.antecedents.copy(),
                consequent_coefficients=coefficients,
                consequent_offset=offset,
                activation_gate=gate,
            )
        )

    return (
        SubsystemChromosome(
            inputs_count=template.inputs_count,
            membership_function_pool=hydrated_membership_functions,
            rules=hydrated_rules,
        ),
        index,
    )


def hydrate_chromosome_blueprint(
    flat_genes: Sequence[float],
    template: ControllerChromosome,
) -> ControllerChromosome:
    """Hydrates a flat sequence of float genes into a `ControllerChromosome`."""
    hydrated_nodes: list[SubsystemNode] = []
    current_index = 0

    for node_template in template.nodes:
        hydrated_subsystem, current_index = _hydrate_subsystem(
            flat_genes,
            current_index,
            node_template.subsystem,
        )
        hydrated_nodes.append(
            SubsystemNode(
                name=node_template.name,
                scope=node_template.scope,
                input_keys=node_template.input_keys,
                subsystem=hydrated_subsystem,
                fallback_default=node_template.fallback_default,
                role=node_template.role,
            )
        )

    if current_index != len(flat_genes):
        raise ValueError(
            "Chromosome gene count mismatch. Expected index pointer to finish "
            + f"at array boundary {len(flat_genes)}, "
            + f"but terminated at {current_index}."
        )

    return ControllerChromosome(nodes=tuple(hydrated_nodes))


def create_geometry_repair_maps(
    template: ControllerChromosome,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Builds index arrays for triangular (3-point) and trapezoidal (4-point) MFs."""
    triangular_indices: list[list[int]] = []
    trapezoidal_indices: list[list[int]] = []

    current_index = 0
    for node in template.nodes:
        blueprint = node.subsystem
        for param in blueprint.membership_function_pool:
            param_length = param.gene_count
            if isinstance(param, MFParamTriangular):
                triangular_indices.append(
                    list(range(current_index, current_index + param_length))
                )
            elif isinstance(param, MFParamTrapezoidal):
                trapezoidal_indices.append(
                    list(range(current_index, current_index + param_length))
                )
            else:
                raise ValueError("unknown membership function type")
            current_index += param_length

        for rule in blueprint.rules:
            current_index += len(rule.consequent_coefficients) + 2

    triangular_array = (
        np.array(triangular_indices, dtype=np.intp)
        if triangular_indices
        else np.empty((0, 3), dtype=np.intp)
    )
    trapezoidal_array = (
        np.array(trapezoidal_indices, dtype=np.intp)
        if trapezoidal_indices
        else np.empty((0, 4), dtype=np.intp)
    )

    return triangular_array, trapezoidal_array


def create_gate_indices(
    template: ControllerChromosome,
) -> npt.NDArray[np.intp]:
    """Builds a 1D index array of `activation_gate` gene positions in a flat genome."""
    gate_indices: list[int] = []
    current_index = 0

    for node in template.nodes:
        blueprint = node.subsystem
        for param in blueprint.membership_function_pool:
            current_index += param.gene_count
        for rule in blueprint.rules:
            current_index += len(rule.consequent_coefficients) + 1
            gate_indices.append(current_index)
            current_index += 1

    return np.array(gate_indices, dtype=np.intp)


def clamp_gate_array_in_place(
    genes: npt.NDArray[np.float64],
    gate_indices: npt.NDArray[np.intp],
) -> None:
    """Clamps `activation_gate` entries in `genes` to `[0.0, 1.0]` in place."""
    if gate_indices.size > 0:
        genes[gate_indices] = np.clip(genes[gate_indices], 0.0, 1.0)


def clamp_gate_genes(
    flat_genes: Sequence[float],
    gate_indices: npt.NDArray[np.intp],
) -> FlatGenome:
    """Clamps `activation_gate` genes in a flat genome sequence to `[0.0, 1.0]`."""
    genes = np.array(flat_genes, dtype=np.float64)
    clamp_gate_array_in_place(genes, gate_indices)
    return genes.tolist()  # pyright: ignore[reportAny]


def repair_geometry_array_in_place(
    genes: npt.NDArray[np.float64],
    triangular_array: npt.NDArray[np.intp],
    trapezoidal_array: npt.NDArray[np.intp],
    min_width: float = 0.05,
) -> None:
    """Enforces non-decreasing MF vertex ordering on `genes` in place."""
    for repair_map in (triangular_array, trapezoidal_array):
        if repair_map.size > 0:
            for column in range(repair_map.shape[1] - 1):
                left_index = repair_map[:, column]
                right_index = repair_map[:, column + 1]
                genes[right_index] = np.maximum(
                    genes[right_index],
                    genes[left_index] + min_width,
                )


def repair_geometry_invariants(
    flat_genes: Sequence[float],
    triangular_array: npt.NDArray[np.intp],
    trapezoidal_array: npt.NDArray[np.intp],
    min_width: float = 0.05,
) -> FlatGenome:
    """Enforces non-decreasing ordering with a minimum spacing across MF vertices."""
    genes = np.array(flat_genes, dtype=np.float64)
    repair_geometry_array_in_place(
        genes,
        triangular_array,
        trapezoidal_array,
        min_width=min_width,
    )
    return genes.tolist()  # pyright: ignore[reportAny]


def clamp_genome_values_in_place(
    genes: npt.NDArray[np.float64],
    gate_indices: npt.NDArray[np.intp],
    triangular_array: npt.NDArray[np.intp],
    trapezoidal_array: npt.NDArray[np.intp],
    *,
    param_min: float = -1.5,
    param_max: float = 1.5,
    min_width: float = 0.05,
) -> None:
    """Clamps gene magnitudes, repairs MF vertex order, and clamps gates."""
    if genes.size > 0:
        _ = np.clip(genes, param_min, param_max, out=genes)
    repair_geometry_array_in_place(
        genes,
        triangular_array,
        trapezoidal_array,
        min_width=min_width,
    )
    clamp_gate_array_in_place(genes, gate_indices)


def get_default_controller_template() -> ControllerChromosome:
    """Builds a default DAG template with per-asteroid threat/target scoring
    feeding ship-level thrust, turn, threat-gate, fire, and mine nodes.
    """

    def make_unit_pool() -> list[MFParam]:
        return [
            MFParamTrapezoidal(0.0, 0.0, 0.2, 0.4),  # 0: Low
            MFParamTriangular(0.25, 0.5, 0.75),  # 1: Medium
            MFParamTrapezoidal(0.6, 0.8, 1.0, 1.0),  # 2: High
        ]

    def make_signed_pool() -> list[MFParam]:
        return [
            MFParamTrapezoidal(-1.0, -1.0, -0.25, 0.0),  # 0: Negative / Left
            MFParamTriangular(-0.15, 0.0, 0.15),  # 1: Near Zero / Center
            MFParamTrapezoidal(0.0, 0.25, 1.0, 1.0),  # 2: Positive / Right
        ]

    # 1. Per-asteroid threat score [0..1]
    # Inputs: [asteroid_danger_time_norm, asteroid_closing_speed_norm, asteroid_size_norm, asteroid_path_align_norm]
    threat_node = SubsystemNode(
        name="asteroid_threat",
        scope="per_asteroid",
        input_keys=(
            "asteroid_danger_time_norm",
            "asteroid_closing_speed_norm",
            "asteroid_size_norm",
            "asteroid_path_align_norm",
        ),
        fallback_default=0.0,
        role="threat",
        subsystem=SubsystemChromosome(
            inputs_count=4,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2), (1, 2)],
                    consequent_coefficients=[0.45, 0.4, 0.1, 0.15],
                    consequent_offset=0.25,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (3, 2)],
                    consequent_coefficients=[0.3, 0.25, 0.15, 0.25],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (2, 2)],
                    consequent_coefficients=[0.25, 0.2, 0.3, 0.1],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.1, 0.05, 0.05, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    # 2. Per-asteroid offensive target suitability [0..1]
    # Inputs: [asteroid_aim_error_norm, asteroid_range_norm, asteroid_size_norm, asteroid_threat]
    target_node = SubsystemNode(
        name="asteroid_target",
        scope="per_asteroid",
        input_keys=(
            "asteroid_aim_error_norm",
            "asteroid_range_norm",
            "asteroid_size_norm",
            "asteroid_threat",
        ),
        fallback_default=0.0,
        role="target",
        subsystem=SubsystemChromosome(
            inputs_count=4,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 0), (1, 1)],
                    consequent_coefficients=[-0.35, -0.2, 0.25, 0.2],
                    consequent_offset=0.65,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (1, 0)],
                    consequent_coefficients=[-0.25, -0.1, 0.2, 0.25],
                    consequent_offset=0.7,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(3, 2)],
                    consequent_coefficients=[-0.15, -0.15, 0.2, 0.45],
                    consequent_offset=0.35,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(1, 2)],
                    consequent_coefficients=[-0.2, -0.3, 0.2, 0.05],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    # 3. Ship-level threat gate [0..1]
    # Inputs: [max_threat, field_threat_norm, ship_speed_norm]
    threat_gate_node = SubsystemNode(
        name="threat_gate",
        scope="ship",
        input_keys=(
            "max_threat",
            "field_threat_norm",
            "ship_speed_norm",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2)],
                    consequent_coefficients=[0.65, 0.25, 0.0],
                    consequent_offset=0.35,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (1, 1)],
                    consequent_coefficients=[0.35, 0.35, 0.0],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(1, 2)],
                    consequent_coefficients=[0.25, 0.55, 0.0],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (1, 0)],
                    consequent_coefficients=[0.0, 0.0, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    # 4. Offensive & Defensive Thrust [-1..1]
    thrust_offensive_node = SubsystemNode(
        name="thrust_offensive",
        scope="ship",
        input_keys=(
            "target_aim_error_signed",
            "target_range_norm",
            "ship_speed_norm",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_signed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 1), (2, 0)],
                    consequent_coefficients=[0.0, 0.2, -0.35],
                    consequent_offset=0.75,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (2, 1)],
                    consequent_coefficients=[0.0, 0.15, -0.3],
                    consequent_offset=0.45,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(2, 2)],
                    consequent_coefficients=[0.0, 0.0, -0.5],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    thrust_defensive_node = SubsystemNode(
        name="thrust_defensive",
        scope="ship",
        input_keys=(
            "threat_bearing_signed",
            "threat_danger_time_norm",
            "threat_gate",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_signed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(2, 2)],
                    consequent_coefficients=[-0.2, 0.35, 0.4],
                    consequent_offset=0.45,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (2, 1)],
                    consequent_coefficients=[0.0, 0.3, 0.3],
                    consequent_offset=0.35,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(2, 0)],
                    consequent_coefficients=[0.0, 0.0, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    # 5. Offensive & Defensive Turn [-1..1]
    turn_offensive_node = SubsystemNode(
        name="turn_offensive",
        scope="ship",
        input_keys=(
            "target_lead_error_signed",
            "target_range_norm",
            "ship_turn_rate_norm",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_signed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2)],
                    consequent_coefficients=[0.85, 0.0, -0.25],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.85, 0.0, -0.25],
                    consequent_offset=-0.1,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1)],
                    consequent_coefficients=[0.5, 0.0, -0.3],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    turn_defensive_node = SubsystemNode(
        name="turn_defensive",
        scope="ship",
        input_keys=(
            "threat_bearing_signed",
            "threat_danger_time_norm",
            "ship_turn_rate_norm",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_signed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2)],
                    consequent_coefficients=[-0.85, 0.0, -0.25],
                    consequent_offset=-0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[-0.85, 0.0, -0.25],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1)],
                    consequent_coefficients=[-0.7, 0.0, -0.25],
                    consequent_offset=0.25,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    # 6. Fire & Mine Desirability [0..1]
    fire_node = SubsystemNode(
        name="fire_desirability",
        scope="ship",
        input_keys=(
            "best_target_score",
            "target_aim_align_unit",
            "ammo_ratio_norm",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 1), (1, 2)],
                    consequent_coefficients=[0.4, 0.45, 0.1],
                    consequent_offset=0.25,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 2), (1, 1)],
                    consequent_coefficients=[0.45, 0.35, 0.1],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.1, 0.1, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    mine_node = SubsystemNode(
        name="mine_desirability",
        scope="ship",
        input_keys=(
            "max_threat",
            "field_threat_norm",
            "threat_gate",
        ),
        fallback_default=0.0,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2), (1, 1)],
                    consequent_coefficients=[0.45, 0.35, 0.2],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(1, 2)],
                    consequent_coefficients=[0.2, 0.5, 0.25],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (1, 0)],
                    consequent_coefficients=[0.0, 0.0, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    chromosome = ControllerChromosome(
        nodes=(
            threat_node,
            target_node,
            threat_gate_node,
            thrust_offensive_node,
            thrust_defensive_node,
            turn_offensive_node,
            turn_defensive_node,
            fire_node,
            mine_node,
        )
    )
    validate_dag_topology(chromosome)
    return chromosome
