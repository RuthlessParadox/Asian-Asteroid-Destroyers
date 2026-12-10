from typing import Literal, NamedTuple, Protocol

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
        activation_gate: Continuous value in [0.0, 1.0]. If > 0.5, rule is active.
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
