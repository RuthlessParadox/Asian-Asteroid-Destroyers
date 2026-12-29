from typing import Literal, NamedTuple, Protocol

import numpy as np
import numpy.typing as npt

FlatGenome = npt.NDArray[np.float64]
NodeScope = Literal["per_asteroid", "ship"]
NodeRole = Literal["threat", "target", "thrust", "turn_rate", "fire", "mine"]


class MFParam(Protocol):
    """Structural contract for evolvable membership function parameter genes."""

    @property
    def gene_count(self) -> int: ...


class MFParamTriangular(NamedTuple):
    """Triangular membership function parameter gene."""

    left: float
    center: float
    right: float

    @property
    def gene_count(self) -> int:
        return 3


class MFParamTrapezoidal(NamedTuple):
    """Trapezoidal membership function parameter gene."""

    left_base: float
    left_peak: float
    right_peak: float
    right_base: float

    @property
    def gene_count(self) -> int:
        return 4


class RuleGene(NamedTuple):
    """Variable-arity TSK rule with consequent weights, offset, and gate."""

    antecedents: list[tuple[int, int]]
    consequent_coefficients: list[float]
    consequent_offset: float
    activation_gate: float


class SubsystemChromosome(NamedTuple):
    """Evolvable TSK inference subsystem blueprint."""

    inputs_count: int
    membership_function_pool: list[MFParam]
    rules: list[RuleGene]


class SubsystemNode(NamedTuple):
    """Declarative node within a topologically ordered fuzzy DAG."""

    name: str
    scope: NodeScope
    input_keys: tuple[str, ...]
    subsystem: SubsystemChromosome
    fallback_default: float = 0.0
    role: NodeRole | None = None


class ControllerChromosome(NamedTuple):
    """Topologically ordered DAG of fuzzy subsystems forming a controller."""

    nodes: tuple[SubsystemNode, ...]
