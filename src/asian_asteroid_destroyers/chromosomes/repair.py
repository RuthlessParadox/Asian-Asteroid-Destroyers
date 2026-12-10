from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .types import MFParamTrapezoidal, MFParamTriangular

if TYPE_CHECKING:
    import numpy.typing as npt

    from .types import ControllerChromosome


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
                raise ValueError(
                    "Unsupported membership function parameter type: "
                    + f"{type(param).__name__}"
                )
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


def clamp_gate_genes(
    genes: npt.NDArray[np.float64],
    gate_indices: npt.NDArray[np.intp],
) -> None:
    """Clamps `activation_gate` entries in `genes` to `[0.0, 1.0]` in place."""
    if gate_indices.size > 0:
        genes[gate_indices] = np.clip(genes[gate_indices], 0.0, 1.0)


def repair_geometric_invariants(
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


def clamp_and_repair_genome(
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
    repair_geometric_invariants(
        genes,
        triangular_array,
        trapezoidal_array,
        min_width=min_width,
    )
    clamp_gate_genes(genes, gate_indices)
