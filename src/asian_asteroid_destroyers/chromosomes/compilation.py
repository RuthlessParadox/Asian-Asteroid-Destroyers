from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine

from .types import MFParamTrapezoidal, MFParamTriangular

if TYPE_CHECKING:
    from .types import SubsystemChromosome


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
            raise ValueError(
                "Unsupported membership function parameter type: "
                + f"{type(param).__name__}"
            )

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
