from __future__ import annotations

from typing import TYPE_CHECKING

from .types import (
    ControllerChromosome,
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    SubsystemNode,
)
from .validation import validate_dag_topology

if TYPE_CHECKING:
    from .types import MFParam


def get_default_controller_template() -> ControllerChromosome:
    def make_unit_pool() -> list[MFParam]:
        return [
            MFParamTrapezoidal(0.0, 0.0, 0.2, 0.4),
            MFParamTriangular(0.25, 0.5, 0.75),
            MFParamTrapezoidal(0.6, 0.8, 1.0, 1.0),
        ]

    def make_mixed_pool() -> list[MFParam]:
        # Indices 0..2: [0, 1] unit pool; Indices 3..5: [-1, 1] signed pool
        return [
            MFParamTrapezoidal(0.0, 0.0, 0.2, 0.4),
            MFParamTriangular(0.25, 0.5, 0.75),
            MFParamTrapezoidal(0.6, 0.8, 1.0, 1.0),
            MFParamTrapezoidal(-1.0, -1.0, -0.25, 0.0),
            MFParamTriangular(-0.15, 0.0, 0.15),
            MFParamTrapezoidal(0.0, 0.25, 1.0, 1.0),
        ]

    threat_node = SubsystemNode(
        name="asteroid_threat",
        scope="per_asteroid",
        input_keys=(
            "asteroid_danger_time_norm",
            "asteroid_closing_speed_norm",
            "asteroid_size_norm",
            "asteroid_path_align_norm",
            "asteroid_closest_point_of_approach_proximity_norm",
            "asteroid_range_norm",
        ),
        fallback_default=0.0,
        role="threat",
        subsystem=SubsystemChromosome(
            inputs_count=6,
            membership_function_pool=make_mixed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2), (1, 5)],
                    consequent_coefficients=[
                        0.35,
                        0.3,
                        0.1,
                        0.15,
                        0.2,
                        -0.15,
                    ],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (3, 2)],
                    consequent_coefficients=[
                        0.25,
                        0.2,
                        0.15,
                        0.25,
                        0.15,
                        -0.1,
                    ],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(4, 2)],
                    consequent_coefficients=[
                        0.25,
                        0.2,
                        0.1,
                        0.1,
                        0.35,
                        -0.15,
                    ],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.1, 0.05, 0.05, 0.0, 0.05, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    target_node = SubsystemNode(
        name="asteroid_target",
        scope="per_asteroid",
        input_keys=(
            "asteroid_aim_error_norm",
            "asteroid_range_norm",
            "asteroid_size_norm",
            "asteroid_intercept_feasibility_norm",
            "asteroid_cluster_density_norm",
            "asteroid_threat",
        ),
        fallback_default=0.0,
        role="target",
        subsystem=SubsystemChromosome(
            inputs_count=6,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 0), (3, 1)],
                    consequent_coefficients=[
                        -0.25,
                        -0.15,
                        0.15,
                        0.3,
                        0.05,
                        0.15,
                    ],
                    consequent_offset=0.45,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (1, 0)],
                    consequent_coefficients=[
                        -0.2,
                        -0.1,
                        0.15,
                        0.25,
                        0.1,
                        0.2,
                    ],
                    consequent_offset=0.45,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(5, 2)],
                    consequent_coefficients=[
                        -0.15,
                        -0.1,
                        0.15,
                        0.15,
                        0.05,
                        0.4,
                    ],
                    consequent_offset=0.25,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(3, 0)],
                    consequent_coefficients=[
                        -0.15,
                        -0.15,
                        0.0,
                        -0.3,
                        -0.1,
                        0.05,
                    ],
                    consequent_offset=0.05,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    mine_value_node = SubsystemNode(
        name="asteroid_mine_value",
        scope="per_asteroid",
        input_keys=(
            "asteroid_cluster_density_norm",
            "asteroid_danger_time_norm",
            "asteroid_closest_point_of_approach_proximity_norm",
            "asteroid_size_norm",
            "asteroid_threat",
        ),
        fallback_default=0.0,
        role=None,
        subsystem=SubsystemChromosome(
            inputs_count=5,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 1), (1, 1)],
                    consequent_coefficients=[0.35, 0.25, 0.2, 0.1, 0.15],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 2), (2, 1)],
                    consequent_coefficients=[0.45, 0.15, 0.25, 0.1, 0.15],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.05, 0.05, 0.05, 0.05, 0.05],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    evade_urgency_node = SubsystemNode(
        name="evade_urgency",
        scope="ship",
        input_keys=(
            "max_threat",
            "field_threat_norm",
            "threat_danger_time_norm",
        ),
        fallback_default=0.0,
        role=None,
        subsystem=SubsystemChromosome(
            inputs_count=3,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2), (2, 1)],
                    consequent_coefficients=[0.5, 0.2, 0.3],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 1), (1, 1)],
                    consequent_coefficients=[0.35, 0.3, 0.2],
                    consequent_offset=0.1,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(1, 2)],
                    consequent_coefficients=[0.2, 0.45, 0.2],
                    consequent_offset=0.1,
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

    engage_readiness_node = SubsystemNode(
        name="engage_readiness",
        scope="ship",
        input_keys=(
            "best_target_score",
            "target_aim_align_unit",
            "target_intercept_feasibility_norm",
            "asteroid_threat__target",
            "evade_urgency",
            "threat_danger_time_norm",
        ),
        fallback_default=0.0,
        role=None,
        subsystem=SubsystemChromosome(
            inputs_count=6,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 1), (1, 1)],
                    consequent_coefficients=[
                        0.35,
                        0.35,
                        0.2,
                        0.1,
                        -0.25,
                        -0.1,
                    ],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 2), (2, 1)],
                    consequent_coefficients=[
                        0.4,
                        0.25,
                        0.3,
                        0.05,
                        -0.2,
                        -0.1,
                    ],
                    consequent_offset=0.2,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(4, 2)],
                    consequent_coefficients=[0.1, 0.1, 0.0, 0.1, -0.5, -0.2],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    thrust_node = SubsystemNode(
        name="thrust",
        scope="ship",
        input_keys=(
            "evade_urgency",
            "engage_readiness",
            "target_range_norm",
            "ship_speed_norm",
            "target_aim_error_signed",
        ),
        fallback_default=0.0,
        role="thrust",
        subsystem=SubsystemChromosome(
            inputs_count=5,
            membership_function_pool=make_mixed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2)],
                    consequent_coefficients=[0.45, -0.1, 0.1, -0.25, 0.0],
                    consequent_offset=0.35,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(1, 2), (3, 0), (4, 4)],
                    consequent_coefficients=[-0.15, 0.3, 0.2, -0.35, 0.1],
                    consequent_offset=0.4,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(3, 2)],
                    consequent_coefficients=[-0.15, -0.1, 0.0, -0.5, 0.0],
                    consequent_offset=0.05,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    turn_node = SubsystemNode(
        name="turn_rate",
        scope="ship",
        input_keys=(
            "evade_urgency",
            "threat_evade_turn_signed",
            "target_lead_error_signed",
            "ship_turn_rate_norm",
        ),
        fallback_default=0.0,
        role="turn_rate",
        subsystem=SubsystemChromosome(
            inputs_count=4,
            membership_function_pool=make_mixed_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2)],
                    consequent_coefficients=[0.0, 0.85, 0.0, -0.2],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (2, 5)],
                    consequent_coefficients=[-0.2, 0.0, 0.85, -0.25],
                    consequent_offset=0.05,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (2, 3)],
                    consequent_coefficients=[-0.2, 0.0, 0.85, -0.25],
                    consequent_offset=-0.05,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0), (2, 4)],
                    consequent_coefficients=[-0.2, 0.0, 0.5, -0.3],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    fire_node = SubsystemNode(
        name="fire",
        scope="ship",
        input_keys=(
            "engage_readiness",
            "target_aim_align_unit",
            "target_range_norm",
            "ammo_ratio_norm",
            "evade_urgency",
            "threat_danger_time_norm",
        ),
        fallback_default=0.0,
        role="fire",
        subsystem=SubsystemChromosome(
            inputs_count=6,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 1), (1, 2)],
                    consequent_coefficients=[
                        0.45,
                        0.35,
                        -0.1,
                        0.15,
                        -0.2,
                        -0.1,
                    ],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 2), (1, 1)],
                    consequent_coefficients=[
                        0.5,
                        0.3,
                        -0.1,
                        0.15,
                        -0.15,
                        -0.1,
                    ],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.05, 0.05, 0.0, 0.0, 0.0, 0.0],
                    consequent_offset=0.0,
                    activation_gate=1.0,
                ),
            ],
        ),
    )

    mine_node = SubsystemNode(
        name="mine",
        scope="ship",
        input_keys=(
            "asteroid_mine_value__max",
            "asteroid_mine_value__threat",
            "asteroid_count_norm",
            "ammo_ratio_norm",
            "evade_urgency",
        ),
        fallback_default=0.0,
        role="mine",
        subsystem=SubsystemChromosome(
            inputs_count=5,
            membership_function_pool=make_unit_pool(),
            rules=[
                RuleGene(
                    antecedents=[(0, 2), (2, 1)],
                    consequent_coefficients=[0.4, 0.2, 0.2, -0.1, 0.15],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(1, 2), (4, 1)],
                    consequent_coefficients=[0.2, 0.4, 0.15, -0.1, 0.25],
                    consequent_offset=0.15,
                    activation_gate=1.0,
                ),
                RuleGene(
                    antecedents=[(0, 0)],
                    consequent_coefficients=[0.0, 0.0, 0.0, 0.0, 0.0],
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
            mine_value_node,
            evade_urgency_node,
            engage_readiness_node,
            thrust_node,
            turn_node,
            fire_node,
            mine_node,
        )
    )
    validate_dag_topology(chromosome)
    return chromosome
