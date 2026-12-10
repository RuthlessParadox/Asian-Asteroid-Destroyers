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
