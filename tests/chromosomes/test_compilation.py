from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from asian_asteroid_destroyers.chromosomes import (
    MFParamTrapezoidal,
    MFParamTriangular,
    RuleGene,
    SubsystemChromosome,
    compile_subsystem,
)
from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine

if TYPE_CHECKING:
    from asian_asteroid_destroyers.chromosomes import MFParam


def _make_triangular(left: float, center: float, right: float) -> MFParam:
    return MFParamTriangular(left=left, center=center, right=right)


def _make_trapezoidal(
    left_base: float,
    left_peak: float,
    right_peak: float,
    right_base: float,
) -> MFParam:
    return MFParamTrapezoidal(
        left_base=left_base,
        left_peak=left_peak,
        right_peak=right_peak,
        right_base=right_base,
    )


def test_compile_subsystem_preserves_dimensions_and_evaluates_mixed_mfs() -> (
    None
):
    pool = [
        _make_triangular(0.0, 0.5, 1.0),
        _make_trapezoidal(0.0, 0.25, 0.75, 1.0),
    ]
    rules = [
        RuleGene(
            antecedents=[(0, 0), (1, 1)],
            consequent_coefficients=[2.0, -1.0],
            consequent_offset=0.5,
            activation_gate=0.9,
        ),
        RuleGene(
            antecedents=[(0, 1)],
            consequent_coefficients=[1.0, 1.0],
            consequent_offset=0.0,
            activation_gate=0.75,
        ),
    ]
    blueprint = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=pool,
        rules=rules,
    )

    engine = compile_subsystem(blueprint)

    assert isinstance(engine, TSKInferenceEngine)
    assert engine.rules_count == 2
    assert engine.inputs_count == 2

    sample_inputs: list[float] = [0.5, 0.5]
    single_result = engine.infer(sample_inputs)
    batch_result = engine.infer_batch(
        np.array([sample_inputs, [0.5, 0.5]], dtype=np.float64)
    )

    assert single_result == pytest.approx(batch_result.item(0))
    assert batch_result.shape == (2,)
    assert np.allclose(batch_result, single_result)


def test_multi_rule_unequal_weights_and_out_of_order_pool_indices() -> None:
    pool = [
        _make_triangular(10.0, 11.0, 12.0),  # unused
        _make_trapezoidal(0.0, 0.5, 1.0, 2.0),  # index 1
        _make_triangular(0.0, 1.0, 2.0),  # index 2
    ]
    rules = [
        RuleGene(
            antecedents=[(0, 2), (1, 1)],
            consequent_coefficients=[2.0, 1.0],
            consequent_offset=0.0,
            activation_gate=0.8,
        ),
        RuleGene(
            antecedents=[(0, 1)],
            consequent_coefficients=[0.0, 4.0],
            consequent_offset=2.0,
            activation_gate=0.6,
        ),
    ]
    blueprint = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=pool,
        rules=rules,
    )

    engine = compile_subsystem(blueprint)
    expected = 7.0 / 1.5
    x = [0.5, 1.0]

    assert engine.infer(x) == pytest.approx(expected)
    batch = engine.infer_batch(np.array([x], dtype=np.float64))
    assert batch.item(0) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("gate", "expected_active"),
    [
        (0.0, False),
        (0.25, False),
        (0.4999, False),
        (0.5, False),
        (0.5001, True),
        (0.8, True),
        (1.0, True),
    ],
)
def test_activation_gate_threshold_at_half(
    gate: float,
    expected_active: bool,
) -> None:
    blueprint = SubsystemChromosome(
        inputs_count=1,
        membership_function_pool=[_make_triangular(0.0, 0.5, 1.0)],
        rules=[
            RuleGene(
                antecedents=[(0, 0)],
                consequent_coefficients=[10.0],
                consequent_offset=3.0,
                activation_gate=gate,
            )
        ],
    )

    engine = compile_subsystem(blueprint)
    fallback = -99.0
    result = engine.infer([0.5], fallback_default=fallback)
    batch = engine.infer_batch(
        np.array([[0.5]], dtype=np.float64),
        fallback_default=fallback,
    )

    if expected_active:
        assert result == pytest.approx(8.0)
        assert batch.item(0) == pytest.approx(8.0)
    else:
        assert result == pytest.approx(fallback)
        assert batch.item(0) == pytest.approx(fallback)


def test_all_rules_inactive_or_empty_rules_returns_fallback() -> None:
    inactive_blueprint = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=[_make_triangular(0.0, 0.5, 1.0)],
        rules=[
            RuleGene(
                antecedents=[(0, 0)],
                consequent_coefficients=[1.0, 2.0],
                consequent_offset=1.0,
                activation_gate=0.5,
            )
        ],
    )
    empty_rules_blueprint = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=[],
        rules=[],
    )

    for blueprint in (inactive_blueprint, empty_rules_blueprint):
        engine = compile_subsystem(blueprint)
        fallback = 42.0
        assert engine.infer(
            [0.5, 0.2], fallback_default=fallback
        ) == pytest.approx(fallback)
        batch = engine.infer_batch(
            np.array([[0.5, 0.2], [-1.0, 3.0]], dtype=np.float64),
            fallback_default=fallback,
        )
        assert np.allclose(batch, fallback)


def test_rule_with_empty_antecedents_and_empty_pool() -> None:
    blueprint = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=[],
        rules=[
            RuleGene(
                antecedents=[],
                consequent_coefficients=[3.0, -2.0],
                consequent_offset=1.5,
                activation_gate=0.9,
            )
        ],
    )

    engine = compile_subsystem(blueprint)
    assert engine.infer([2.0, 1.0]) == pytest.approx(5.5)


def test_degenerate_zero_width_mfs_do_not_crash_compilation_or_inference() -> (
    None
):
    blueprint = SubsystemChromosome(
        inputs_count=2,
        membership_function_pool=[
            _make_triangular(0.5, 0.5, 0.5),
            _make_trapezoidal(0.2, 0.2, 0.2, 0.2),
        ],
        rules=[
            RuleGene(
                antecedents=[(0, 0), (1, 1)],
                consequent_coefficients=[1.0, 1.0],
                consequent_offset=0.0,
                activation_gate=1.0,
            )
        ],
    )

    engine = compile_subsystem(blueprint)
    fallback = -1.0
    single = engine.infer([0.5, 0.2], fallback_default=fallback)
    batch = engine.infer_batch(
        np.array([[0.5, 0.2], [0.0, 0.0]], dtype=np.float64),
        fallback_default=fallback,
    )

    assert np.isfinite(single)
    assert np.all(np.isfinite(batch))


def test_zero_inputs_count_blueprint() -> None:
    blueprint = SubsystemChromosome(
        inputs_count=0,
        membership_function_pool=[],
        rules=[
            RuleGene(
                antecedents=[],
                consequent_coefficients=[],
                consequent_offset=7.25,
                activation_gate=1.0,
            )
        ],
    )

    engine = compile_subsystem(blueprint)
    assert engine.inputs_count == 0
    assert engine.rules_count == 1
    assert engine.infer([]) == pytest.approx(7.25)
    batch = engine.infer_batch(np.empty((3, 0), dtype=np.float64))
    assert batch.shape == (3,)
    assert np.allclose(batch, 7.25)


def test_unsupported_mf_param_raises_value_error() -> None:
    class CustomMFParam:
        @property
        def gene_count(self) -> int:
            return 2

    blueprint = SubsystemChromosome(
        inputs_count=1,
        membership_function_pool=[CustomMFParam()],
        rules=[],
    )

    with pytest.raises(
        ValueError,
        match="Unsupported membership function parameter type",
    ):
        _ = compile_subsystem(blueprint)


_FINITE_FLOATS = st.floats(
    min_value=-10.0,
    max_value=10.0,
    allow_nan=False,
    allow_infinity=False,
)


@st.composite
def _valid_chromosomes(draw: st.DrawFn) -> SubsystemChromosome:
    inputs_count = draw(st.integers(min_value=1, max_value=3))
    pool_size = draw(st.integers(min_value=1, max_value=4))

    pool: list[MFParam] = []
    for _ in range(pool_size):
        use_trapezoidal = draw(st.booleans())
        if use_trapezoidal:
            points = sorted(
                draw(st.lists(_FINITE_FLOATS, min_size=4, max_size=4))
            )
            pool.append(
                _make_trapezoidal(points[0], points[1], points[2], points[3])
            )
        else:
            points = sorted(
                draw(st.lists(_FINITE_FLOATS, min_size=3, max_size=3))
            )
            pool.append(_make_triangular(points[0], points[1], points[2]))

    rule_count = draw(st.integers(min_value=0, max_value=4))
    rules: list[RuleGene] = []
    for _ in range(rule_count):
        chosen_inputs = draw(
            st.lists(
                st.integers(min_value=0, max_value=inputs_count - 1),
                min_size=0,
                max_size=inputs_count,
                unique=True,
            )
        )
        antecedents = [
            (
                input_index,
                draw(st.integers(min_value=0, max_value=pool_size - 1)),
            )
            for input_index in chosen_inputs
        ]
        coefficients = draw(
            st.lists(
                _FINITE_FLOATS,
                min_size=inputs_count,
                max_size=inputs_count,
            )
        )
        offset = draw(_FINITE_FLOATS)
        gate = draw(
            st.floats(
                min_value=0.0,
                max_value=1.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        rules.append(
            RuleGene(
                antecedents=antecedents,
                consequent_coefficients=coefficients,
                consequent_offset=offset,
                activation_gate=gate,
            )
        )

    return SubsystemChromosome(
        inputs_count=inputs_count,
        membership_function_pool=pool,
        rules=rules,
    )


@given(
    blueprint=_valid_chromosomes(),
    data=st.data(),
)
@settings(max_examples=40, deadline=None)
def test_infer_and_infer_batch_agree_on_compiled_chromosome(
    blueprint: SubsystemChromosome,
    data: st.DataObject,
) -> None:
    engine = compile_subsystem(blueprint)
    inputs_count = blueprint.inputs_count
    batch_size = data.draw(st.integers(min_value=1, max_value=5))
    batch_rows = data.draw(
        st.lists(
            st.lists(
                _FINITE_FLOATS, min_size=inputs_count, max_size=inputs_count
            ),
            min_size=batch_size,
            max_size=batch_size,
        )
    )
    batch_array = np.array(batch_rows, dtype=np.float64)

    batch_out = engine.infer_batch(batch_array, fallback_default=0.0)
    assert batch_out.shape == (batch_size,)

    for row_index in range(batch_size):
        single_out = engine.infer(batch_rows[row_index], fallback_default=0.0)
        assert single_out == pytest.approx(
            batch_out.item(row_index),
            rel=1e-7,
            abs=1e-7,
        )
