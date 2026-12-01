from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given, strategies as st

from asian_asteroid_destroyers.fuzzy import (
    FuzzyClause,
    RuleEvaluationResult,
    TrapezoidalMF,
    TriangularMF,
    TSKInferenceEngine,
    TSKRule,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


class _StepMF:
    def __init__(self, threshold: float, value_above: float) -> None:
        self._threshold = threshold
        self._value_above = value_above

    def evaluate(self, crisp_value: float) -> float:
        return self._value_above if crisp_value >= self._threshold else 0.0


_FINITE_FLOATS = st.floats(
    min_value=-1e4,
    max_value=1e4,
    allow_nan=False,
    allow_infinity=False,
)


def _reference_tsk_output(
    rules: Sequence[TSKRule],
    activation_masks: Sequence[float],
    inputs: Sequence[float],
    fallback_default: float = 0.0,
) -> float:
    weighted_sum = 0.0
    total_weight = 0.0

    for rule, mask in zip(rules, activation_masks, strict=True):
        result = rule.evaluate(inputs)
        effective_weight = result.firing_strength * mask
        if effective_weight > 0.0:
            weighted_sum += effective_weight * result.consequent_value
            total_weight += effective_weight

    if total_weight == 0.0:
        return fallback_default
    return weighted_sum / total_weight


@pytest.fixture
def sample_engine() -> TSKInferenceEngine:
    antecedent_map = np.array([[0, 1], [2, 1]], dtype=np.intp)
    membership_function_types = np.array([0, 1, 0], dtype=np.int8)
    membership_function_params = np.array(
        [
            [0.0, 5.0, 10.0, 0.0],
            [0.0, 2.0, 6.0, 8.0],
            [5.0, 10.0, 15.0, 0.0],
        ],
        dtype=np.float64,
    )
    coefficients = np.array([[1.0, 2.0], [0.5, -1.0]], dtype=np.float64)
    offsets = np.array([0.0, 10.0], dtype=np.float64)
    activation_masks = np.array([1.0, 1.0], dtype=np.float64)

    return TSKInferenceEngine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )


def test_triangular_mf_properties_and_repr() -> None:
    membership_function = TriangularMF(0.0, 5.0, 10.0)
    assert membership_function.left == 0.0
    assert membership_function.center == 5.0
    assert membership_function.right == 10.0
    assert (
        repr(membership_function)
        == "TriangularMF(left=0.00, center=5.00, right=10.00)"
    )


@pytest.mark.parametrize(
    ("left", "center", "right"),
    [
        (5.0, 4.0, 10.0),
        (0.0, 11.0, 10.0),
        (10.0, 5.0, 0.0),
    ],
)
def test_triangular_mf_invalid_bounds_raises(
    left: float,
    center: float,
    right: float,
) -> None:
    with pytest.raises(ValueError, match="left <= center <= right"):
        TriangularMF(left, center, right)


@pytest.mark.parametrize(
    ("crisp_value", "expected"),
    [
        (-5.0, 0.0),
        (0.0, 0.0),
        (2.5, 0.5),
        (5.0, 1.0),
        (7.5, 0.5),
        (10.0, 0.0),
        (15.0, 0.0),
    ],
)
def test_triangular_mf_evaluate(crisp_value: float, expected: float) -> None:
    membership_function = TriangularMF(0.0, 5.0, 10.0)
    assert membership_function.evaluate(crisp_value) == pytest.approx(expected)


def test_triangular_mf_degenerate_peak_at_left() -> None:
    membership_function = TriangularMF(2.0, 2.0, 6.0)
    assert membership_function.evaluate(2.0) == 1.0
    assert membership_function.evaluate(4.0) == pytest.approx(0.5)
    assert membership_function.evaluate(6.0) == 0.0


def test_trapezoidal_mf_properties_and_repr() -> None:
    membership_function = TrapezoidalMF(0.0, 2.0, 6.0, 8.0)
    assert membership_function.left_base == 0.0
    assert membership_function.left_peak == 2.0
    assert membership_function.right_peak == 6.0
    assert membership_function.right_base == 8.0
    assert repr(membership_function) == (
        "TrapezoidalMF(left_base=0.00, left_peak=2.00, "
        "right_peak=6.00, right_base=8.00)"
    )


@pytest.mark.parametrize(
    ("left_base", "left_peak", "right_peak", "right_base"),
    [
        (3.0, 2.0, 6.0, 8.0),
        (0.0, 7.0, 6.0, 8.0),
        (0.0, 2.0, 9.0, 8.0),
    ],
)
def test_trapezoidal_mf_invalid_bounds_raises(
    left_base: float,
    left_peak: float,
    right_peak: float,
    right_base: float,
) -> None:
    with pytest.raises(ValueError, match="trapezoidal"):
        TrapezoidalMF(left_base, left_peak, right_peak, right_base)


@pytest.mark.parametrize(
    ("crisp_value", "expected"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (1.0, 0.5),
        (2.0, 1.0),
        (4.0, 1.0),
        (6.0, 1.0),
        (7.0, 0.5),
        (8.0, 0.0),
        (10.0, 0.0),
    ],
)
def test_trapezoidal_mf_evaluate(crisp_value: float, expected: float) -> None:
    membership_function = TrapezoidalMF(0.0, 2.0, 6.0, 8.0)
    assert membership_function.evaluate(crisp_value) == pytest.approx(expected)


def test_fuzzy_clause_attributes_and_repr() -> None:
    membership_function = TriangularMF(0.0, 1.0, 2.0)
    clause = FuzzyClause(
        input_index=1,
        membership_function=membership_function,
    )
    assert clause.input_index == 1
    assert clause.membership_function is membership_function
    assert "input_index=1" in repr(clause)
    assert "TriangularMF" in repr(clause)


def test_tsk_rule_evaluate_firing_and_consequent() -> None:
    rule = TSKRule(
        antecedents=[
            FuzzyClause(0, TriangularMF(0.0, 5.0, 10.0)),
            FuzzyClause(1, TrapezoidalMF(0.0, 2.0, 4.0, 6.0)),
        ],
        consequent_coefficients=[2.0, -1.0],
        consequent_offset=3.0,
    )
    result = rule.evaluate([2.5, 5.0])
    assert isinstance(result, RuleEvaluationResult)
    assert result.firing_strength == pytest.approx(0.25)
    assert result.consequent_value == pytest.approx(3.0)
    assert "TSKRule(" in repr(rule)


def test_tsk_rule_short_circuits_on_zero_firing_strength() -> None:
    rule = TSKRule(
        antecedents=[
            FuzzyClause(0, TriangularMF(0.0, 5.0, 10.0)),
            FuzzyClause(1, _StepMF(threshold=10.0, value_above=0.8)),
        ],
        consequent_coefficients=[100.0, 100.0],
        consequent_offset=50.0,
    )
    result = rule.evaluate([0.0, 20.0])
    assert result == RuleEvaluationResult(0.0, 0.0)


def test_engine_properties_and_repr(sample_engine: TSKInferenceEngine) -> None:
    assert sample_engine.rules_count == 2
    assert sample_engine.inputs_count == 2
    assert repr(sample_engine) == (
        "TSKInferenceEngine(rules_count=2, inputs_count=2)"
    )


def test_engine_infer_weighted_average(
    sample_engine: TSKInferenceEngine,
) -> None:
    output = sample_engine.infer([5.0, 4.0])
    assert output == pytest.approx(13.0)


def test_engine_infer_fallback_when_no_rule_fires(
    sample_engine: TSKInferenceEngine,
) -> None:
    assert sample_engine.infer([100.0, 100.0], fallback_default=-42.0) == -42.0


def test_engine_infer_activation_mask_disables_rule() -> None:
    antecedent_map = np.array([[0], [0]], dtype=np.intp)
    membership_function_types = np.array([0], dtype=np.int8)
    membership_function_params = np.array(
        [[0.0, 5.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    coefficients = np.array([[1.0], [10.0]], dtype=np.float64)
    offsets = np.array([0.0, 0.0], dtype=np.float64)
    activation_masks = np.array([1.0, 0.0], dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=2,
        inputs_count=1,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )
    assert engine.infer([5.0]) == pytest.approx(5.0)


def test_engine_multi_rule_weighted_average_exact() -> None:
    antecedent_map = np.array([[0], [1]], dtype=np.intp)
    membership_function_types = np.array([0, 0], dtype=np.int8)
    membership_function_params = np.array(
        [
            [0.0, 0.0, 10.0, 0.0],
            [0.0, 10.0, 10.0, 0.0],
        ],
        dtype=np.float64,
    )
    coefficients = np.array([[2.0], [4.0]], dtype=np.float64)
    offsets = np.array([1.0, 5.0], dtype=np.float64)
    activation_masks = np.array([1.0, 1.0], dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=2,
        inputs_count=1,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )

    assert engine.infer([2.5]) == pytest.approx(8.25)


def test_engine_trapezoidal_ascending_and_descending_slopes() -> None:
    antecedent_map = np.array([[0]], dtype=np.intp)
    membership_function_types = np.array([1], dtype=np.int8)
    membership_function_params = np.array(
        [[0.0, 2.0, 6.0, 8.0]],
        dtype=np.float64,
    )
    coefficients = np.array([[1.0]], dtype=np.float64)
    offsets = np.array([0.0], dtype=np.float64)
    activation_masks = np.array([1.0], dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=1,
        inputs_count=1,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )

    batch = np.array([[1.0], [4.0], [7.0]], dtype=np.float64)
    result = engine.infer_batch(batch)
    np.testing.assert_allclose(
        result,
        np.array([1.0, 4.0, 7.0], dtype=np.float64),
    )


def test_engine_zero_rules_returns_fallback() -> None:
    antecedent_map = np.empty((0, 2), dtype=np.intp)
    membership_function_types = np.empty((0,), dtype=np.int8)
    membership_function_params = np.empty((0, 4), dtype=np.float64)
    coefficients = np.empty((0, 2), dtype=np.float64)
    offsets = np.empty((0,), dtype=np.float64)
    activation_masks = np.empty((0,), dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=0,
        inputs_count=2,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )

    assert engine.infer([1.0, 2.0], fallback_default=9.5) == 9.5
    batch_out = engine.infer_batch(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        fallback_default=-3.0,
    )
    assert batch_out.tolist() == [-3.0, -3.0]


def test_engine_infer_batch_matches_single_and_handles_empty(
    sample_engine: TSKInferenceEngine,
) -> None:
    batch = np.array([[5.0, 4.0], [100.0, 100.0]], dtype=np.float64)
    result = sample_engine.infer_batch(batch, fallback_default=-1.0)
    assert result.shape == (2,)
    assert result[0] == pytest.approx(13.0)
    assert result[1] == -1.0

    empty_batch = np.empty((0, 2), dtype=np.float64)
    empty_result = sample_engine.infer_batch(empty_batch, fallback_default=7.5)
    assert empty_result.shape == (0,)


def test_engine_non_finite_consequent_uses_fallback() -> None:
    antecedent_map = np.array([[0]], dtype=np.intp)
    membership_function_types = np.array([0], dtype=np.int8)
    membership_function_params = np.array(
        [[0.0, 5.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    coefficients = np.array([[1.0]], dtype=np.float64)
    offsets = np.array([math.inf], dtype=np.float64)
    activation_masks = np.array([1.0], dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=1,
        inputs_count=1,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )
    assert engine.infer([5.0], fallback_default=0.25) == 0.25


def test_engine_nan_consequent_uses_fallback() -> None:
    antecedent_map = np.array([[0]], dtype=np.intp)
    membership_function_types = np.array([0], dtype=np.int8)
    membership_function_params = np.array(
        [[0.0, 5.0, 10.0, 0.0]],
        dtype=np.float64,
    )
    coefficients = np.array([[1.0]], dtype=np.float64)
    offsets = np.array([math.nan], dtype=np.float64)
    activation_masks = np.array([1.0], dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=1,
        inputs_count=1,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=activation_masks,
    )

    assert engine.infer([5.0], fallback_default=12.0) == 12.0


@pytest.mark.parametrize(
    "bad_inputs",
    [[1.0], [1.0, 2.0, 3.0], [[1.0, 2.0]]],
)
def test_engine_infer_invalid_shape_raises(
    sample_engine: TSKInferenceEngine,
    bad_inputs: list[float] | list[list[float]],
) -> None:
    with pytest.raises(ValueError, match="Expected 1D input of length 2"):
        # noinspection PyTypeChecker
        sample_engine.infer(bad_inputs)


def test_engine_infer_batch_invalid_shape_raises(
    sample_engine: TSKInferenceEngine,
) -> None:
    bad_batch = np.ones((2, 3), dtype=np.float64)
    with pytest.raises(
        ValueError,
        match=r"Expected 2D input batch with shape \(N, 2\)",
    ):
        sample_engine.infer_batch(bad_batch)


def test_engine_matches_tsk_rules_across_2d_grid() -> None:
    membership_function_0 = TriangularMF(0.0, 4.0, 8.0)
    membership_function_1 = TrapezoidalMF(1.0, 3.0, 7.0, 9.0)
    membership_function_2 = TriangularMF(3.0, 7.0, 10.0)
    membership_function_3 = TrapezoidalMF(0.0, 1.0, 4.0, 6.0)

    rules = [
        TSKRule(
            antecedents=[
                FuzzyClause(0, membership_function_0),
                FuzzyClause(1, membership_function_1),
            ],
            consequent_coefficients=[1.5, -0.5],
            consequent_offset=2.0,
        ),
        TSKRule(
            antecedents=[
                FuzzyClause(0, membership_function_2),
                FuzzyClause(1, membership_function_3),
            ],
            consequent_coefficients=[-1.0, 2.25],
            consequent_offset=-3.0,
        ),
    ]
    activation_masks = [1.0, 0.75]

    antecedent_map = np.array([[0, 1], [2, 3]], dtype=np.intp)
    membership_function_types = np.array([0, 1, 0, 1], dtype=np.int8)
    membership_function_params = np.array(
        [
            [
                membership_function_0.left,
                membership_function_0.center,
                membership_function_0.right,
                0.0,
            ],
            [
                membership_function_1.left_base,
                membership_function_1.left_peak,
                membership_function_1.right_peak,
                membership_function_1.right_base,
            ],
            [
                membership_function_2.left,
                membership_function_2.center,
                membership_function_2.right,
                0.0,
            ],
            [
                membership_function_3.left_base,
                membership_function_3.left_peak,
                membership_function_3.right_peak,
                membership_function_3.right_base,
            ],
        ],
        dtype=np.float64,
    )
    coefficients = np.array([[1.5, -0.5], [-1.0, 2.25]], dtype=np.float64)
    offsets = np.array([2.0, -3.0], dtype=np.float64)
    masks_array = np.array(activation_masks, dtype=np.float64)

    engine = TSKInferenceEngine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=antecedent_map,
        mf_types=membership_function_types,
        mf_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=masks_array,
    )

    grid_x_0 = np.linspace(-1.0, 11.0, 13)
    grid_x_1 = np.linspace(-1.0, 10.0, 12)
    mesh_x_0, mesh_x_1 = np.meshgrid(grid_x_0, grid_x_1, indexing="ij")
    grid_inputs = np.column_stack([mesh_x_0.ravel(), mesh_x_1.ravel()])

    fallback = -99.0
    batch_outputs = engine.infer_batch(grid_inputs, fallback_default=fallback)
    expected_outputs = np.array(
        [
            _reference_tsk_output(
                rules=rules,
                activation_masks=activation_masks,
                inputs=[float(row[0]), float(row[1])],
                fallback_default=fallback,
            )
            for row in grid_inputs
        ],
        dtype=np.float64,
    )

    np.testing.assert_allclose(
        batch_outputs,
        expected_outputs,
        rtol=1e-12,
        atol=1e-12,
    )

    for row, expected in zip(grid_inputs, expected_outputs, strict=True):
        single_out = engine.infer(
            [float(row[0]), float(row[1])],
            fallback_default=fallback,
        )
        assert single_out == pytest.approx(
            float(expected),
            rel=1e-12,
            abs=1e-12,
        )


@given(
    a=_FINITE_FLOATS,
    b=_FINITE_FLOATS,
    c=_FINITE_FLOATS,
    x=_FINITE_FLOATS,
)
def test_prop_triangular_mf_bounds_and_peak(
    a: float,
    b: float,
    c: float,
    x: float,
) -> None:
    left, center, right = sorted((a, b, c))
    membership_function = TriangularMF(left, center, right)

    mu = membership_function.evaluate(x)
    assert 0.0 <= mu <= 1.0
    if x == center:
        assert mu == 1.0


@given(
    p_0=_FINITE_FLOATS,
    p_1=_FINITE_FLOATS,
    p_2=_FINITE_FLOATS,
    p_3=_FINITE_FLOATS,
    x=_FINITE_FLOATS,
)
def test_prop_trapezoidal_mf_bounds_and_plateau(
    p_0: float,
    p_1: float,
    p_2: float,
    p_3: float,
    x: float,
) -> None:
    left_base, left_peak, right_peak, right_base = sorted((p_0, p_1, p_2, p_3))
    membership_function = TrapezoidalMF(
        left_base,
        left_peak,
        right_peak,
        right_base,
    )

    mu = membership_function.evaluate(x)
    assert 0.0 <= mu <= 1.0
    if left_peak <= x <= right_peak:
        assert mu == 1.0


@given(
    x_0=st.floats(
        min_value=-100.0,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    x_1=st.floats(
        min_value=-100.0,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    c_0=st.floats(
        min_value=-50.0,
        max_value=50.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    c_1=st.floats(
        min_value=-50.0,
        max_value=50.0,
        allow_nan=False,
        allow_infinity=False,
    ),
    offset=st.floats(
        min_value=-50.0,
        max_value=50.0,
        allow_nan=False,
        allow_infinity=False,
    ),
)
def test_prop_tsk_rule_product_firing_strength(
    x_0: float,
    x_1: float,
    c_0: float,
    c_1: float,
    offset: float,
) -> None:
    membership_function_0 = TriangularMF(-200.0, 0.0, 200.0)
    membership_function_1 = TrapezoidalMF(-200.0, -50.0, 50.0, 200.0)
    rule = TSKRule(
        antecedents=[
            FuzzyClause(0, membership_function_0),
            FuzzyClause(1, membership_function_1),
        ],
        consequent_coefficients=[c_0, c_1],
        consequent_offset=offset,
    )

    result = rule.evaluate([x_0, x_1])
    expected_firing = membership_function_0.evaluate(
        x_0
    ) * membership_function_1.evaluate(x_1)
    expected_consequent = offset + c_0 * x_0 + c_1 * x_1

    if math.isclose(expected_firing, 0.0):
        assert result.firing_strength == 0.0
        assert result.consequent_value == 0.0
    else:
        assert np.isclose(result.firing_strength, expected_firing)
        assert np.isclose(result.consequent_value, expected_consequent)
