from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from asian_asteroid_destroyers.fuzzy import (
    RuleEvaluationResult,
    TSKInferenceEngine,
)

if TYPE_CHECKING:
    import numpy.typing as npt


def _make_engine(
    *,
    rules_count: int,
    inputs_count: int,
    antecedent_map: npt.NDArray[np.intp],
    membership_function_types: npt.NDArray[np.int8],
    membership_function_params: npt.NDArray[np.float64],
    coefficients: npt.NDArray[np.float64],
    offsets: npt.NDArray[np.float64],
    activation_masks: npt.NDArray[np.float64],
    antecedent_active: npt.NDArray[np.bool] | None = None,
) -> TSKInferenceEngine:
    antecedent_active = (
        np.asarray(antecedent_active, dtype=bool)
        if antecedent_active is not None
        else None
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


def _single_triangular_rule_engine(
    params_row: list[float],
    *,
    coefficients: list[float] | None = None,
    offset: float = 0.0,
    mask: float = 1.0,
) -> TSKInferenceEngine:
    inputs_count = len(coefficients) if coefficients is not None else 1
    coefficients = (
        coefficients if coefficients is not None else [1.0] * inputs_count
    )
    padded_params = np.zeros((1, 4), dtype=np.float64)
    padded_params[0, : len(params_row)] = params_row
    return _make_engine(
        rules_count=1,
        inputs_count=inputs_count,
        antecedent_map=np.zeros((1, inputs_count), dtype=np.intp),
        membership_function_types=np.array([0], dtype=np.int8),
        membership_function_params=padded_params,
        coefficients=np.array([coefficients], dtype=np.float64),
        offsets=np.array([offset], dtype=np.float64),
        activation_masks=np.array([mask], dtype=np.float64),
    )


def test_rule_evaluation_result_named_tuple() -> None:
    result = RuleEvaluationResult(firing_strength=0.75, consequent_value=12.5)

    assert result.firing_strength == pytest.approx(0.75)
    assert result.consequent_value == pytest.approx(12.5)
    assert isinstance(result, tuple)
    strength, consequent = result
    assert strength == pytest.approx(0.75)
    assert consequent == pytest.approx(12.5)


def test_properties_and_repr() -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[2.0, -1.0],
        offset=3.0,
    )

    assert engine.rules_count == 1
    assert engine.inputs_count == 2
    assert repr(engine) == "TSKInferenceEngine(rules_count=1, inputs_count=2)"


def test_infer_input_length_mismatch_raises() -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[1.0, 1.0],
    )

    with pytest.raises(
        ValueError,
        match="Expected input sequence of length 2",
    ):
        engine.infer([1.0])

    with pytest.raises(
        ValueError,
        match="Expected input sequence of length 2",
    ):
        engine.infer([1.0, 2.0, 3.0])


def test_infer_batch_shape_mismatch_raises() -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[1.0, 1.0],
    )

    with pytest.raises(ValueError, match="Expected 2D input batch"):
        engine.infer_batch(np.array([1.0, 2.0], dtype=np.float64))

    with pytest.raises(ValueError, match="Expected 2D input batch"):
        engine.infer_batch(np.zeros((3, 1), dtype=np.float64))


def test_zero_rules_returns_fallback_default() -> None:
    engine = _make_engine(
        rules_count=0,
        inputs_count=2,
        antecedent_map=np.zeros((0, 2), dtype=np.intp),
        membership_function_types=np.zeros((0,), dtype=np.int8),
        membership_function_params=np.zeros((0, 4), dtype=np.float64),
        coefficients=np.zeros((0, 2), dtype=np.float64),
        offsets=np.zeros((0,), dtype=np.float64),
        activation_masks=np.zeros((0,), dtype=np.float64),
    )

    assert engine.infer([1.0, 2.0]) == pytest.approx(0.0)
    assert engine.infer([1.0, 2.0], fallback_default=-42.5) == pytest.approx(
        -42.5
    )

    batch_output = engine.infer_batch(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64),
        fallback_default=9.0,
    )
    assert batch_output.shape == (2,)
    assert batch_output.dtype == np.float64
    np.testing.assert_allclose(batch_output, [9.0, 9.0])


def test_infer_batch_empty_batch_returns_fallback_default() -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[1.0, 1.0],
    )

    output = engine.infer_batch(
        np.empty((0, 2), dtype=np.float64),
        fallback_default=7.25,
    )

    assert output.shape == (0,)
    assert output.dtype == np.float64


def test_unknown_membership_function_type_raises() -> None:
    with pytest.raises(ValueError, match="unknown membership function type"):
        _make_engine(
            rules_count=1,
            inputs_count=1,
            antecedent_map=np.zeros((1, 1), dtype=np.intp),
            membership_function_types=np.array([99], dtype=np.int8),
            membership_function_params=np.array(
                [[0.0, 1.0, 2.0, 0.0]],
                dtype=np.float64,
            ),
            coefficients=np.array([[1.0]], dtype=np.float64),
            offsets=np.array([0.0], dtype=np.float64),
            activation_masks=np.array([1.0], dtype=np.float64),
        )


@pytest.mark.parametrize(
    ("x", "expected_mu"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (2.5, 0.5),
        (5.0, 1.0),
        (7.5, 0.5),
        (10.0, 0.0),
        (12.0, 0.0),
    ],
)
def test_triangular_membership_and_consequent(
    x: float,
    expected_mu: float,
) -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[2.0],
        offset=1.0,
    )
    expected_y = 2.0 * x + 1.0 if expected_mu > 0.0 else 0.0

    assert engine.infer([x]) == pytest.approx(expected_y)
    batch_result = engine.infer_batch(np.array([[x]], dtype=np.float64))
    assert batch_result.shape == (1,)
    assert batch_result[0] == pytest.approx(expected_y)


@pytest.mark.parametrize(
    ("x", "expected_mu"),
    [
        (0.0, 0.0),
        (2.0, 0.0),
        (3.5, 0.5),
        (5.0, 1.0),
        (6.5, 1.0),
        (8.0, 1.0),
        (9.0, 0.5),
        (10.0, 0.0),
        (15.0, 0.0),
    ],
)
def test_trapezoidal_membership(x: float, expected_mu: float) -> None:
    engine = _make_engine(
        rules_count=1,
        inputs_count=1,
        antecedent_map=np.zeros((1, 1), dtype=np.intp),
        membership_function_types=np.array([1], dtype=np.int8),
        membership_function_params=np.array(
            [[2.0, 5.0, 8.0, 10.0]],
            dtype=np.float64,
        ),
        coefficients=np.array([[0.0]], dtype=np.float64),
        offsets=np.array([10.0], dtype=np.float64),
        activation_masks=np.array([1.0], dtype=np.float64),
    )
    expected = 10.0 if expected_mu > 0.0 else -5.0

    assert engine.infer([x], fallback_default=-5.0) == pytest.approx(expected)
    batch_result = engine.infer_batch(
        np.array([[x]], dtype=np.float64),
        fallback_default=-5.0,
    )
    assert batch_result[0] == pytest.approx(expected)


def test_zero_span_membership_clamps_without_nan_or_inf() -> None:
    engine = _single_triangular_rule_engine(
        [5.0, 5.0, 5.0],
        coefficients=[1.0],
        offset=0.0,
    )

    value_single = engine.infer([5.0], fallback_default=123.0)
    assert np.isfinite(value_single)
    assert value_single == pytest.approx(123.0)

    value_batch = engine.infer_batch(
        np.array([[5.0], [4.0]], dtype=np.float64),
        fallback_default=123.0,
    )
    assert np.all(np.isfinite(value_batch))
    np.testing.assert_allclose(value_batch, [123.0, 123.0])

    right_zero_engine = _single_triangular_rule_engine(
        [4.0, 5.0, 5.0],
        coefficients=[2.0],
        offset=0.0,
    )
    clamped_single = right_zero_engine.infer([4.5], fallback_default=123.0)
    assert np.isfinite(clamped_single)
    assert clamped_single == pytest.approx(9.0)


def test_zero_span_right_and_trapezoidal_edges() -> None:
    triangular_right_zero = _single_triangular_rule_engine(
        [0.0, 5.0, 5.0],
        coefficients=[1.0],
        offset=0.0,
    )
    assert triangular_right_zero.infer(
        [2.5],
        fallback_default=-9.0,
    ) == pytest.approx(2.5)
    assert triangular_right_zero.infer(
        [5.0],
        fallback_default=-9.0,
    ) == pytest.approx(-9.0)

    trapezoidal_zero_spans = _make_engine(
        rules_count=1,
        inputs_count=1,
        antecedent_map=np.zeros((1, 1), dtype=np.intp),
        membership_function_types=np.array([1], dtype=np.int8),
        membership_function_params=np.array(
            [[4.0, 4.0, 8.0, 8.0]],
            dtype=np.float64,
        ),
        coefficients=np.array([[0.0]], dtype=np.float64),
        offsets=np.array([3.0], dtype=np.float64),
        activation_masks=np.array([1.0], dtype=np.float64),
    )
    assert np.isfinite(
        trapezoidal_zero_spans.infer([6.0], fallback_default=-9.0)
    )
    assert trapezoidal_zero_spans.infer(
        [6.0],
        fallback_default=-9.0,
    ) == pytest.approx(3.0)
    assert trapezoidal_zero_spans.infer(
        [4.0],
        fallback_default=-9.0,
    ) == pytest.approx(-9.0)


def test_multi_rule_weighted_average_masks_and_antecedent_active() -> None:
    params = np.array(
        [
            [0.0, 5.0, 10.0, 0.0],
            [0.0, 5.0, 10.0, 0.0],
            [0.0, 2.0, 8.0, 10.0],
        ],
        dtype=np.float64,
    )
    membership_function_types = np.array([0, 0, 1], dtype=np.int8)
    antecedent_map = np.array([[0, 1], [0, 2]], dtype=np.intp)
    coefficients = np.array([[1.0, 1.0], [10.0, 0.0]], dtype=np.float64)
    offsets = np.array([0.0, 0.0], dtype=np.float64)
    masks = np.array([1.0, 0.5], dtype=np.float64)

    engine = _make_engine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=antecedent_map,
        membership_function_types=membership_function_types,
        membership_function_params=params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=masks,
    )

    sample_inputs = [
        [5.0, 5.0],
        [2.5, 5.0],
        [0.0, 5.0],
        [7.5, 2.0],
    ]
    expected_single = [
        engine.infer(row, fallback_default=-1.0) for row in sample_inputs
    ]
    expected_batch = engine.infer_batch(
        np.array(sample_inputs, dtype=np.float64),
        fallback_default=-1.0,
    )
    np.testing.assert_allclose(expected_batch, expected_single)

    masked_engine = _make_engine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=antecedent_map,
        membership_function_types=membership_function_types,
        membership_function_params=params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=np.array([1.0, 0.0], dtype=np.float64),
        antecedent_active=np.array([[True, False], [True, True]]),
    )
    assert masked_engine.infer([2.5, 0.0]) == pytest.approx(2.5)
    assert masked_engine.infer_batch(np.array([[2.5, 0.0]], dtype=np.float64))[
        0
    ] == pytest.approx(2.5)


def test_multi_rule_exact_weighted_average() -> None:
    engine = _make_engine(
        rules_count=2,
        inputs_count=1,
        antecedent_map=np.array([[0], [1]], dtype=np.intp),
        membership_function_types=np.array([0, 0], dtype=np.int8),
        membership_function_params=np.array(
            [
                [0.0, 4.0, 8.0, 0.0],
                [4.0, 8.0, 12.0, 0.0],
            ],
            dtype=np.float64,
        ),
        coefficients=np.array([[2.0], [-1.0]], dtype=np.float64),
        offsets=np.array([1.0, 10.0], dtype=np.float64),
        activation_masks=np.array([1.0, 0.25], dtype=np.float64),
    )

    assert engine.infer([6.0]) == pytest.approx(11.2)
    batch_output = engine.infer_batch(np.array([[6.0]], dtype=np.float64))
    assert batch_output[0] == pytest.approx(11.2)


def test_all_rules_inactive_or_zero_weight_returns_fallback() -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[10.0],
        offset=5.0,
        mask=0.0,
    )

    assert engine.infer([5.0], fallback_default=88.5) == pytest.approx(88.5)
    output = engine.infer_batch(
        np.array([[5.0], [2.0]], dtype=np.float64),
        fallback_default=88.5,
    )
    np.testing.assert_allclose(output, [88.5, 88.5])


def test_sequence_and_array_like_inputs() -> None:
    engine = _single_triangular_rule_engine(
        [0.0, 5.0, 10.0],
        coefficients=[1.0],
        offset=0.0,
    )

    assert engine.infer((5.0,)) == pytest.approx(5.0)

    batch_input = np.asarray([[5.0], [2.5]], dtype=np.float64)
    batch_output = engine.infer_batch(batch_input)
    np.testing.assert_allclose(batch_output, [5.0, 2.5])


def test_random_inputs_infer_matches_infer_batch() -> None:
    rng = np.random.default_rng(42)
    rules_count = 4
    inputs_count = 3
    membership_function_count = 6

    membership_function_types = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
    raw_bounds = np.sort(
        rng.uniform(-5.0, 5.0, size=(membership_function_count, 4)),
        axis=1,
    )
    antecedent_map = rng.integers(
        0,
        membership_function_count,
        size=(rules_count, inputs_count),
        dtype=np.intp,
    )
    antecedent_active = rng.random((rules_count, inputs_count)) > 0.25
    coefficients = rng.uniform(-3.0, 3.0, size=(rules_count, inputs_count))
    offsets = rng.uniform(-2.0, 2.0, size=(rules_count,))
    masks = rng.uniform(0.0, 2.0, size=(rules_count,))

    engine = _make_engine(
        rules_count=rules_count,
        inputs_count=inputs_count,
        antecedent_map=antecedent_map,
        membership_function_types=membership_function_types,
        membership_function_params=raw_bounds,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=masks,
        antecedent_active=antecedent_active,
    )

    samples = rng.uniform(-6.0, 6.0, size=(25, inputs_count))
    scalar_results = [
        engine.infer(row.tolist(), fallback_default=-12.34) for row in samples
    ]
    batch_results = engine.infer_batch(samples, fallback_default=-12.34)

    np.testing.assert_allclose(
        batch_results,
        scalar_results,
        rtol=1e-12,
        atol=1e-12,
    )
