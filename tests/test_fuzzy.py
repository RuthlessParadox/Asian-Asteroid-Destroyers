from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st
from hypothesis.extra import numpy as hnp

from asian_asteroid_destroyers.fuzzy import TSKInferenceEngine

if TYPE_CHECKING:
    import numpy.typing as npt

_MAX_EXAMPLES: Final[int] = 50


def _make_engine(
    *,
    rules_count: int,
    inputs_count: int,
    antecedent_map: npt.NDArray[np.intp] | None = None,
    antecedent_active: npt.NDArray[np.bool] | None = None,
    membership_function_types: npt.NDArray[np.int8] | None = None,
    membership_function_params: npt.NDArray[np.float64] | None = None,
    coefficients: npt.NDArray[np.float64] | None = None,
    offsets: npt.NDArray[np.float64] | None = None,
    activation_masks: npt.NDArray[np.float64] | None = None,
) -> TSKInferenceEngine:
    membership_function_count = max(1, rules_count * max(1, inputs_count))
    resolved_map = (
        antecedent_map
        if antecedent_map is not None
        else np.zeros((rules_count, inputs_count), dtype=np.intp)
    )
    resolved_types = (
        membership_function_types
        if membership_function_types is not None
        else np.zeros(membership_function_count, dtype=np.int8)
    )
    resolved_params = (
        membership_function_params
        if membership_function_params is not None
        else np.tile(
            np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64),
            (membership_function_count, 1),
        )
    )
    resolved_coefficients = (
        coefficients
        if coefficients is not None
        else np.ones((rules_count, inputs_count), dtype=np.float64)
    )
    resolved_offsets = (
        offsets
        if offsets is not None
        else np.zeros(rules_count, dtype=np.float64)
    )
    resolved_masks = (
        activation_masks
        if activation_masks is not None
        else np.ones(rules_count, dtype=np.float64)
    )

    return TSKInferenceEngine(
        rules_count=rules_count,
        inputs_count=inputs_count,
        antecedent_map=resolved_map,
        membership_function_types=resolved_types,
        membership_function_params=resolved_params,
        coefficients=resolved_coefficients,
        offsets=resolved_offsets,
        activation_masks=resolved_masks,
        antecedent_active=antecedent_active,
    )


def test_properties_and_repr() -> None:
    engine = _make_engine(rules_count=2, inputs_count=3)
    assert engine.rules_count == 2
    assert engine.inputs_count == 3
    assert repr(engine) == "TSKInferenceEngine(rules_count=2, inputs_count=3)"


@pytest.mark.parametrize(
    ("x_value", "expected"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (0.25, 0.5),
        (0.5, 1.0),
        (0.75, 0.5),
        (1.0, 0.0),
        (2.0, 0.0),
    ],
)
def test_triangular_membership_single_rule(
    x_value: float,
    expected: float,
) -> None:
    engine = _make_engine(
        rules_count=1,
        inputs_count=1,
        membership_function_types=np.array([0], dtype=np.int8),
        membership_function_params=np.array(
            [[0.0, 0.5, 1.0, 0.0]],
            dtype=np.float64,
        ),
        coefficients=np.array([[1.0]], dtype=np.float64),
        offsets=np.array([10.0], dtype=np.float64),
    )
    expected_consequent = 10.0 + x_value
    single_out = engine.infer([x_value], fallback_default=-999.0)
    batch_out = engine.infer_batch(
        np.array([[x_value]], dtype=np.float64),
        fallback_default=-999.0,
    )

    assert batch_out.shape == (1,)
    assert batch_out.dtype == np.float64
    if expected == 0.0:
        assert single_out == -999.0
        assert batch_out.item(0) == -999.0
    else:
        assert single_out == pytest.approx(expected_consequent)
        assert batch_out.item(0) == pytest.approx(expected_consequent)


@pytest.mark.parametrize(
    ("x_value", "expected_firing"),
    [
        (-1.0, 0.0),
        (0.0, 0.0),
        (0.5, 0.5),
        (1.0, 1.0),
        (1.5, 1.0),
        (2.0, 1.0),
        (2.5, 0.5),
        (3.0, 0.0),
        (4.0, 0.0),
    ],
)
def test_trapezoidal_membership_plateau_and_slopes(
    x_value: float,
    expected_firing: float,
) -> None:
    engine = _make_engine(
        rules_count=1,
        inputs_count=1,
        membership_function_types=np.array([1], dtype=np.int8),
        membership_function_params=np.array(
            [[0.0, 1.0, 2.0, 3.0]],
            dtype=np.float64,
        ),
        coefficients=np.array([[2.0]], dtype=np.float64),
        offsets=np.array([5.0], dtype=np.float64),
    )
    fallback = -42.0
    single_out = engine.infer([x_value], fallback_default=fallback)
    batch_out = engine.infer_batch(
        np.array([[x_value]], dtype=np.float64),
        fallback_default=fallback,
    )

    if expected_firing == 0.0:
        assert single_out == fallback
        assert batch_out.item(0) == fallback
    else:
        expected_value = 5.0 + 2.0 * x_value
        assert single_out == pytest.approx(expected_value)
        assert batch_out.item(0) == pytest.approx(expected_value)


def test_weighted_average_across_multiple_rules() -> None:
    engine = _make_engine(
        rules_count=2,
        inputs_count=1,
        antecedent_map=np.array([[0], [1]], dtype=np.intp),
        membership_function_types=np.array([0, 0], dtype=np.int8),
        membership_function_params=np.array(
            [
                [0.0, 1.0, 2.0, 0.0],
                [1.0, 2.0, 3.0, 0.0],
            ],
            dtype=np.float64,
        ),
        coefficients=np.array([[2.0], [0.0]], dtype=np.float64),
        offsets=np.array([1.0, 10.0], dtype=np.float64),
        activation_masks=np.array([1.0, 2.0], dtype=np.float64),
    )

    out = engine.infer([1.5])
    batch_out = engine.infer_batch(np.array([[1.5]], dtype=np.float64))
    assert out == pytest.approx(8.0)
    assert batch_out.item(0) == pytest.approx(8.0)


def test_antecedent_active_and_zero_mask_rules() -> None:
    engine = _make_engine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=np.array([[0, 1], [0, 1]], dtype=np.intp),
        antecedent_active=np.array(
            [
                [True, True],
                [False, True],
            ],
            dtype=bool,
        ),
        membership_function_types=np.array([0, 0], dtype=np.int8),
        membership_function_params=np.array(
            [
                [0.0, 0.5, 1.0, 0.0],
                [0.0, 0.5, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        coefficients=np.array(
            [
                [100.0, 100.0],
                [1.0, 4.0],
            ],
            dtype=np.float64,
        ),
        offsets=np.array([0.0, 2.0], dtype=np.float64),
        activation_masks=np.array([0.0, 1.0], dtype=np.float64),
    )

    out = engine.infer([99.0, 0.5])
    assert out == pytest.approx(2.0 + 1.0 * 99.0 + 4.0 * 0.5)


def test_shared_mfs_with_sparse_antecedent_active() -> None:
    engine = _make_engine(
        rules_count=3,
        inputs_count=2,
        antecedent_map=np.array(
            [
                [0, 1],
                [1, 0],
                [0, 0],
            ],
            dtype=np.intp,
        ),
        antecedent_active=np.array(
            [
                [True, True],
                [True, False],
                [False, True],
            ],
            dtype=bool,
        ),
        membership_function_types=np.array([0, 0], dtype=np.int8),
        membership_function_params=np.array(
            [
                [0.0, 0.5, 1.0, 0.0],
                [0.0, 1.0, 2.0, 0.0],
            ],
            dtype=np.float64,
        ),
        coefficients=np.zeros((3, 2), dtype=np.float64),
        offsets=np.array([10.0, 20.0, 30.0], dtype=np.float64),
    )

    inputs = [0.25, 0.5]
    single_out = engine.infer(inputs)
    batch_out = engine.infer_batch(np.array([inputs], dtype=np.float64))
    assert single_out == pytest.approx(25.0)
    assert batch_out.item(0) == pytest.approx(25.0)


def test_zero_order_vs_first_order_consequents() -> None:
    engine = _make_engine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=np.array([[0, 0], [1, 1]], dtype=np.intp),
        membership_function_types=np.array([1, 0], dtype=np.int8),
        membership_function_params=np.array(
            [
                [0.0, 1.0, 3.0, 4.0],
                [0.0, 1.0, 2.0, 0.0],
            ],
            dtype=np.float64,
        ),
        coefficients=np.array(
            [
                [0.0, 0.0],
                [3.0, -2.0],
            ],
            dtype=np.float64,
        ),
        offsets=np.array([12.0, 1.0], dtype=np.float64),
    )

    inputs = [1.5, 1.5]
    expected = (1.0 * 12.0 + 0.25 * 2.5) / 1.25
    assert engine.infer(inputs) == pytest.approx(expected)
    batch_out = engine.infer_batch(np.array([inputs], dtype=np.float64))
    assert batch_out.item(0) == pytest.approx(expected)


def test_degenerate_zero_width_membership_uses_epsilon() -> None:
    engine = _make_engine(
        rules_count=1,
        inputs_count=1,
        membership_function_types=np.array([0], dtype=np.int8),
        membership_function_params=np.array(
            [[0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        ),
        coefficients=np.array([[3.0]], dtype=np.float64),
        offsets=np.array([1.0], dtype=np.float64),
    )

    assert np.isfinite(engine.infer([0.0], fallback_default=0.0))
    batch = engine.infer_batch(
        np.array([[-0.1], [0.0], [0.5], [1.0]], dtype=np.float64),
        fallback_default=-1.0,
    )
    assert np.all(np.isfinite(batch))
    assert batch.item(0) == -1.0
    assert batch.item(3) == -1.0


def test_empty_rules_and_empty_batch() -> None:
    engine = _make_engine(rules_count=0, inputs_count=2)
    assert engine.infer([1.0, 2.0], fallback_default=7.5) == 7.5

    empty_batch = np.empty((0, 2), dtype=np.float64)
    out = engine.infer_batch(empty_batch, fallback_default=7.5)
    assert out.shape == (0,)
    assert out.dtype == np.float64


def test_scratch_buffer_resizing_across_batch_sizes() -> None:
    engine = _make_engine(
        rules_count=2,
        inputs_count=2,
        antecedent_map=np.array([[0, 1], [1, 0]], dtype=np.intp),
        membership_function_types=np.array([0, 1], dtype=np.int8),
        membership_function_params=np.array(
            [
                [-2.0, 0.0, 2.0, 0.0],
                [-2.0, -1.0, 1.0, 2.0],
            ],
            dtype=np.float64,
        ),
    )

    sizes = [16, 3, 24, 1, 8]
    rng = np.random.default_rng(42)
    for size in sizes:
        batch = rng.uniform(-1.5, 1.5, size=(size, 2)).astype(np.float64)
        batch_result = engine.infer_batch(batch, fallback_default=-5.0)
        assert batch_result.shape == (size,)
        assert batch_result.dtype == np.float64
        expected = np.array(
            [
                engine.infer(
                    [
                        float(value)  # pyright: ignore[reportAny]
                        for value in batch[row_index]  # pyright: ignore[reportAny]
                    ],
                    fallback_default=-5.0,
                )
                for row_index in range(size)
            ],
            dtype=np.float64,
        )
        np.testing.assert_allclose(
            batch_result,
            expected,
            rtol=1e-12,
            atol=1e-12,
        )


def test_validation_errors() -> None:
    engine = _make_engine(rules_count=1, inputs_count=2)

    with pytest.raises(
        ValueError,
        match="Expected input sequence of length 2",
    ):
        _ = engine.infer([1.0])

    with pytest.raises(ValueError, match=r"Expected 2D input batch"):
        _ = engine.infer_batch(np.array([1.0, 2.0], dtype=np.float64))

    with pytest.raises(ValueError, match=r"Expected 2D input batch"):
        _ = engine.infer_batch(np.ones((2, 3), dtype=np.float64))

    with pytest.raises(ValueError, match="unknown membership function type"):
        _ = _make_engine(
            rules_count=1,
            inputs_count=1,
            membership_function_types=np.array([99], dtype=np.int8),
        )


@st.composite
def _engine_and_inputs(
    draw: st.DrawFn,
) -> tuple[TSKInferenceEngine, npt.NDArray[np.float64], float]:
    rules_count = draw(st.integers(min_value=1, max_value=4))
    inputs_count = draw(st.integers(min_value=1, max_value=4))
    membership_function_count = draw(st.integers(min_value=1, max_value=6))
    batch_size = draw(st.integers(min_value=1, max_value=8))

    membership_function_types = draw(
        hnp.arrays(
            dtype=np.int8,
            shape=(membership_function_count,),
            elements=st.sampled_from([0, 1]),
        )
    )

    raw_bounds = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(membership_function_count, 4),
            elements=st.integers(min_value=-200, max_value=200).map(
                lambda n: n * 0.05
            ),
        )
    )
    membership_function_params = np.sort(raw_bounds, axis=1)

    antecedent_map = draw(
        hnp.arrays(
            dtype=np.intp,
            shape=(rules_count, inputs_count),
            elements=st.integers(
                min_value=0, max_value=membership_function_count - 1
            ),
        )
    )
    antecedent_active = draw(
        hnp.arrays(
            dtype=bool,
            shape=(rules_count, inputs_count),
            elements=st.booleans(),
        )
    )
    coefficients = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(rules_count, inputs_count),
            elements=st.integers(min_value=-100, max_value=100).map(
                lambda n: n * 0.05
            ),
        )
    )
    offsets = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(rules_count,),
            elements=st.integers(min_value=-200, max_value=200).map(
                lambda n: n * 0.05
            ),
        )
    )
    masks = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(rules_count,),
            elements=st.sampled_from([0.0, 0.25, 0.5, 1.0, 2.0]),
        )
    )
    fallback_default = draw(
        st.integers(min_value=-200, max_value=200).map(lambda n: n * 0.25)
    )
    inputs_batch = draw(
        hnp.arrays(
            dtype=np.float64,
            shape=(batch_size, inputs_count),
            elements=st.integers(min_value=-240, max_value=240).map(
                lambda n: n * 0.05
            ),
        )
    )

    engine = TSKInferenceEngine(
        rules_count=rules_count,
        inputs_count=inputs_count,
        antecedent_map=antecedent_map,
        membership_function_types=membership_function_types,
        membership_function_params=membership_function_params,
        coefficients=coefficients,
        offsets=offsets,
        activation_masks=masks,
        antecedent_active=antecedent_active,
    )
    return engine, inputs_batch, fallback_default


@given(data=_engine_and_inputs())
@settings(max_examples=_MAX_EXAMPLES, deadline=None)
def test_infer_matches_infer_batch_property(
    data: tuple[TSKInferenceEngine, npt.NDArray[np.float64], float],
) -> None:
    engine, inputs_batch, fallback_default = data
    batch_results = engine.infer_batch(
        inputs_batch,
        fallback_default=fallback_default,
    )
    assert batch_results.shape == (inputs_batch.shape[0],)
    assert batch_results.dtype == np.float64

    for row_index in range(inputs_batch.shape[0]):
        row_list = [
            float(value)  # pyright: ignore[reportAny]
            for value in inputs_batch[row_index]  # pyright: ignore[reportAny]
        ]
        single_result = engine.infer(
            row_list,
            fallback_default=fallback_default,
        )
        np.testing.assert_allclose(
            single_result,
            batch_results.item(row_index)
            if False
            else batch_results.item(row_index),
            rtol=1e-11,
            atol=1e-11,
        )
