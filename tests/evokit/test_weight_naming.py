import pytest

from asian_asteroid_destroyers.evokit import get_clean_weight_string


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        pytest.param((), "", id="empty-tuple"),
        pytest.param((0.0,), "0_0", id="single-zero"),
        pytest.param((-0.0,), "neg0_0", id="single-negative-zero"),
        pytest.param((0.5,), "0_5", id="single-positive-fraction"),
        pytest.param((-0.25,), "neg0_25", id="single-negative-fraction"),
        pytest.param((1.0,), "1_0", id="single-whole-float"),
        pytest.param((-2.0,), "neg2_0", id="single-negative-whole-float"),
        pytest.param(
            (1.0, -0.5, 0.0, 2.75),
            "1_0_neg0_5_0_0_2_75",
            id="multiple-mixed-weights",
        ),
        pytest.param((1e-4,), "0_0001", id="small-decimal-notation"),
        pytest.param(
            (1e-5,),
            "1eneg05",  # type: ignore[SpellCheckingInspection]
            id="scientific-notation-negative-exponent",
        ),
        pytest.param(
            (1e16,),
            "1epos16",
            id="scientific-notation-positive-exponent",
        ),
        pytest.param(
            (-1e-5, 0.25),
            "neg1eneg05_0_25",
            id="negative-scientific-and-decimal-tuple",
        ),
    ],
)
def test_get_clean_weight_string_formats_weights(
    weights: tuple[float, ...],
    expected: str,
) -> None:
    assert get_clean_weight_string(weights) == expected


def test_get_clean_weight_string_preserves_order() -> None:
    assert get_clean_weight_string((0.1, 0.2)) != get_clean_weight_string(
        (0.2, 0.1)
    )


@pytest.mark.parametrize(
    "weights",
    [
        (0.0, 1.0, -1.0),
        (0.123456, -99.99, 1e-5, 1e16),
    ],
)
def test_get_clean_weight_string_produces_identifier_safe_characters(
    weights: tuple[float, ...],
) -> None:
    result = get_clean_weight_string(weights)
    assert "." not in result
    assert "-" not in result
    assert "+" not in result
    assert f"DynamicClass_{result}".isidentifier()
