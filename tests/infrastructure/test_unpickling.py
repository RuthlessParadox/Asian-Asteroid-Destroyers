from __future__ import annotations

import io
import pickle
import sys
from typing import TYPE_CHECKING, cast

import pytest

from asian_asteroid_destroyers.evokit import (
    DYNAMIC_FITNESS_PREFIX,
    DYNAMIC_INDIVIDUAL_PREFIX,
    Fitness,
    clear_fitness_cache,
    clear_individual_cache,
    get_clean_weight_string,
    get_fitness_class,
    get_individual_class,
)
from asian_asteroid_destroyers.infrastructure import MainHydratingUnpickler

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _clean_dynamic_caches() -> Iterator[None]:
    clear_individual_cache()
    clear_fitness_cache()
    yield
    clear_individual_cache()
    clear_fitness_cache()


def _unpickle_bytes(payload: bytes) -> object:
    return MainHydratingUnpickler(
        io.BytesIO(payload),
    ).load()  # pyright: ignore[reportAny]


def _build_main_global_ref_pickle(symbol_name: str) -> bytes:
    raw_name = symbol_name.encode("latin1")
    if b"\n" in raw_name:
        message = f"Symbol name cannot contain newlines: {symbol_name!r}"
        raise ValueError(message)
    return b"c__main__\n" + raw_name + b"\n."


def test_unpickles_dynamic_individual_when_missing_from_main() -> None:
    weights = (1.0, -0.5)
    individual_class = get_individual_class(weights)
    individual_instance = individual_class([0.25, 0.75])
    individual_instance.fitness.values = (10.0, -2.0)

    payload = pickle.dumps(individual_instance)
    clear_individual_cache()
    clear_fitness_cache()

    main_module = sys.modules["__main__"]
    expected_name = (
        f"{DYNAMIC_INDIVIDUAL_PREFIX}{get_clean_weight_string(weights)}"
    )
    assert expected_name == individual_class.__name__
    assert not hasattr(main_module, expected_name)

    restored = _unpickle_bytes(payload)

    assert isinstance(restored, list)
    assert list(
        restored,  # pyright: ignore[reportUnknownArgumentType]
    ) == [0.25, 0.75]
    assert (
        type(
            restored,  # pyright: ignore[reportUnknownArgumentType]
        ).__name__
        == expected_name
    )
    assert hasattr(main_module, expected_name)
    fitness = (  # pyright: ignore[reportAny]
        getattr(
            restored,  # pyright: ignore[reportUnknownArgumentType]
            "fitness",
        )
    )
    assert isinstance(fitness, Fitness)
    assert fitness.weights == weights
    assert fitness.values == (10.0, -2.0)


def test_unpickles_dynamic_fitness_when_missing_from_main() -> None:
    weights = (2.0, 0.5)
    fitness_class = get_fitness_class(weights)
    fitness_object = fitness_class((3.5, 1.5))

    payload = pickle.dumps(fitness_object)
    clear_fitness_cache()

    main_module = sys.modules["__main__"]
    expected_name = (
        f"{DYNAMIC_FITNESS_PREFIX}{get_clean_weight_string(weights)}"
    )
    assert expected_name == fitness_class.__name__
    assert not hasattr(main_module, expected_name)

    restored = _unpickle_bytes(payload)

    assert isinstance(restored, Fitness)
    assert restored.weights == weights
    assert restored.values == (3.5, 1.5)
    assert type(restored).__name__ == expected_name
    assert hasattr(main_module, expected_name)


def test_unpickles_nested_collection_with_shared_and_distinct_weights() -> (
    None
):
    weights_1 = (1.0, 1.0)
    weights_2 = (-1.0, 2.0)
    individual_1_class = get_individual_class(weights_1)
    individual_2_class = get_individual_class(weights_2)
    fitness_1_class = get_fitness_class(weights_1)

    nested = {
        "pair": (individual_1_class([1.0]), individual_1_class([2.0])),
        "other": [individual_2_class([3.0, 4.0]), fitness_1_class((5.0, 6.0))],
    }
    payload = pickle.dumps(nested)
    clear_individual_cache()
    clear_fitness_cache()

    restored = _unpickle_bytes(payload)
    assert isinstance(restored, dict)

    pair = cast("tuple[object, object]", restored["pair"])
    assert type(pair[0]) is type(pair[1])
    assert (
        getattr(  # pyright: ignore[reportAny]
            type(pair[0]),
            "fitness_type",
        ).weights
        == weights_1
    )

    other = cast(list[object], restored["other"])
    assert (
        getattr(  # pyright: ignore[reportAny]
            type(other[0]),
            "fitness_type",
        ).weights
        == weights_2
    )
    restored_other_fitness_1 = other[1]
    assert isinstance(restored_other_fitness_1, Fitness)
    assert restored_other_fitness_1.weights == weights_1
    assert restored_other_fitness_1.values == (5.0, 6.0)


def test_existing_attribute_on_main_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    weights = (1.0,)
    dynamic_class = get_individual_class(weights)
    sentinel_class = type(
        dynamic_class.__name__,
        (list,),
        {"from_sentinel": True},
    )
    sentinel_class.__module__ = "__main__"

    main_module = sys.modules["__main__"]
    monkeypatch.setattr(
        main_module,
        dynamic_class.__name__,
        sentinel_class,
        raising=False,
    )

    payload = _build_main_global_ref_pickle(dynamic_class.__name__)
    resolved = _unpickle_bytes(payload)

    assert resolved is sentinel_class
    assert getattr(main_module, dynamic_class.__name__) is sentinel_class


@pytest.mark.parametrize("protocol", [2, pickle.HIGHEST_PROTOCOL])
def test_supported_pickle_protocols(protocol: int) -> None:
    weights = (0.5, -1.5)
    individual_class = get_individual_class(weights)
    sample = individual_class([0.1, 0.2])

    payload = pickle.dumps(sample, protocol=protocol)
    clear_individual_cache()
    clear_fitness_cache()

    restored = _unpickle_bytes(payload)
    assert list(cast("list[float]", restored)) == [0.1, 0.2]
    assert (
        getattr(  # pyright: ignore[reportAny]
            type(restored),
            "fitness_type",
        ).weights
        == weights
    )


def test_non_dynamic_missing_main_symbol_raises_attribute_error() -> None:
    payload = _build_main_global_ref_pickle("UnrelatedMissingClassName")
    with pytest.raises(AttributeError):
        _ = _unpickle_bytes(payload)


@pytest.mark.parametrize(
    "bad_symbol_name",
    [
        f"{DYNAMIC_INDIVIDUAL_PREFIX}not_valid_hex_token",
        f"{DYNAMIC_FITNESS_PREFIX}not_valid_hex_token",
    ],
)
def test_malformed_dynamic_class_name_raises_unpickling_error_with_cause(
    bad_symbol_name: str,
) -> None:
    payload = _build_main_global_ref_pickle(bad_symbol_name)
    with pytest.raises(pickle.UnpicklingError) as exception_info:
        _ = _unpickle_bytes(payload)

    assert exception_info.value.__cause__ is not None
    assert isinstance(exception_info.value.__cause__, (ValueError, TypeError))


def test_unpickles_individual_after_fitness_cascade_and_recreation() -> None:
    weights = (1.0, -1.0)
    individual_class = get_individual_class(weights)
    sample = individual_class([0.25, 0.75])
    sample.fitness.values = (2.0, -1.0)

    payload = pickle.dumps(sample)
    clear_fitness_cache()
    _ = get_individual_class(weights)

    restored = _unpickle_bytes(payload)
    assert list(cast(list[float], restored)) == [0.25, 0.75]
