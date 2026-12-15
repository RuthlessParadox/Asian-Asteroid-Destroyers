import sys

import pytest

from asian_asteroid_destroyers.evokit import (
    clear_dynamic_namespace_cache,
    get_clean_weight_string,
)


def _make_dummy_type(name: str) -> type[object]:
    class _DynamicDummy:
        pass

    _DynamicDummy.__name__ = name
    return _DynamicDummy


def _cleanup_attributes(module: object, attribute_names: list[str]) -> None:
    for attribute_name in attribute_names:
        if hasattr(module, attribute_name):
            delattr(module, attribute_name)


def test_clears_cache_and_deletes_matching_main_module_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_module = sys.modules["__main__"]
    prefix = "DynamicTest_"
    keys: list[tuple[float, ...]] = [(1.0, -0.5), (+2.25, 0.0)]
    cache: dict[tuple[float, ...], type[object]] = {}

    expected_attribute_names: list[str] = []
    for key in keys:
        attribute_name = f"{prefix}{get_clean_weight_string(key)}"
        expected_attribute_names.append(attribute_name)
        dummy_class = _make_dummy_type(attribute_name)
        cache[key] = dummy_class
        setattr(main_module, attribute_name, dummy_class)

    unrelated_attribute = "unrelated_test_sentinel"
    monkeypatch.setattr(
        main_module,
        unrelated_attribute,
        "keep_me",
        raising=False,
    )

    try:
        clear_dynamic_namespace_cache(cache, prefix)

        assert cache == {}
        for attribute_name in expected_attribute_names:
            assert not hasattr(main_module, attribute_name)
        assert getattr(main_module, unrelated_attribute) == "keep_me"
    finally:
        _cleanup_attributes(main_module, expected_attribute_names)


def test_preserves_other_prefix_and_other_weight_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_module = sys.modules["__main__"]
    target_key: tuple[float, ...] = (1.0,)
    other_weight_key: tuple[float, ...] = (-1.0,)

    target_attribute = f"PrefixA_{get_clean_weight_string(target_key)}"
    other_prefix_attribute = f"PrefixB_{get_clean_weight_string(target_key)}"
    other_weight_attribute = (
        f"PrefixA_{get_clean_weight_string(other_weight_key)}"
    )

    target_class = _make_dummy_type(target_attribute)
    cache: dict[tuple[float, ...], type[object]] = {target_key: target_class}
    setattr(main_module, target_attribute, target_class)

    monkeypatch.setattr(
        main_module,
        other_prefix_attribute,
        _make_dummy_type(other_prefix_attribute),
        raising=False,
    )
    monkeypatch.setattr(
        main_module,
        other_weight_attribute,
        _make_dummy_type(other_weight_attribute),
        raising=False,
    )

    try:
        clear_dynamic_namespace_cache(cache, "PrefixA_")

        assert cache == {}
        assert not hasattr(main_module, target_attribute)
        assert hasattr(main_module, other_prefix_attribute)
        assert hasattr(main_module, other_weight_attribute)
    finally:
        _cleanup_attributes(main_module, [target_attribute])


@pytest.mark.parametrize(
    ("weights", "prefix"),
    [
        pytest.param((0.5,), "DynamicTest_", id="single_positive_float"),
        pytest.param((-0.5,), "DynamicTest_", id="single_negative_float"),
        pytest.param(
            (+1.5, -2.25),
            "DynamicTest_",
            id="signed_and_multi_weights",
        ),
        pytest.param((1.0, -1.0), "", id="empty_prefix"),
        pytest.param((), "DynamicTest_", id="empty_weight_tuple"),
    ],
)
def test_handles_weight_formats_and_empty_prefix(
    weights: tuple[float, ...],
    prefix: str,
) -> None:
    main_module = sys.modules["__main__"]
    attribute_name = f"{prefix}{get_clean_weight_string(weights)}"
    dummy_class = _make_dummy_type(attribute_name)
    cache: dict[tuple[float, ...], type[object]] = {weights: dummy_class}
    setattr(main_module, attribute_name, dummy_class)

    try:
        clear_dynamic_namespace_cache(cache, prefix)

        assert cache == {}
        assert not hasattr(main_module, attribute_name)
    finally:
        _cleanup_attributes(main_module, [attribute_name])


def test_skips_missing_main_module_attribute_and_still_clears_cache() -> None:
    main_module = sys.modules["__main__"]
    prefix = "DynamicTest_"
    present_key: tuple[float, ...] = (1.0,)
    missing_key: tuple[float, ...] = (-2.0,)

    present_attribute = f"{prefix}{get_clean_weight_string(present_key)}"
    missing_attribute = f"{prefix}{get_clean_weight_string(missing_key)}"

    if hasattr(main_module, missing_attribute):
        delattr(main_module, missing_attribute)

    present_class = _make_dummy_type(present_attribute)
    setattr(main_module, present_attribute, present_class)

    cache: dict[tuple[float, ...], type[object]] = {
        present_key: present_class,
        missing_key: _make_dummy_type(missing_attribute),
    }

    try:
        clear_dynamic_namespace_cache(cache, prefix)

        assert cache == {}
        assert not hasattr(main_module, present_attribute)
        assert not hasattr(main_module, missing_attribute)
    finally:
        _cleanup_attributes(
            main_module,
            [present_attribute, missing_attribute],
        )


def test_empty_cache_is_safe_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    main_module = sys.modules["__main__"]
    sentinel_attribute = "untouched_attribute"
    monkeypatch.setattr(main_module, sentinel_attribute, 123, raising=False)
    cache: dict[tuple[float, ...], type[object]] = {}

    clear_dynamic_namespace_cache(cache, "DynamicTest_")

    assert cache == {}
    assert getattr(main_module, sentinel_attribute) == 123
