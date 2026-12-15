from __future__ import annotations

import math
from typing import TYPE_CHECKING

from asian_asteroid_destroyers.plotting import (
    is_seaborn_context,
    is_seaborn_palette,
    is_seaborn_style,
)

if TYPE_CHECKING:
    from asian_asteroid_destroyers.plotting import (
        SeabornContext,
        SeabornPalette,
        SeabornStyle,
    )


def require_non_empty_str(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> str:
    value = table.get(key)
    if not isinstance(value, str) or not value:
        raise TypeError(f"{key} in [{table_label}] must be a non-empty string")
    return value


def require_non_empty_str_list(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> list[str]:
    value = table.get(key)
    if (
        not isinstance(value, list)
        or not value
        or not all(
            isinstance(item, str) and item.strip()
            for item in value  # pyright: ignore[reportUnknownVariableType]
        )
    ):
        raise TypeError(
            f"{key} in [{table_label}] must be a list of non-empty strings"
        )
    return list(value)  # pyright: ignore[reportUnknownArgumentType]


def require_int(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> int:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} in [{table_label}] must be an integer")
    return value


def require_positive_int(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> int:
    parsed = require_int(table, key, table_label)
    if parsed <= 0:
        raise ValueError(
            f"{key} in [{table_label}] must be a positive integer, got: "
            + f"{parsed}"
        )
    return parsed


def require_non_negative_int(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> int:
    parsed = require_int(table, key, table_label)
    if parsed < 0:
        raise ValueError(
            f"{key} in [{table_label}] must be a non-negative integer, "
            + f"got: {parsed}"
        )
    return parsed


def require_float(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> float:
    value = table.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{key} in [{table_label}] must be a number")
    return float(value)


def require_positive_float(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> float:
    parsed = require_float(table, key, table_label)
    if parsed <= 0:
        raise ValueError(
            f"{key} in [{table_label}] must be a positive float, got: "
            + f"{parsed}"
        )
    return parsed


def require_probability(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> float:
    parsed = require_float(table, key, table_label)
    if not math.isfinite(parsed) or not (0.0 <= parsed <= 1.0):
        raise ValueError(
            f"{key} in [{table_label}] must be between 0.0 and 1.0 inclusive, "
            + f"got: {parsed}"
        )
    return parsed


def require_bool(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> bool:
    value = table.get(key)
    if not isinstance(value, bool):
        raise TypeError(f"{key} in [{table_label}] must be a boolean")
    return value


def require_seaborn_style(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> SeabornStyle:
    parsed = require_non_empty_str(table, key, table_label).strip().lower()
    if not is_seaborn_style(parsed):
        raise TypeError(f"{key} in [{table_label}] must be a seaborn style")
    return parsed


def require_seaborn_context(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> SeabornContext:
    parsed = require_non_empty_str(table, key, table_label).strip().lower()
    if not is_seaborn_context(parsed):
        raise TypeError(f"{key} in [{table_label}] must be a seaborn context")
    return parsed


def require_seaborn_palette(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> SeabornPalette:
    parsed = require_non_empty_str(table, key, table_label).strip().lower()
    if not is_seaborn_palette(parsed):
        raise TypeError(f"{key} in [{table_label}] must be a seaborn palette")
    return parsed


def optional_non_empty_str_list(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> list[str] | None:
    value = table.get(key)
    if value is None:
        return None
    if (
        not isinstance(value, list)
        or not value
        or not all(
            isinstance(item, str) and item.strip()
            for item in value  # pyright: ignore[reportUnknownVariableType]
        )
    ):
        raise TypeError(
            f"{key} in [{table_label}] must be a list of non-empty strings or "
            + "null"
        )
    return list(value)  # pyright: ignore[reportUnknownArgumentType]


def optional_int(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> int | None:
    value = table.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} in [{table_label}] must be an integer or null")
    return value


def optional_positive_int(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> int | None:
    parsed = optional_int(table, key, table_label)
    if parsed is None:
        return None
    if parsed <= 0:
        raise ValueError(
            f"{key} in [{table_label}] must be a positive integer or null, "
            + f"got: {parsed}"
        )
    return parsed


def optional_non_negative_int(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> int | None:
    parsed = optional_int(table, key, table_label)
    if parsed is None:
        return None
    if parsed < 0:
        raise ValueError(
            f"{key} in [{table_label}] must be a non-negative integer or "
            + f"null, got: {parsed}"
        )
    return parsed


def optional_float(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> float | None:
    value = table.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{key} in [{table_label}] must be a number or null")
    return float(value)


def optional_non_negative_float(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> float | None:
    parsed = optional_float(table, key, table_label)
    if parsed is None:
        return None
    if parsed < 0:
        raise ValueError(
            f"{key} in [{table_label}] must be a non-negative float or null, "
            + f"got: {parsed}"
        )
    return parsed


def optional_bool(
    table: dict[str, object],
    key: str,
    table_label: str,
) -> bool | None:
    value = table.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{key} in [{table_label}] must be a boolean or null")
    return value
