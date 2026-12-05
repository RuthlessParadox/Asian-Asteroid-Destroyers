from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import tomli

if TYPE_CHECKING:
    import os


@dataclass(frozen=True)
class EvolutionConfig:
    generations: int
    population_size: int
    save_interval: int
    cx_pb: float
    mut_pb: float
    scenarios_path: Path


@dataclass(frozen=True)
class DemoConfig:
    scenarios_path: Path
    controller_name: str
    realtime_multiplier: float | None = None
    frame_skip: int | None = None


def _read_tool_table(
    config_path: str | os.PathLike[str],
    section_name: str,
) -> dict[str, object]:
    resolved_path = Path(config_path)
    if not resolved_path.is_file():
        raise FileNotFoundError(
            f"Required configuration file missing: {resolved_path}"
        )

    with open(resolved_path, "rb") as file:
        toml_data = tomli.load(file)

    tool_table: dict[str, object] = (  # pyright: ignore[reportAny]
        toml_data.get("tool", {})
    )
    section_table = cast(dict[str, object], tool_table.get(section_name, {}))
    if not section_table:
        raise KeyError(
            f"Missing required [tool.{section_name}] table in {resolved_path}"
        )
    return section_table


def load_evolution_config(
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> EvolutionConfig:
    evolution_table = _read_tool_table(config_path, "evolution")

    generations = evolution_table["generations"]
    if not isinstance(generations, int):
        raise TypeError("generations in pyproject.toml must be an integer")

    population_size = evolution_table["population_size"]
    if not isinstance(population_size, int):
        raise TypeError("population_size in pyproject.toml must be an integer")

    save_interval = evolution_table["save_interval"]
    if not isinstance(save_interval, int):
        raise TypeError("save_interval in pyproject.toml must be an integer")

    cx_pb = evolution_table["cx_pb"]
    if not isinstance(cx_pb, float):
        raise TypeError("cx_pb in pyproject.toml must be a float")

    mut_pb = evolution_table["mut_pb"]
    if not isinstance(mut_pb, float):
        raise TypeError("mut_pb in pyproject.toml must be a float")

    scenarios_path = evolution_table["scenarios_path"]
    if not isinstance(scenarios_path, str):
        raise TypeError("scenarios_path in pyproject.toml must be a string")

    return EvolutionConfig(
        generations=generations,
        population_size=population_size,
        save_interval=save_interval,
        cx_pb=cx_pb,
        mut_pb=mut_pb,
        scenarios_path=Path(scenarios_path),
    )


def load_demo_config(
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> DemoConfig:
    demo_table = _read_tool_table(config_path, "demo")

    scenarios_path = demo_table["scenarios_path"]
    if not isinstance(scenarios_path, str) or not scenarios_path:
        raise TypeError(
            "scenarios_path in [tool.demo] must be a non-empty string"
        )

    controller_name = demo_table["controller_name"]
    if not isinstance(controller_name, str) or not controller_name:
        raise TypeError(
            "controller_name in [tool.demo] must be a non-empty string"
        )

    raw_realtime_multiplier = demo_table.get("realtime_multiplier")
    if raw_realtime_multiplier is not None and not isinstance(
        raw_realtime_multiplier,
        (int, float),
    ):
        raise TypeError(
            "realtime_multiplier in [tool.demo] must be a number or null"
        )
    realtime_multiplier = (
        float(raw_realtime_multiplier)
        if raw_realtime_multiplier is not None
        else None
    )

    raw_frame_skip = demo_table.get("frame_skip")
    if raw_frame_skip is not None and (
        isinstance(raw_frame_skip, bool) or not isinstance(raw_frame_skip, int)
    ):
        raise TypeError("frame_skip in [tool.demo] must be an integer or null")

    return DemoConfig(
        scenarios_path=Path(scenarios_path),
        controller_name=controller_name,
        realtime_multiplier=realtime_multiplier,
        frame_skip=raw_frame_skip,
    )
