from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .parsers import parse_non_negative_float, parse_positive_int
from .toml_tables import load_tool_table
from .toml_values import (
    optional_non_negative_float,
    optional_positive_int,
    require_non_empty_str,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence


@dataclass(frozen=True)
class DemoPlaybackDefaults:
    individual_path: Path
    scenarios_path: Path
    controller_name: str
    realtime_multiplier: float | None = None
    frame_skip: int | None = None


@dataclass(frozen=True)
class DemoPlaybackArgs:
    individual_path: Path
    scenarios_path: Path
    controller_name: str
    realtime_multiplier: float | None = None
    frame_skip: int | None = None


def load_demo_playback_defaults(
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> DemoPlaybackDefaults:
    shared_table = load_tool_table(config_path, ("demo",))
    playback_table = load_tool_table(config_path, ("demo", "playback"))

    individual_path = require_non_empty_str(
        shared_table,
        "individual_path",
        "tool.demo",
    )
    scenarios_path = require_non_empty_str(
        shared_table,
        "scenarios_path",
        "tool.demo",
    )
    controller_name = require_non_empty_str(
        playback_table,
        "controller_name",
        "tool.demo.playback",
    )
    realtime_multiplier = optional_non_negative_float(
        playback_table,
        "realtime_multiplier",
        "tool.demo.playback",
    )
    frame_skip = optional_positive_int(
        playback_table,
        "frame_skip",
        "tool.demo.playback",
    )

    return DemoPlaybackDefaults(
        individual_path=Path(individual_path),
        scenarios_path=Path(scenarios_path),
        controller_name=controller_name,
        realtime_multiplier=realtime_multiplier,
        frame_skip=frame_skip,
    )


def _build_parser(defaults: DemoPlaybackDefaults) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a visual demo of a saved individual on deterministic "
            + "scenarios."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    _ = parser.add_argument(
        "--individual-path",
        type=str,
        default=str(defaults.individual_path),
        help="Path to JSON file containing a saved demo individual",
    )
    _ = parser.add_argument(
        "--scenarios-path",
        type=str,
        default=str(defaults.scenarios_path),
        help="Path to JSON file containing deterministic demo scenarios",
    )
    _ = parser.add_argument(
        "--controller-name",
        type=str,
        default=defaults.controller_name,
        help="Display name assigned to the demo controller",
    )
    _ = parser.add_argument(
        "--realtime-multiplier",
        type=parse_non_negative_float,
        default=defaults.realtime_multiplier,
        help="Simulation speed multiplier for visual playback",
    )
    _ = parser.add_argument(
        "--frame-skip",
        type=parse_positive_int,
        default=defaults.frame_skip,
        help="Render every Nth simulation frame",
    )
    return parser


def get_demo_playback_args(
    baseline: DemoPlaybackDefaults | None = None,
    config_path: str | os.PathLike[str] = "pyproject.toml",
    argv: Sequence[str] | None = None,
) -> DemoPlaybackArgs:
    resolved_defaults = (
        baseline
        if baseline is not None
        else load_demo_playback_defaults(config_path)
    )
    parser = _build_parser(resolved_defaults)
    namespace = parser.parse_args(args=argv)

    individual_path_str: str = (  # pyright: ignore[reportAny]
        namespace.individual_path
    )
    scenarios_path_str: str = (  # pyright: ignore[reportAny]
        namespace.scenarios_path
    )
    controller_name: str = (  # pyright: ignore[reportAny]
        namespace.controller_name
    )
    realtime_multiplier: float | None = (  # pyright: ignore[reportAny]
        namespace.realtime_multiplier
    )
    frame_skip: int | None = namespace.frame_skip  # pyright: ignore[reportAny]

    return DemoPlaybackArgs(
        individual_path=Path(individual_path_str),
        scenarios_path=Path(scenarios_path_str),
        controller_name=controller_name,
        realtime_multiplier=realtime_multiplier,
        frame_skip=frame_skip,
    )
