from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .base import load_demo_config
from .parsers import (
    parse_non_negative_float,
    parse_non_negative_int,
    parse_positive_int,
)

if TYPE_CHECKING:
    import os

    from .base import DemoConfig


@dataclass(frozen=True)
class DemoArgs:
    history_parquet: Path
    scenarios_path: Path
    controller_name: str
    realtime_multiplier: float | None = None
    frame_skip: int | None = None
    generation: int | None = None


def get_demo_config(
    baseline: DemoConfig | None = None,
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> DemoArgs:
    if baseline is None:
        baseline = load_demo_config(config_path)

    parser = argparse.ArgumentParser(
        description=(
            "Run a visual demo of a selected individual on deterministic "
            + "scenarios."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    _ = parser.add_argument(
        "--history-parquet",
        type=str,
        required=True,
        help="Path to HistoryLogger Parquet file containing HallOfFame "
        + "snapshots",
    )
    _ = parser.add_argument(
        "--scenarios-path",
        type=str,
        default=str(baseline.scenarios_path),
        help="Path to JSON file containing demo scenarios",
    )
    _ = parser.add_argument(
        "--realtime-multiplier",
        type=parse_non_negative_float,
        default=baseline.realtime_multiplier,
        help="Simulation speed multiplier for visual playback",
    )
    _ = parser.add_argument(
        "--frame-skip",
        type=parse_positive_int,
        default=baseline.frame_skip,
        help="Render every Nth simulation frame",
    )
    _ = parser.add_argument(
        "--controller-name",
        type=str,
        default=baseline.controller_name,
        help="Display name assigned to the demo controller",
    )
    _ = parser.add_argument(
        "--generation",
        type=parse_non_negative_int,
        default=None,
        help=(
            "Target generation to select from (defaults to the latest "
            + "generation)"
        ),
    )

    namespace = parser.parse_args()

    history_parquet_str: str = (  # pyright: ignore[reportAny]
        namespace.history_parquet
    )
    scenarios_path_str: str = (  # pyright: ignore[reportAny]
        namespace.scenarios_path
    )
    realtime_multiplier: float | None = (  # pyright: ignore[reportAny]
        namespace.realtime_multiplier
    )
    frame_skip: int | None = namespace.frame_skip  # pyright: ignore[reportAny]
    controller_name: str = (  # pyright: ignore[reportAny]
        namespace.controller_name
    )
    generation: int | None = namespace.generation  # pyright: ignore[reportAny]

    return DemoArgs(
        history_parquet=Path(history_parquet_str),
        scenarios_path=Path(scenarios_path_str),
        controller_name=controller_name,
        realtime_multiplier=realtime_multiplier,
        frame_skip=frame_skip,
        generation=generation,
    )
