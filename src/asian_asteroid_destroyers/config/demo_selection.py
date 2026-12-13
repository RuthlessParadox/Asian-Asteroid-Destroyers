from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .parsers import parse_positive_int
from .toml_tables import load_tool_table
from .toml_values import optional_positive_int, require_non_empty_str

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence


@dataclass(frozen=True)
class DemoSelectionDefaults:
    scenarios_path: Path
    output_path: Path
    workers: int | None = None


@dataclass(frozen=True)
class DemoSelectionArgs:
    history_path: Path
    scenarios_path: Path
    output_path: Path
    workers: int | None = None


def load_demo_selection_defaults(
    config_path: str | os.PathLike[str] = "pyproject.toml",
) -> DemoSelectionDefaults:
    shared_table = load_tool_table(config_path, ("demo",))
    selector_table = load_tool_table(config_path, ("demo", "selector"))

    scenarios_path = require_non_empty_str(
        shared_table,
        "scenarios_path",
        "tool.demo",
    )
    output_path = require_non_empty_str(
        shared_table,
        "individual_path",
        "tool.demo",
    )
    workers = optional_positive_int(
        selector_table,
        "workers",
        "tool.demo.selector",
    )

    return DemoSelectionDefaults(
        scenarios_path=Path(scenarios_path),
        output_path=Path(output_path),
        workers=workers,
    )


def _build_parser(defaults: DemoSelectionDefaults) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select a zero-death high-hit individual from history and save it "
            + "for the demo."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    _ = parser.add_argument(
        "--history-path",
        type=str,
        required=True,
        help=(
            "Path to HistoryLogger Parquet file containing HallOfFame "
            + "snapshots"
        ),
    )
    _ = parser.add_argument(
        "--scenarios-path",
        type=str,
        default=str(defaults.scenarios_path),
        help="Path to JSON file containing deterministic demo scenarios",
    )
    _ = parser.add_argument(
        "--output-path",
        type=str,
        default=str(defaults.output_path),
        help="Path where the selected individual JSON artifact will be saved",
    )
    _ = parser.add_argument(
        "--workers",
        type=parse_positive_int,
        default=defaults.workers,
        help="Number of worker processes for headless candidate evaluation",
    )
    return parser


def get_demo_selection_args(
    baseline: DemoSelectionDefaults | None = None,
    config_path: str | os.PathLike[str] = "pyproject.toml",
    argv: Sequence[str] | None = None,
) -> DemoSelectionArgs:
    resolved_defaults = (
        baseline
        if baseline is not None
        else load_demo_selection_defaults(config_path)
    )
    parser = _build_parser(resolved_defaults)
    namespace = parser.parse_args(args=argv)

    history_path_str: str = (  # pyright: ignore[reportAny]
        namespace.history_path
    )
    scenarios_path_str: str = (  # pyright: ignore[reportAny]
        namespace.scenarios_path
    )
    output_path_str: str = namespace.output_path  # pyright: ignore[reportAny]
    workers: int | None = namespace.workers  # pyright: ignore[reportAny]

    return DemoSelectionArgs(
        history_path=Path(history_path_str),
        scenarios_path=Path(scenarios_path_str),
        output_path=Path(output_path_str),
        workers=workers,
    )
