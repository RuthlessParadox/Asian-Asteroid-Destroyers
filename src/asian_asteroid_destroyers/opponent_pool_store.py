from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    from asian_asteroid_destroyers.chromosomes import ControllerChromosome

__all__ = [
    "CachedOpponentPoolLoader",
    "OpponentSpec",
    "pool_epoch_path",
    "write_opponent_pool_epoch",
]


class OpponentSpec(NamedTuple):
    kind: Literal["heuristic", "chromosome"]
    chromosome: ControllerChromosome | None = None
    label: str = "opponent"


def pool_epoch_path(directory: str | os.PathLike[str], epoch: int) -> Path:
    if epoch < 0:
        raise ValueError(f"Pool epoch must be non-negative, got {epoch}.")
    return Path(directory) / f"pool_epoch_{epoch:04d}.pkl.gz"


def write_opponent_pool_epoch(
    directory: str | os.PathLike[str],
    epoch: int,
    pool: Sequence[OpponentSpec],
) -> Path:
    if not pool:
        raise ValueError("Opponent pool cannot be empty.")
    target = pool_epoch_path(directory, epoch)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".pkl.gz.tmp")
    payload = tuple(pool)
    with gzip.open(tmp_path, "wb") as handle:
        pickle.dump(payload, handle)
    _ = tmp_path.replace(target)
    return target


class CachedOpponentPoolLoader:
    """Worker-local cache so each worker reloads only when `epoch` changes."""

    __slots__: tuple[str, ...] = (
        "_directory",
        "_cached_epoch",
        "_cached_pool",
    )
    _directory: Final[Path]
    _cached_epoch: int
    _cached_pool: tuple[OpponentSpec, ...] | None

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self._directory = Path(directory)
        self._cached_epoch = -1
        self._cached_pool = None

    def load(self, epoch: int) -> tuple[OpponentSpec, ...]:
        if epoch == self._cached_epoch and self._cached_pool is not None:
            return self._cached_pool
        path = pool_epoch_path(self._directory, epoch)
        with gzip.open(path, "rb") as handle:
            loaded_pool: object = (  # pyright: ignore[reportAny]
                pickle.load(handle)
            )
        if not isinstance(loaded_pool, tuple) or not loaded_pool:
            raise ValueError(f"Invalid opponent pool snapshot at {path}.")
        self._cached_epoch = epoch
        self._cached_pool = loaded_pool
        return loaded_pool  # pyright: ignore[reportUnknownVariableType]
