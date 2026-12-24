from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Final

from asian_asteroid_destroyers.evaluation import OpponentSpec

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

    from typing_extensions import TypeIs

POOL_DIRECTORY_NAME = "opponent_pools"


def _validate_pool_epoch(epoch: int) -> int:
    if isinstance(epoch, bool) or epoch < 0:
        raise ValueError(
            f"Pool epoch must be a non-negative int, got {epoch!r}."
        )
    return epoch


def pool_epoch_path(directory: str | os.PathLike[str], epoch: int) -> Path:
    validated_epoch = _validate_pool_epoch(epoch)
    return Path(directory) / f"pool_epoch_{validated_epoch:04d}.pkl.gz"


def require_opponent_pool_epoch(
    directory: str | os.PathLike[str],
    epoch: int,
) -> Path:
    target = pool_epoch_path(directory, epoch)
    if not target.is_file():
        raise FileNotFoundError(
            f"Missing opponent pool snapshot for epoch {epoch}: {target}"
        )
    return target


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
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    _ = tmp_path.replace(target)
    return target


def _is_valid_pool_payload(
    payload: object,
) -> TypeIs[tuple[OpponentSpec, ...]]:
    if not isinstance(payload, tuple) or not payload:
        return False
    return all(
        isinstance(item, OpponentSpec)
        for item in payload  # pyright: ignore[reportUnknownVariableType]
    )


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
        validated_epoch = _validate_pool_epoch(epoch)
        if (
            validated_epoch == self._cached_epoch
            and self._cached_pool is not None
        ):
            return self._cached_pool
        path = pool_epoch_path(self._directory, validated_epoch)
        with gzip.open(path, "rb") as handle:
            loaded_pool: object = (  # pyright: ignore[reportAny]
                pickle.load(handle)
            )
        if not _is_valid_pool_payload(loaded_pool):
            raise ValueError(f"Invalid opponent pool snapshot at {path}.")
        self._cached_epoch = validated_epoch
        self._cached_pool = loaded_pool
        return loaded_pool
