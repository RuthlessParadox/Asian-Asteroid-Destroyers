from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt


def trim_angle(angle: float) -> float:
    """Clamps an arbitrary angle to the standard range of (-180.0, 180.0]."""
    wrapped = float((angle + 180.0) % 360.0 - 180.0)
    return wrapped + 360.0 if wrapped <= -180.0 else wrapped


def trim_angle_array(
    angles: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Vectorized angle normalization mapping angles in degrees into `(-180.0, 180.0]`."""
    with np.errstate(invalid="ignore"):
        wrapped = ((angles + 180.0) % 360.0) - 180.0
        return np.where(wrapped <= -180.0, wrapped + 360.0, wrapped)
