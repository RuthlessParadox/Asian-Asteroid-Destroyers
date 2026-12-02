def trim_angle(angle: float) -> float:
    """Clamps an arbitrary angle to the standard range of (-180.0, 180.0]."""
    wrapped = float((angle + 180.0) % 360.0 - 180.0)
    return wrapped + 360.0 if wrapped <= -180.0 else wrapped
