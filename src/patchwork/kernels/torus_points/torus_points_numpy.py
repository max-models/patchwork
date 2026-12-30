"""The NumPy version of the ``torus_points`` kernel."""

import numpy as np


def torus_points(points: "float[:,:]", values: "float[:,:]", to_plane: int) -> None:
    """Write ``(x, y, z)`` of ``(R, Z, phi)``, or with ``to_plane`` the other way."""
    with np.errstate(invalid="ignore"):
        if to_plane:
            x, y, height = points
            turn = 2.0 * np.pi
            angle = np.mod(np.arctan2(-y, x), turn)
            values[0], values[1] = np.hypot(x, y), height
            values[2] = np.where(angle >= turn, 0.0, angle)
        else:
            radius, height, angle = points
            values[0], values[1] = radius * np.cos(angle), -radius * np.sin(angle)
            values[2] = height
