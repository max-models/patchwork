"""The NumPy version of the ``map_points`` kernel: the formulas of the built-in maps."""

import numpy as np

from patchwork.kernels.core_disc_map.core_disc_map_numpy import core_disc_map


def _annulus(p, r, angle):
    return r * np.cos(angle), r * np.sin(angle)


def _colella(p, xi, eta):
    bump = p[0] * np.sin(2.0 * np.pi * xi) * np.sin(2.0 * np.pi * eta)
    return p[1] * (xi + bump), p[2] * (eta + bump)


def _core_disc(p, xi, eta):
    values = np.empty((2, xi.size))
    core_disc_map(np.stack([xi, eta]), values, np.empty((4, xi.size)), *p[:3])
    return values


def _square_ring(p, s, t):
    around = np.mod(t, 4.0)
    side = np.minimum(np.floor(np.where(np.isfinite(t), around, 0.0)), 3.0).astype(int)
    u = 2.0 * (around - side) - 1.0
    weight = np.where(s <= 1.0, 1.0 - s, s - 1.0)
    half = np.where(s <= 1.0, p[0], p[2])
    arc = (1.0 - weight) * p[1]
    across = arc * np.cos(np.pi / 4.0 * u) + weight * half
    along = arc * np.sin(np.pi / 4.0 * u) + weight * half * u
    return (
        p[3] + np.choose(side, [across, -along, -across, along]),
        p[4] + np.choose(side, [along, across, -along, -across]),
    )


def _miller(p, r, angle):
    sine = np.sin(angle)
    return p[0] + p[1] * r * np.cos(angle + p[3] * sine), p[2] * p[1] * r * sine


def _polar_disc(p, s, angle):
    num, degree = int(p[0]), int(p[1])
    circle = p[2 : 2 + 2 * num].reshape(2, num)
    rel = angle / (2.0 * np.pi / num)
    rel = rel - num * np.floor(rel / num)
    middle = np.floor(rel + 0.5) if degree == 2 else np.floor(rel)
    d = rel - middle
    e = 1.0 - d
    if degree == 2:
        weights = [0.5 * (0.5 - d) ** 2, 0.75 - d * d, 0.5 * (0.5 + d) ** 2]
    else:
        weights = [
            e**3 / 6.0,
            (3.0 * d**3 - 6.0 * d**2 + 4.0) / 6.0,
            (3.0 * e**3 - 6.0 * e**2 + 4.0) / 6.0,
            d**3 / 6.0,
        ]
    first = np.where(np.isfinite(middle), middle, 0.0).astype(int) - 1
    cosine, sine = (
        sum(w * row[(first + a) % num] for a, w in enumerate(weights)) for row in circle
    )
    return s * cosine, s * sine


#: In the order of ``KINDS``.
_FORMULAS = (_annulus, _colella, _core_disc, _square_ring, _miller, _polar_disc)


def map_points(
    positions: "float[:,:]",
    values: "float[:,:]",
    parameters: "float[:]",
    kind: int,
    shaped: int,
) -> None:
    """Write the physical points ``(2, N)`` of the logical ones."""
    with np.errstate(invalid="ignore"):
        x, y = _FORMULAS[kind](parameters[4:], positions[0], positions[1])
        if shaped:
            major, minor, elongation, triangularity = parameters[:4]
            x = major + minor * (x - triangularity * y * y)
            y = elongation * minor * y
    values[0], values[1] = x, y
