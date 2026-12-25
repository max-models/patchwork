"""Patchwork rows of the AMReX EB cut-cell comparison (`RESULTS.md`)."""

from __future__ import annotations

import numpy as np
from simgeometry import Circle, Sphere

from patchwork import AMRHierarchy, CutCellOperator, Dirichlet

FACES2 = ("x_lower", "x_upper", "y_lower", "y_upper")
FACES3 = FACES2 + ("z_lower", "z_upper")


def exact2(x, y):
    """Exact 2D solution of the manufactured problem."""
    return np.sin(np.pi * x) * np.sin(np.pi * y) + 0.3 * (x + 0.2 * y)


def source2(x, y):
    """2D source of the manufactured problem."""
    return 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def exact3(x, y, z):
    """Exact 3D solution of the manufactured problem."""
    return np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z) + 0.3 * (
        x + 0.2 * y + 0.1 * z
    )


def source3(x, y, z):
    """3D source of the manufactured problem."""
    return 3.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)


def run(dim: int, n: int) -> None:
    """Print one patchwork row for ``dim`` and ``n``."""
    if dim == 2:
        mesh = AMRHierarchy(base_shape=(n, n))
        body = Circle((0.5, 0.5), 0.25)
        operator = CutCellOperator(
            mesh,
            body=body,
            boundary=Dirichlet(exact2),
            faces={face: Dirichlet(exact2) for face in FACES2},
        )
        solution = operator.solve(source2)
        exact = exact2
    else:
        mesh = AMRHierarchy(base_shape=(n, n, n))
        body = Sphere((0.5, 0.5, 0.5), 0.25)
        operator = CutCellOperator(
            mesh,
            body=body,
            boundary=Dirichlet(exact3),
            faces={face: Dirichlet(exact3) for face in FACES3},
        )
        solution = operator.solve(source3)
        exact = exact3
    fluid = operator.fluid
    centroids = operator.geometry.centroids[fluid]
    volume = operator.geometry.fluid_volume[fluid]
    error = solution[fluid] - exact(*centroids.T)
    l2 = float(np.sqrt(np.sum(error**2 * volume) / volume.sum()))
    maximum = float(np.max(np.abs(error)))
    print(
        f"PATCHWORK dim={dim} n={n} l2={l2:.6e} max={maximum:.6e} "
        f"vol={volume.sum():.12f}"
    )


if __name__ == "__main__":
    for n in (16, 32, 64):
        run(2, n)
    for n in (8, 16, 32):
        run(3, n)
