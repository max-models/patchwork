"""Run under ``mpirun -n N``: ``auto`` solves a strongly anisotropic problem on several ranks."""

from __future__ import annotations

import numpy as np
from mpi4py import MPI

from patchwork import AMRHierarchy, ColellaMap, NodalPoisson

from test_centered_scheme import X_POINT, _along_contours  # isort: skip


def solved(comm, backend, name, ratio):
    """Heat along flux surfaces with an X-point, on a refined or a mapped mesh."""
    cells = 48 if name == "tokamak" else 64
    maps = {"mapped": ColellaMap(2, 0.05), "tokamak": "tokamak"}
    mesh = AMRHierarchy((cells,) * 2, ((0.0, 1.0),) * 2, map=maps.get(name), comm=comm)
    if name == "refined":
        mesh.add_patch(level=1, box=((32, 96), (32, 96)))
    solver = NodalPoisson(mesh, mass="centered", backend=backend)
    centers = solver.nodes.cell_centers.T - 0.5
    tensor = _along_contours(X_POINT, centers, ratio)
    solver.set_coefficient(tensor)
    potential = solver.solve(np.cos(solver.nodes.coordinates.sum(axis=1)))
    order = np.lexsort(np.round(solver.nodes.coordinates, 9).T)
    return potential[order], solver


world = MPI.COMM_WORLD
for name in ("refined", "mapped", "tokamak"):
    for ratio in (1.0, 1.0e6):
        expected, _ = solved(MPI.COMM_SELF, "lu", name, ratio)
        found, solver = solved(world, "auto", name, ratio)
        exact = "LU on every rank" in solver.backend.reason
        assert exact == (ratio > 10.0 and world.Get_size() > 1), solver.backend.reason
        np.testing.assert_allclose(found, expected, atol=1e-6 * np.abs(expected).max())
if world.Get_rank() == 0:
    print("MPI_JOB_OK")
