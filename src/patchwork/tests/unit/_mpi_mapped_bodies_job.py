"""Run under ``mpirun -n N``: a body in a refined tokamak mesh, PETSc on N ranks against LU.

Also with the centered scheme and a tensor of a ratio of 1e6 (an LU on every rank).
"""

from __future__ import annotations

import numpy as np
from mpi4py import MPI

from patchwork import AMRHierarchy, CompositeNodes, EmbeddedDirichlet, NodalPoisson

world = MPI.COMM_WORLD
assert world.Get_size() > 1


def potential(comm, backend, ratio=1.0):
    mesh = AMRHierarchy((24, 24), ((0.0, 1.0),) * 2, map="tokamak", comm=comm)
    mesh.add_patch(level=1, box=((36, 48), (12, 24)))
    body = EmbeddedDirichlet(lambda p: np.hypot(p[0] - 3.34, p[1] + 0.68) < 0.26, 1.0)
    options = {}
    if ratio != 1.0:
        x = CompositeNodes(mesh).cell_centers[:, 0]
        b = np.stack((np.cos(x), np.sin(x)), axis=1)
        tensor = np.eye(2) + (ratio - 1.0) * b[:, :, None] * b[:, None, :]
        options = {"mass": "centered", "coefficient": tensor}
    solver = NodalPoisson(mesh, embedded=[body], backend=backend, **options)
    found = solver.solve(np.ones(solver.nodes.num_nodes))
    order = np.lexsort(np.round(solver.nodes.coordinates, 9).T)
    return solver.rows.size, found[order]


rows, parallel = potential(world, "petsc")
unknowns, serial = potential(MPI.COMM_SELF, "lu")
assert rows < unknowns  # split over the ranks
np.testing.assert_allclose(parallel, serial, atol=1.0e-6)
rows, parallel = potential(world, "auto", 1.0e6)
unknowns, serial = potential(MPI.COMM_SELF, "lu", 1.0e6)
assert rows < unknowns
np.testing.assert_allclose(parallel, serial, atol=1.0e-6)
if world.Get_rank() == 0:
    print("MPI_JOB_OK")
