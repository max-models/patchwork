"""Solves on levels refined by a ratio per axis, on several ranks as on one.

Run by ``test_mpi.py``: ``mpirun -n N python _mpi_ratio_solvers_job.py``.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, CellOperator, NodalPoisson

WORLD = MPI.COMM_WORLD
CASES = (
    ((32, 24), (2, 1)),
    ((32, 24), (4, 2)),
    ((32, 24), (3, 2)),
    ((32, 24), [(2, 1), (1, 2)]),
    ((32, 24), [2, 3]),
)


def canonical(solver, values: np.ndarray) -> np.ndarray:
    """``values`` on the solver's nodes, in one lattice order on any number of ranks."""
    lattice = np.asarray(solver.nodes.lattice)
    return values[np.lexsort(lattice.T[::-1])]


def results(comm, shape, ratio) -> list[np.ndarray]:
    mesh = AMRHierarchy(shape, refinement_ratio=ratio, comm=comm)
    mesh.add_patch(1, [(n // 4, 3 * n // 4) for n in mesh.level_shape(1)])
    mesh.add_patch(2, [(3 * n // 8, 5 * n // 8) for n in mesh.level_shape(2)])
    rng = np.random.default_rng(2)
    points, charges = rng.random((2, 400)), rng.random(400)
    mine = slice(comm.Get_rank(), None, comm.Get_size())
    found = []
    for backend in ("lu", "multigrid", "distributed-multigrid", "auto"):
        solver = NodalPoisson(mesh, backend=backend)
        charge = solver.nodes.deposit(points[:, mine], charges[mine])
        found.append(canonical(solver, solver.solve(charge=comm.allreduce(charge))))
    # each rank keeps the charge of the nodes it owns
    nodes = solver.nodes
    part = nodes.deposit_owned(points[:, mine], charges[mine])
    found.append(canonical(solver, nodes.fetch(np.arange(nodes.num_nodes))(part)))
    for backend in ("lu", "auto"):
        found.append(CellOperator(mesh, backend=backend).solve(1.0))
    return found


def main() -> None:
    for shape, ratio in CASES:
        alone = results(MPI.COMM_SELF, shape, ratio)
        together = results(WORLD, shape, ratio)
        for one, two in zip(alone, together, strict=True):
            np.testing.assert_allclose(two, one, atol=1e-8 * np.abs(one).max())
    WORLD.Barrier()
    if WORLD.Get_rank() == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
