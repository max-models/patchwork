"""The matrix-free multigrid on a placed hierarchy; see test_stencil_multigrid.py.

Run under ``mpirun -n 2``: with a `CompositeNodes` every rank solves the whole system, and has the
solution of the LU. Prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, CompositeNodes, NodalPoisson
from patchwork.solvers.stencil_multigrid import StencilMultigrid

WORLD = MPI.COMM_WORLD


def main() -> None:
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        base_boxes=[((0, 8), (0, 16)), ((8, 16), (0, 16))],
        base_ranks=[0, 1],
        comm=WORLD,
    )
    mesh.add_patch(level=1, box=((8, 24), (8, 24)), ranks=1)
    nodes = CompositeNodes(mesh)
    solver = NodalPoisson(mesh, nodes=nodes, backend="multigrid")
    source = np.random.default_rng(1).random(nodes.num_nodes)
    found = solver.solve(source)
    expected = NodalPoisson(mesh, nodes=nodes, backend="lu").solve(source)
    good = isinstance(solver.solver, StencilMultigrid)
    good = good and np.abs(found - expected).max() <= 1e-8 * np.abs(expected).max()
    if not WORLD.allreduce(int(good), op=MPI.MIN):
        print(f"[rank {WORLD.Get_rank()}] FAILED", flush=True)
        WORLD.Abort(1)
    if WORLD.Get_rank() == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
