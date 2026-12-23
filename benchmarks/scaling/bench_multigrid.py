"""Strong scaling of the multigrid split over the ranks (`DistributedMultigridBackend`).

A 3D box with two electrodes (plates with a round aperture, as in an ion extraction): the
time of the setup, of a new reaction (a Newton step's Jacobian), of a V-cycle and of a
solve, the slowest rank's, against `MultigridBackend` on every rank. Usage::

    OMP_NUM_THREADS=1 python benchmarks/scaling/bench_multigrid.py --serial
    OMP_NUM_THREADS=1 mpirun -n 4 python benchmarks/scaling/bench_multigrid.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    Dirichlet,
    DistributedMultigridBackend,
    EmbeddedDirichlet,
    MultigridBackend,
    Neumann,
    NodalPoisson,
)


def plate(x: float, radius: float, potential: float) -> EmbeddedDirichlet:
    """A plate at ``x`` with a round aperture about the axis ``y = z = 0``."""

    def inside(p: np.ndarray) -> np.ndarray:
        return (abs(p[0] - x) < 0.05) & (p[1] ** 2 + p[2] ** 2 > radius**2)

    return EmbeddedDirichlet(inside, potential)


def main() -> None:
    """Build, time, and print one line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, nargs=3, default=(120, 60, 60))
    parser.add_argument("--serial", action="store_true", help="MultigridBackend")
    parser.add_argument("--gathered", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    options = {"smoothing_steps": 1, "coarsest_unknowns": 30, "rtol": 1e-3}
    if args.serial:
        backend = MultigridBackend(smoother="gauss-seidel", **options)
    else:
        if args.gathered is not None:
            options["gathered_unknowns"] = args.gathered
        backend = DistributedMultigridBackend(**options)
    nx, ny, nz = args.cells
    mesh = AMRHierarchy(
        base_shape=(nx, ny, nz), bounds=((0.0, nx / ny), (0.0, 1.0), (0.0, nz / ny))
    )
    walls = {f: Neumann(0.0) for f in ("y_lower", "y_upper", "z_lower", "z_upper")}
    ends = {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(0.0)}

    def timed(work, repeats: int = args.repeats) -> float:
        best = np.inf
        for _ in range(repeats):
            comm.Barrier()
            start = time.perf_counter()
            work()
            best = min(best, comm.allreduce(time.perf_counter() - start, op=MPI.MAX))
        return best * 1e3

    solver = NodalPoisson(
        mesh,
        faces=walls | ends,
        embedded=[plate(0.5, 0.3, 1.0), plate(1.2, 0.4, 0.0)],
        backend=backend,
    )
    multigrid = solver.solver
    setup = timed(lambda: backend.setup(solver.system), 1)
    x = solver.nodes.coordinates[:, 0]
    weights = solver.volumes * 1e3 * np.exp(-((x / 0.3) ** 2))
    first = timed(lambda: multigrid.update_reaction(weights), 1)
    update = timed(lambda: multigrid.update_reaction(weights * np.random.rand()))
    b = solver.load @ np.exp(-x)
    cycle = timed(lambda: multigrid.cycle(b))
    solve = timed(lambda: multigrid.solve(b))
    if comm.Get_rank() == 0:
        print(
            f"{comm.Get_size():3d} ranks, {solver.unknowns.size} unknowns: "
            f"setup {setup:.0f} ms, first reaction {first:.0f}, reaction {update:.1f}, "
            f"cycle {cycle:.2f}, solve {solve:.1f} ({multigrid.iterations} iterations)",
            flush=True,
        )


if __name__ == "__main__":
    main()
