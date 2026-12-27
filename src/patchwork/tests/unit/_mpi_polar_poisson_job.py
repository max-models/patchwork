"""One deposit, solve and gather on a torus of polar splines, the markers split over the ranks.

Run under ``mpirun -n N``: potential and field are those of one rank to 1e-12, and the
same on every rank. Prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import PolarPoisson, PolarSplines

WORLD = MPI.COMM_WORLD
SIZE, RANK = WORLD.Get_size(), WORLD.Get_rank()


def main() -> None:
    """Compare the cycle on all ranks with that on one."""
    rng = np.random.default_rng(0)
    markers = [np.sqrt(rng.uniform(0.0, 1.0, 900))]
    markers += [rng.uniform(0.0, 6.0, 900) for _ in range(2)]
    charges = rng.normal(size=900) / 900
    found = []
    for comm in (MPI.COMM_SELF, WORLD):
        splines = PolarSplines((4, 8, 5), major_radius=3.0, toroidal=True, comm=comm)
        mine = np.arange(comm.Get_rank(), 900, comm.Get_size())
        share = [m[mine] for m in markers]
        load = splines.deposit(*share, charges=charges[mine], logical=True)
        potential = PolarPoisson(splines).solve(charge=load)
        field = splines.gather_gradient(potential, *share, logical=True)
        whole = np.zeros((3, 900))
        whole[:, mine] = field
        found.append((potential, comm.allreduce(whole, op=MPI.SUM)))
    for one, split in zip(*found, strict=True):
        scale = np.abs(one).max()
        assert np.abs(split - one).max() < 1e-12 * scale
    first = WORLD.bcast(found[1][0], root=0)
    same = WORLD.allreduce(int(np.array_equal(first, found[1][0])), op=MPI.SUM)
    assert same == SIZE
    if RANK == 0:
        print("MPI_JOB_OK")


if __name__ == "__main__":
    main()
