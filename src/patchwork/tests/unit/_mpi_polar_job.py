"""The deposit on polar splines from markers split over the ranks: what one rank gives.

Run under ``mpirun -n N``; the last rank has no markers. Prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import PolarSplines

WORLD = MPI.COMM_WORLD
SIZE, RANK = WORLD.Get_size(), WORLD.Get_rank()


def main() -> None:
    """Compare the deposit of all ranks with that of one."""
    rng = np.random.default_rng(0)
    markers = [np.sqrt(rng.uniform(0.0, 1.0, 900))]
    markers += [rng.uniform(0.0, 6.0, 900) for _ in range(2)]
    charges = rng.normal(size=900)
    cells, shape = (4, 8, 3), {"major_radius": 3.0, "toroidal": True}
    alone = PolarSplines(cells, **shape)
    split = PolarSplines(cells, **shape, comm=WORLD)
    share = max(SIZE - 1, 1)
    mine = np.flatnonzero(np.arange(900) % share == RANK)
    expected = alone.deposit(*markers, charges=charges, logical=True)
    found = split.deposit(
        *(m[mine] for m in markers), charges=charges[mine], logical=True
    )
    assert (mine.size == 0) == (RANK == SIZE - 1 and SIZE > 1)
    np.testing.assert_allclose(found, expected, atol=1e-12)
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK")


if __name__ == "__main__":
    main()
