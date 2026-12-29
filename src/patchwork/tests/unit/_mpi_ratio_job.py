"""Different ratios per axis and level on several ranks: ``mpirun -n N python _mpi_ratio_job.py``.

Every rank builds the same mesh alone (on ``MPI.COMM_SELF``) as well: the halos, the
restriction, a regrid, the deposit and the interpolation on all ranks together must give
its values. Prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy

WORLD = MPI.COMM_WORLD
CASES = [
    ((16,), [2, 4]),
    ((16, 12), (2, 1)),
    ((16, 12), (4, 2)),
    ((16, 12), [(2, 1), (1, 2)]),
    ((8, 8, 6), [(1, 2, 2), (2, 1, 1)]),
]


def tags(mesh, centre: float) -> dict[int, np.ndarray]:
    """Cells of levels 0 and 1 near a point."""
    found = {}
    for level, radius in ((0, 0.25), (1, 0.12)):
        points = np.meshgrid(
            *((np.arange(n) + 0.5) / n - centre for n in mesh.level_shape(level)),
            indexing="ij",
        )
        found[level] = sum(x**2 for x in points) < radius**2
    return found


def fill(mesh, name: str) -> None:
    """Random values, the same on any number of ranks (on this rank's cells)."""
    for number, patch in enumerate(mesh.patches):
        if patch.is_local:
            array = patch.field(name)
            whole = np.random.default_rng(number).random(array.layout.shape)
            here = tuple(slice(lo, hi) for lo, hi in array.layout.index_bounds)
            array.local[...] = whole[here]


def results(comm, shape, ratio, placement: str, periodic: bool) -> list[np.ndarray]:
    """What the mesh gives on ``comm``, gathered on all of its ranks."""
    mesh = AMRHierarchy(
        shape,
        refinement_ratio=ratio,
        comm=comm,
        placement=placement,
        periodic=(periodic,) * len(shape),
    )
    mesh.allocate_field("u", halo=2)
    mesh.allocate_field("q", halo=2, centering="node")
    mesh = mesh.regrid(tags(mesh, 0.45), max_patch_size=8)
    assert mesh.max_level == 2
    found = []
    for name in ("u", "q"):
        fill(mesh, name)
        mesh.restrict(name)
        mesh.exchange_halos(name)
    # the halos feed the new patches
    mesh = mesh.regrid(tags(mesh, 0.6), max_patch_size=8)
    mesh.exchange_halos("u")
    found += [mesh.gather(patch, "u") for patch in mesh.patches]
    rng = np.random.default_rng(4)
    points, charge = rng.random((len(shape), 600)), rng.random(600)
    owner = mesh.owner(*points, name="q")
    mine = owner == comm.Get_rank()
    mesh.deposit(*points[:, mine], charge[mine], "q")
    mesh.accumulate_halos("q")
    found += [mesh.gather(patch, "q") for patch in mesh.patches]
    fill(mesh, "q")
    mesh.exchange_halos("q")
    values = np.zeros(600)
    values[mine] = mesh.interpolate(*points[:, mine], "q")
    found += [comm.allreduce(values, op=MPI.SUM), np.array(mesh.integral("u"))]
    return found


def main() -> None:
    """Compare every case and placement with the mesh on one rank."""
    for shape, ratio in CASES:
        for periodic in (False, True):
            alone = results(MPI.COMM_SELF, shape, ratio, "all", periodic)
            for placement in ("all", "balanced", "morton"):
                together = results(WORLD, shape, ratio, placement, periodic)
                for one, two in zip(alone, together, strict=True):
                    np.testing.assert_allclose(two, one, rtol=1e-12, atol=1e-13)
    if WORLD.Get_rank() == 0:
        print("MPI_JOB_OK")


if __name__ == "__main__":
    main()
