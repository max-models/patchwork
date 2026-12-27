"""Deposit and gather on mapped hierarchies split over the ranks: what one rank gives.

Run under ``mpirun -n N``. On the annulus and on the tokamak section and torus, every rank
owns blocks of the base patch; the markers are migrated, deposited and gathered, in physical
and in logical coordinates, for spline degrees 1 to 3. Prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

import itertools

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, CompositeNodes

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
TURN = 2.0 * np.pi


def hierarchy(name: str, comm, boxed: bool) -> AMRHierarchy:
    """A refined mapped hierarchy; ``boxed`` splits its base into blocks of the ranks."""
    shape, bounds, periodic, fine = {
        "annulus": ((8, 16), ((1.0, 2.0), (0.0, TURN)), (False, True), ((4, 12),) * 2),
        "tokamak": ((12, 12), ((0.0, 1.0),) * 2, (False, False), ((8, 16),) * 2),
        "torus": (
            (6, 6, 8),
            ((0.0, 1.0), (0.0, 1.0), (0.0, TURN)),
            (False, False, True),
            ((4, 8),) * 3,
        ),
    }[name]
    given = {}
    if boxed:
        halves = [((0, n // 2), (n // 2, n)) for n in shape]
        boxes = list(itertools.product(*halves))
        given = {
            "base_boxes": boxes,
            "base_ranks": [i % comm.Get_size() for i in range(len(boxes))],
        }
    mesh = AMRHierarchy(
        shape,
        bounds,
        periodic=periodic,
        map="tokamak" if name == "torus" else name,
        comm=comm,
        **given,
    )
    mesh.add_patch(level=1, box=fine, ranks=comm.Get_size() - 1)
    mesh.allocate_field("q", centering="node", halo=2)
    return mesh


def main() -> None:
    """Compare every map and degree with a hierarchy on one rank alone."""
    for name in ("annulus", "tokamak", "torus"):
        whole = hierarchy(name, MPI.COMM_SELF, boxed=True)
        mesh = hierarchy(name, WORLD, boxed=True)
        rng = np.random.default_rng(5)
        lower = np.array([lo for lo, _ in mesh.bounds])[:, None]
        length = np.array([hi - lo for lo, hi in mesh.bounds])[:, None]
        points = lower + length * rng.uniform(0.001, 0.999, (mesh.ndim, 600))
        # markers exactly on the faces of blocks and patches, where the owner is decided
        for axis in range(mesh.ndim):
            points[axis, axis * 40 : axis * 40 + 40] = lower[axis] + 0.5 * length[axis]
        charge = rng.normal(1.0, 0.5, 600)
        physical = np.stack(mesh.physical_points(tuple(points)))
        number = np.arange(600)
        for logical, given in ((False, physical), (True, points)):
            mine = slice(RANK, None, SIZE)
            *here, q, label = mesh.migrate(
                *given[:, mine], charge[mine], number[mine], name="q", logical=logical
            )
            assert WORLD.allreduce(q.size) == 600
            assert SIZE == 1 or q.size < 600
            for degree in (1, 2, 3):
                options = {"splines": degree, "logical": logical}
                whole.deposit(*given, charge, "q", **options)
                whole.accumulate_halos("q")
                expected = CompositeNodes(whole).from_patches("q")
                mesh.deposit(*here, q, "q", **options)
                mesh.accumulate_halos("q")
                nodes = CompositeNodes(mesh)
                found = nodes.from_patches("q")
                np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)
                assert abs(found.sum() - charge.sum()) < 1e-11 * charge.sum()
                values = np.random.default_rng(6).normal(size=nodes.num_nodes)
                for other in (whole, mesh):
                    CompositeNodes(other).to_patches(values, "q")
                    other.exchange_halos("q")
                reference = whole.interpolate(*given, "q", **options)
                np.testing.assert_allclose(
                    mesh.interpolate(*here, "q", **options),
                    reference[label],
                    rtol=0,
                    atol=1e-12,
                )
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        WORLD.Abort(1)
