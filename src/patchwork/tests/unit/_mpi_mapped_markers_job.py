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


def interfaces() -> None:
    """Markers within round-off of a face that is one of levels and of ranks.

    The level a marker falls on decides its nodal charges, and what it gathers from a
    field that jumps at the interface: both must not depend on the number of ranks.
    """
    for name, size, fine_is_upper in itertools.product(
        ("tokamak", None), (6, 12, 24), (False, True)
    ):
        half = size // 2
        side = (size, 2 * size) if fine_is_upper else (0, size)
        meshes = []
        for comm in (MPI.COMM_SELF, WORLD):
            last = comm.Get_size() - 1
            mesh = AMRHierarchy(
                (size, size),
                ((0.0, 1.0),) * 2,
                map=name,
                comm=comm,
                base_boxes=[((0, half), (0, size)), ((half, size), (0, size))],
                base_ranks=[0, last] if fine_is_upper else [last, 0],
            )
            mesh.add_patch(level=1, box=(side, (0, 2 * size)), ranks=last)
            mesh.allocate_field("q", centering="node", halo=2)
            meshes.append(mesh)
        whole, mesh = meshes
        x = [0.5]
        for _ in range(3):
            x = [np.nextafter(x[0], 0.0), *x, np.nextafter(x[-1], 1.0)]
        points = np.stack([np.array(x), np.full(len(x), 0.75 / size)])
        mine = slice(RANK, None, SIZE)
        for n in range(len(x)):
            one = points[:, n : n + 1]
            here = mesh.migrate(*one[:, mine], name="q", logical=True)
            for degree, times in ((1, None), (1, {}), (2, None)):
                options = {"splines": degree, "logical": True, "times": times}
                found = []
                for other, given in ((whole, one), (mesh, here)):
                    other.deposit(*given, np.ones(given[0].size), "q", **options)
                    other.accumulate_halos("q")
                    nodes = CompositeNodes(other)
                    found.append(nodes.from_patches("q"))
                    values = np.random.default_rng(6).normal(size=nodes.num_nodes)
                    nodes.to_patches(values, "q")
                    other.exchange_halos("q")
                    gathered = other.interpolate(*given, "q", **options).sum()
                    found.append(np.array([other.comm.allreduce(gathered)]))
                case = f"{name} {size} {fine_is_upper} {n} {degree} {times}"
                for a, b in ((0, 2), (1, 3)):
                    np.testing.assert_allclose(
                        found[b], found[a], rtol=0, atol=1e-12, err_msg=case
                    )
                if degree == 1 and times is None:
                    fast = found
                elif degree == 1:  # the general path takes the same level
                    np.testing.assert_allclose(found[0], fast[0], rtol=0, atol=1e-12)


def table_on_one_rank() -> None:
    """The owners of markers do not depend on which rank inverts the map by a table."""
    mesh = hierarchy("tokamak", WORLD, boxed=True)
    mesh._point_inverse().remaining = 0 if RANK == 0 else None
    nodes = np.linspace(0.0, 1.0, 25)
    faces = np.stack([v.ravel() for v in np.meshgrid(nodes, nodes)])
    points = np.concatenate(
        [faces, np.random.default_rng(8).uniform(size=(2, 900))], axis=1
    )
    physical = np.stack(mesh.physical_points(tuple(points)))
    owners = np.stack(WORLD.allgather(mesh.owner(*physical, name="q")))
    assert (mesh._inverse.table is not None) == (RANK == 0)
    assert (owners == owners[0]).all()
    here = mesh.migrate(*physical[:, slice(RANK, None, SIZE)], name="q")
    assert WORLD.allreduce(here[0].size) == points.shape[1]
    mesh.deposit(*here, np.ones(here[0].size), "q")  # raises for a misplaced marker
    mesh.accumulate_halos("q")
    total = CompositeNodes(mesh).from_patches("q").sum()
    assert abs(total - points.shape[1]) < 1e-9 * points.shape[1]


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
    interfaces()
    table_on_one_rank()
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
