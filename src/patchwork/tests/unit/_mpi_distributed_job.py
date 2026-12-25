"""The distributed node-centered solve: run under ``mpirun -n N`` (N >= 2).

Every rank assembles only the rows of the unknowns it owns and PETSc solves
them together; the potential must be what SuperLU gives for the same hierarchy
on one rank (``MPI.COMM_SELF``), which every rank computes for itself. Prints
``MPI_JOB_OK`` on rank 0 if all checks pass; a failed check aborts the job.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    Dirichlet,
    EmbeddedDirichlet,
    Neumann,
    NodalPoisson,
)

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def node_order(solver, reference) -> np.ndarray:
    """Map every distributed node number to the serial node number of the same lattice point."""
    dist = np.asarray(solver.nodes.lattice)
    serial = {
        tuple(int(value) for value in row): i
        for i, row in enumerate(reference.nodes.lattice)
    }
    return np.array(
        [serial[tuple(int(value) for value in row)] for row in dist], dtype=np.int64
    )


def to_distributed(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Reorder ``values`` from the serial numbering to the distributed one."""
    return np.asarray(values)[order]


def source(x, y):
    return np.exp(-((x - 0.4) ** 2 + (y - 0.55) ** 2) / 0.02)


#: Fine patches and the ranks that hold them: one rank, a pair, all ranks.
PATCHES = (
    (1, ((16, 32), (16, 32)), SIZE - 1),
    (1, ((32, 48), (24, 48)), (0, 1)),
    (2, ((36, 60), (36, 60)), SIZE - 1),
    (2, ((68, 92), (52, 76)), None),
)


def rectangle(comm, placed: bool, base: int = 32, **kwargs) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(base, base), comm=comm, **kwargs)
    scale = base // 32
    for level, box, ranks in PATCHES:
        mesh.add_patch(
            level=level,
            box=tuple((lo * scale, hi * scale) for lo, hi in box),
            ranks=ranks if placed else None,
        )
    return mesh


def ell(comm, placed: bool) -> AMRHierarchy:
    """An L whose two base boxes are on different ranks."""
    mesh = AMRHierarchy(
        base_shape=(16, 16),
        bounds=((-1.0, 1.0), (-1.0, 1.0)),
        base_boxes=[((0, 8), (0, 16)), ((8, 16), (8, 16))],
        base_ranks=[0, SIZE - 1] if placed else None,
        comm=comm,
    )
    mesh.add_patch(level=1, box=((12, 16), (12, 20)), ranks=1 if placed else None)
    mesh.add_patch(level=1, box=((16, 20), (16, 20)), ranks=0 if placed else None)
    return mesh


def compare(distributed: AMRHierarchy, serial: AMRHierarchy, what: str, **kwargs):
    """The PETSc solve on ``distributed`` against SuperLU on ``serial``."""
    solver = NodalPoisson(distributed, backend="petsc", **kwargs)
    reference = NodalPoisson(serial, **kwargs)
    nodes = solver.nodes
    order = node_order(solver, reference)
    check(nodes.local_count < nodes.num_nodes, f"{what}: a local node set")
    check(
        not hasattr(nodes, "_full_nodes"),
        f"{what}: the solver did not build the full nodes",
    )
    check(
        nodes._local_cells <= reference.nodes.cell_span.size,
        f"{what}: local cells {nodes._local_cells} of {reference.nodes.cell_span.size}",
    )
    start = int(nodes._node_offsets[RANK])
    check(
        np.array_equal(
            nodes._owned_global,
            np.arange(start, start + nodes._owned_global.size),
        ),
        f"{what}: the owned nodes are the rank's contiguous block",
    )
    check(
        int(nodes._node_offsets[-1]) == nodes.num_nodes,
        f"{what}: the prefix sum gives the node count",
    )
    check(
        np.allclose(nodes.coordinates, reference.nodes.coordinates[order]),
        f"{what}: the same nodes",
    )
    # every unknown is a row of exactly one rank
    rows = np.concatenate(WORLD.allgather(solver.rows))
    check(
        np.array_equal(np.sort(rows), solver.free), f"{what}: rows cover the unknowns"
    )
    check(
        solver.rows.size < solver.free.size or SIZE == 1,
        f"{what}: rank {RANK} holds all {solver.free.size} rows",
    )
    x, y = reference.nodes.coordinates.T
    source_serial = source(x, y)
    expected = reference.solve(source_serial)
    found = solver.solve(to_distributed(source_serial, order))
    error = np.abs(found - expected[order]).max()
    check(
        error < 1e-8 * max(np.abs(expected).max(), 1.0),
        f"{what}: differs from SuperLU by {error:.2e}",
    )
    check(
        np.array_equal(WORLD.bcast(found, root=0), found),
        f"{what}: rank {RANK} has another solution than rank 0",
    )
    return solver


def main() -> None:
    check(SIZE >= 2, "the job needs at least two ranks")
    faces = {"x_lower": Neumann(0.0), "x_upper": Dirichlet(lambda x, y: 1.0 + y)}

    # 1. Patches on one rank, a pair and all ranks.
    compare(
        rectangle(WORLD, placed=True),
        rectangle(MPI.COMM_SELF, placed=False),
        "placed patches",
        faces=faces,
    )
    # 2. Every patch on every rank (the default): rows split along the first axis.
    compare(
        rectangle(WORLD, placed=False),
        rectangle(MPI.COMM_SELF, placed=False),
        "patches on all ranks",
        faces=faces,
    )
    # 3. An L over two ranks, with no flux through its inner edges.
    compare(
        ell(WORLD, placed=True),
        ell(MPI.COMM_SELF, placed=False),
        "an L",
        faces={"inner": Neumann(0.0), "y_upper": Dirichlet(2.0)},
    )
    # 4. A body across rank boundaries and a periodic axis (GMRES).
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.52) ** 2 < 0.1**2, -1.0
    )
    compare(
        rectangle(WORLD, placed=True, periodic=(False, True)),
        rectangle(MPI.COMM_SELF, placed=False, periodic=(False, True)),
        "a body and a periodic axis",
        embedded=[body],
    )

    # 5. A charge, the same on every rank, and the potential written to the patches.
    mesh = rectangle(WORLD, placed=True)
    solver = NodalPoisson(mesh, backend="petsc", faces=faces)
    reference = NodalPoisson(rectangle(MPI.COMM_SELF, placed=False), faces=faces)
    order = node_order(solver, reference)
    points = np.random.default_rng(7).uniform(0.0, 1.0, (2, 2000))
    charge = solver.nodes.deposit(points, np.full(2000, 1.0e-3))
    serial_charge = np.empty_like(charge)
    serial_charge[order] = charge
    found = solver.solve(charge=charge, potential="phi")
    expected = reference.solve(charge=serial_charge)
    check(
        np.abs(found - expected[order]).max() < 1e-10,
        "charge solve",
    )
    for patch in mesh.patches:
        gathered = mesh.gather(patch, "phi")
        check(
            np.array_equal(gathered, found[solver.nodes.patch_nodes(patch)]),
            f"the potential on patch {patch.box}",
        )

    # 6. A line, its patches on one rank, a pair and all ranks.
    def line(comm, placed: bool) -> AMRHierarchy:
        mesh = AMRHierarchy(base_shape=(32,), comm=comm)
        for level, box, ranks in (
            (1, ((16, 40),), SIZE - 1),
            (1, ((44, 60),), (0, 1)),
            (2, ((40, 72),), SIZE - 1),
            (2, ((92, 116),), None),
        ):
            mesh.add_patch(level=level, box=box, ranks=ranks if placed else None)
        return mesh

    def line_source(x):
        return np.exp(-((x - 0.4) ** 2) / 0.02)

    ends = {"x_lower": Neumann(0.5), "x_upper": Dirichlet(1.0)}
    solver = NodalPoisson(line(WORLD, placed=True), backend="petsc", faces=ends)
    reference = NodalPoisson(line(MPI.COMM_SELF, placed=False), faces=ends)
    rows = np.concatenate(WORLD.allgather(solver.rows))
    check(np.array_equal(np.sort(rows), solver.free), "a line: rows cover the unknowns")
    check(solver.rows.size < solver.free.size, f"a line: rank {RANK} holds every row")
    order = node_order(solver, reference)
    (x,) = reference.nodes.coordinates.T
    serial_source = line_source(x)
    error = np.abs(
        solver.solve(to_distributed(serial_source, order))
        - reference.solve(serial_source)[order]
    )
    check(error.max() < 1e-8, f"a line: differs from SuperLU by {error.max():.2e}")

    # 7. A manufactured solution converges at second order, distributed.
    def exact(x, y):
        return np.sin(np.pi * x) * np.sin(np.pi * y) + x * y

    errors = []
    for base in (32, 64, 128):
        solver = NodalPoisson(
            rectangle(WORLD, placed=True, base=base),
            faces={face: Dirichlet(exact) for face in FACES},
            backend="petsc",
        )
        x, y = solver.nodes.coordinates.T
        rhs = 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)
        errors.append(np.abs(solver.solve(rhs) - exact(x, y)).max())
    check(
        errors[0] / errors[1] > 3.3 and errors[1] / errors[2] > 3.3,
        f"second order: errors {errors}",
    )

    # 8. 3D: patches on one rank, a pair and all ranks, BoomerAMG against SuperLU.
    def box3d(comm, placed: bool) -> AMRHierarchy:
        mesh = AMRHierarchy(base_shape=(12, 12, 12), comm=comm)
        for level, box, ranks in (
            (1, ((6, 18), (4, 16), (8, 20)), SIZE - 1),
            (1, ((2, 6), (14, 22), (2, 10)), (0, 1)),
            (2, ((14, 30), (12, 28), (18, 34)), None),
        ):
            mesh.add_patch(level=level, box=box, ranks=ranks if placed else None)
        return mesh

    faces3d = {"z_lower": Neumann(0.3), "x_upper": Dirichlet(lambda x, y, z: x + y * z)}

    def source3d(x, y, z):
        return np.exp(-((x - 0.4) ** 2 + (y - 0.55) ** 2 + (z - 0.5) ** 2) / 0.02)

    distributed = NodalPoisson(
        box3d(WORLD, placed=True), faces=faces3d, backend="petsc"
    )
    serial = NodalPoisson(box3d(MPI.COMM_SELF, placed=False), faces=faces3d)
    order = node_order(distributed, serial)
    x, y, z = serial.nodes.coordinates.T
    serial_source = source3d(x, y, z)
    error = np.abs(
        distributed.solve(to_distributed(serial_source, order))
        - serial.solve(serial_source)[order]
    )
    check(error.max() < 1e-8, f"3D: differs from SuperLU by {error.max():.2e}")
    check(
        distributed.rows.size < distributed.free.size,
        f"3D: rank {RANK} holds every row",
    )

    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
