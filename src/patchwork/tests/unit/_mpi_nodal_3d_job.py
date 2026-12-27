"""3D distributed nodal solves with the new default backend, on 1 to 4 ranks.

Checks the numbering and assembly path of #713 (each rank owns contiguous
rows, no rank holds all of them), that non-divisible patch counts and ranks
without unknowns participate in every collective and give the serial
potential and residual, and that ``backend="auto"`` resolves on several ranks
without PETSc or pyamg. Prints ``MPI_JOB_OK`` on rank 0 if every check passes.
"""

from __future__ import annotations

import sys

import numpy as np
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    Dirichlet,
    DistributedMultigridBackend,
    EmbeddedDirichlet,
    Neumann,
    NodalPoisson,
)

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()


def all_sum(value: float) -> float:
    """The sum of a scalar over the ranks."""
    return float(WORLD.allreduce(float(value), op=MPI.SUM))


def check(condition: bool, message: str) -> None:
    if not condition:
        if SIZE == 1:
            raise AssertionError(message)
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def source(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.exp(-((x - 0.4) ** 2 + (y - 0.5) ** 2 + (z - 0.45) ** 2) / 0.05)


def three_patch(
    comm, placed: bool, periodic: tuple[bool, bool, bool] = (False, False, False)
) -> AMRHierarchy:
    """Three patches on two ranks: not divisible by 2 or 4, ranks >= 2 hold none."""
    two = 1 if SIZE > 1 else 0
    mesh = AMRHierarchy(
        base_shape=(12, 10, 12),
        bounds=((0.0, 1.0), (0.0, 1.2), (0.0, 1.0)),
        base_boxes=[((0, 6), (0, 10), (0, 12)), ((6, 12), (0, 10), (0, 12))]
        if placed
        else None,
        base_ranks=[0, two] if placed else None,
        periodic=periodic,
        comm=comm,
    )
    mesh.add_patch(
        level=1,
        box=((8, 20), (8, 16), (8, 20)),
        ranks=two if placed else None,
    )
    return mesh


def one_patch(comm, placed: bool) -> AMRHierarchy:
    """One base box on rank 0: every other rank has no cells and no unknowns."""
    return AMRHierarchy(
        base_shape=(8, 8, 8),
        comm=comm,
        base_ranks=[0] if placed else None,
    )


def check_solve(
    what: str,
    build,
    faces: dict,
    *,
    placed: bool = True,
    embedded: tuple = (),
    auto: bool = True,
    spread: bool = True,
) -> None:
    """The distributed solve against the one-rank solve on the same mesh."""
    split_mesh = build(WORLD, placed)
    serial_mesh = build(MPI.COMM_SELF, False)
    backend = "auto" if auto else "distributed-multigrid"
    split = NodalPoisson(split_mesh, faces=faces, embedded=embedded, backend=backend)
    serial = NodalPoisson(serial_mesh, faces=faces, embedded=embedded, backend=backend)
    values = source(*split.nodes.coordinates.T)
    if split.system.singular:
        # the compatible source: zero volume-weighted mean over the domain
        weights = np.asarray(split.volumes, dtype=float)
        mean = all_sum(values @ weights) / all_sum(weights.sum())
        values = values - mean
    # the split mesh numbers its nodes rank by rank: compare them by lattice point
    shape = tuple(serial.nodes._cells + 1)
    here, there = (
        np.argsort(np.ravel_multi_index(tuple(np.asarray(s.nodes.lattice).T), shape))
        for s in (split, serial)
    )
    source_there = np.empty_like(values)
    source_there[there] = values[here]
    reference = np.empty_like(values)
    reference[here] = serial.solve(source_there)[there]
    found = split.solve(values)
    scale = max(float(np.abs(reference).max()), 1.0)
    error = float(np.abs(found - reference).max())
    check(error < 1e-7 * scale, f"{what}: differs from one rank by {error:.2e}")
    # the owned rows cover the unknowns exactly once
    rows = np.concatenate(WORLD.allgather(split.rows))
    check(
        np.array_equal(np.sort(rows), split.free),
        f"{what}: the rows cover the unknowns once",
    )
    owners = split.nodes.node_ranks[split.free]
    check(
        np.array_equal(split.rows, split.free[owners == RANK]),
        f"{what}: rows are the nodes this rank owns",
    )
    check(
        split.matrix.shape[0] == split.rows.size,
        f"{what}: the operator has only this rank's rows",
    )
    if SIZE > 1:
        if spread:
            check(
                split.rows.size < split.free.size,
                f"{what}: rank {RANK} holds all {split.free.size} rows",
            )
        check(
            split.stiffness.shape[0] == split.rows.size,
            f"{what}: stiffness is reduced to this rank's rows",
        )
    if auto:
        choice = split.backend.choose(split.system)
        if SIZE > 1 or split.free.size > 2000:
            check(
                choice.name == "distributed-multigrid",
                f"{what}: auto chose {choice.name!r} on {SIZE} ranks",
            )
        if SIZE > 1:
            check(
                f"{SIZE} ranks" in split.backend.reason,
                f"{what}: auto says why: {split.backend.reason!r}",
            )
    # the residual of the distributed solve is at the solver tolerance
    rhs = split.load @ values + split.constant
    local = rhs - split.matrix @ found[split.unknowns]
    if split.system.singular:
        local = local - all_sum(local.sum()) / split.free.size
    squares = all_sum(local @ local)
    norm = all_sum(rhs @ rhs)
    relative = np.sqrt(squares / max(norm, 1e-300))
    check(relative < 1e-7, f"{what}: relative residual {relative:.2e}")


def main() -> None:
    faces = {
        "x_lower": Neumann(0.3),
        "x_upper": Dirichlet(lambda x, y, z: 1.0 + y * z),
        "y_lower": Dirichlet(0.0),
        "z_upper": Neumann(0.2),
    }
    # a non-divisible patch count, with ranks without patches for three and four ranks
    check_solve("three patches", three_patch, faces)
    # a rank without any unknown takes part in every collective
    check_solve("an empty rank", one_patch, faces, spread=False)
    # periodic and Neumann: auto takes the same distributed path
    check_solve(
        "periodic y",
        lambda c, p: three_patch(c, p, periodic=(False, True, False)),
        {face: value for face, value in faces.items() if not face.startswith("y_")},
    )
    # all-Neumann: a singular operator, handled by the same distributed path
    neumann = {
        f"{axis}_{side}": Neumann(0.0) for axis in "xyz" for side in ("lower", "upper")
    }
    check_solve("singular", one_patch, neumann, spread=False)
    # an embedded body: GMRES with the distributed preconditioner
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.6) ** 2 + (p[2] - 0.5) ** 2 < 0.1**2,
        1.0,
    )
    check_solve("a body", three_patch, faces, embedded=(body,))
    # explicit distributed backend gives the same potential
    check_solve("explicit backend", three_patch, faces, auto=False)

    # PETSc and pyamg absent: auto still resolves to the distributed path and says so
    import patchwork.solvers.distributed as distributed

    original = distributed.has_petsc
    distributed.has_petsc = lambda: False
    saved = sys.modules.get("pyamg", False)
    sys.modules["pyamg"] = None
    try:
        mesh = three_patch(WORLD, True)
        solver = NodalPoisson(mesh, faces=faces, backend="auto")
        choice = solver.backend.choose(solver.system)
        check(choice.name == "distributed-multigrid", "auto without optional packages")
        check(
            "distributed-multigrid" in solver.backend.reason,
            "auto says which distributed path it took",
        )
    finally:
        distributed.has_petsc = original
        if saved is False:
            del sys.modules["pyamg"]
        else:
            sys.modules["pyamg"] = saved

    # a rank with a zero-size level participates in the eigenvalue allreduce
    tiny_mesh = AMRHierarchy(base_shape=(4, 2), comm=WORLD)
    tiny = NodalPoisson(
        tiny_mesh,
        faces={"x_lower": Dirichlet(0.0), "y_lower": Neumann(0.0)},
        backend=DistributedMultigridBackend(rtol=1e-10),
    )
    x, y = tiny.nodes.coordinates.T
    tiny_value = tiny.solve(np.exp(-((x - 0.4) ** 2 + (y - 0.5) ** 2) / 0.05))
    check(np.isfinite(tiny_value).all(), "a tiny mesh with a zero-size rank level")

    # the singular FMG solve keeps the zero-mean gauge at a loose tolerance
    singular = NodalPoisson(
        one_patch(WORLD, True),
        faces=neumann,
        backend=DistributedMultigridBackend(rtol=1e-4),
    )
    pts = singular.nodes.coordinates.T
    values = source(*pts)
    weights = np.asarray(singular.volumes, dtype=float)
    mean = all_sum(values @ weights) / all_sum(weights.sum())
    values = values - mean
    rhs = singular.load @ values + singular.constant
    if singular.system.singular:
        rhs = rhs - all_sum(rhs.sum()) / singular.free.size
    solution = singular.solver.solve(rhs, rtol=1e-4)
    potential = singular.values.copy()
    potential[singular.unknowns] = solution
    free = singular.free
    volume_total = all_sum(weights[free].sum())
    volume_mean = all_sum(float((potential[free] * weights[free]).sum())) / volume_total
    check(abs(volume_mean) < 1e-10, f"singular loose solve mean {volume_mean:.2e}")

    # a deliberately bad right-hand side on one rank raises on every rank
    mesh = three_patch(WORLD, True)
    solver = NodalPoisson(mesh, faces=faces, backend="auto")
    x, y, z = solver.nodes.coordinates.T
    good_source = source(x, y, z)
    bad = np.zeros(solver.nodes.num_nodes + 1) if RANK == 0 else good_source
    try:
        solver.solve(bad)
    except ValueError as error:
        caught = "expected a source" in str(error)
    else:
        caught = False
    check((WORLD.allreduce(int(caught), op=MPI.LAND) == 1), "a bad source on one rank")
    if RANK == 0:
        try:
            solver.solve(good_source)
        except ValueError as error:
            check(False, f"valid source after bad input: {error}")
    else:
        solver.solve(good_source)
    try:
        solver.solver.solve(np.zeros(3))
    except ValueError as error:
        check("expected a right-hand side" in str(error), f"bad rhs: {error}")
    else:
        check(False, "a bad right-hand side was accepted")
    good = solver.solve(good_source)
    check(np.isfinite(good).all(), "a valid solve after a bad input")

    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
