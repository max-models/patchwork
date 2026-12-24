"""The distributed cut-cell solve and markers: run under ``mpirun -n N``.

The cut-cell operator, its backends, floating conductor and marker deposit
must agree with the one-rank solve on every rank, with rows split over the
ranks and a rank that holds no rows.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI
from simgeometry import Circle

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CutCellGeometry,
    CutCellOperator,
    Dirichlet,
    EmbeddedFloating,
    implicit_body,
)

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def source(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y) + 0.3 * (x + 0.2 * y)


def forcing(x, y):
    return 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def build(comm, refined: bool) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=comm)
    if refined:
        mesh.add_patch(
            level=1,
            box=((16, 32), (16, 32)),
            ranks=(comm.Get_size() - 1,),
        )
    return mesh


def compare_operator(
    distributed: AMRHierarchy,
    serial: AMRHierarchy,
    body: Circle,
    *,
    boundary=None,
    backend: str = "distributed",
    float_tolerance: float = 1e-8,
) -> CutCellOperator:
    operator = CutCellOperator(
        distributed,
        body=body,
        boundary=boundary,
        faces={face: Dirichlet(source) for face in FACES},
        backend=backend,
    )
    reference = CutCellOperator(
        serial,
        body=body,
        boundary=boundary,
        faces={face: Dirichlet(source) for face in FACES},
    )
    expected = reference.solve(forcing)
    found = operator.solve(forcing)
    error = np.abs(found - expected).max()
    check(
        error < float_tolerance * max(np.abs(expected).max(), 1.0),
        f"{backend}: solution differs from LU by {error:.2e}",
    )
    check(
        np.array_equal(WORLD.bcast(found, root=0), found),
        f"{backend}: rank {RANK} has another solution than rank 0",
    )
    if operator.backend_used == "distributed-gmres":
        rows = WORLD.allgather(
            operator.solver_info["rows"]
            if operator.solver_info.get("rows") is not None
            else np.zeros(0, dtype=np.int64)
        )
        covered = np.concatenate(rows)
        check(
            np.array_equal(np.sort(covered), np.arange(operator.num_unknowns)),
            f"distributed: rows cover the unknowns ({covered.size} vs {operator.num_unknowns})",
        )
        if SIZE > 1 and operator.num_unknowns >= SIZE:
            check(
                all(0 < part.size < operator.num_unknowns for part in rows),
                "distributed: rows were not split between ranks",
            )
    return operator


def main() -> None:
    check(SIZE >= 1, "at least one rank")
    body = Circle((0.5, 0.5), 0.25)

    # A distributed solve without and with a patch crossing the body seam.
    for refined in (False, True):
        operator = compare_operator(
            build(WORLD, refined),
            build(MPI.COMM_SELF, refined),
            body,
        )
        check(
            np.max(np.abs(operator.residual(operator.solve(forcing), forcing))) < 1e-8,
            f"distributed: residual too large (refined={refined})",
        )
        # Each solve now has a patch whose cut cells lie on a coarse-fine seam.
        if refined:
            check(
                operator.cells.num_cells > 0
                and np.any(operator.geometry.volume_fraction > 0.0)
                and np.any(operator.geometry.volume_fraction < 1.0),
                "distributed: no cut cells across the patch seam",
            )
    # auto picks LU on one rank and the distributed GMRES on several ranks.
    compare_operator(
        build(WORLD, True),
        build(MPI.COMM_SELF, True),
        body,
        backend="auto",
    )
    # The CellOperator cut-cell wrapper distributes as well.
    distributed_mesh = build(WORLD, True)
    distributed_geometry = CutCellGeometry(distributed_mesh, body)
    wrapped = CellOperator(
        distributed_mesh,
        cut_cells=distributed_geometry,
        cut_boundary=Dirichlet(source),
        faces={face: Dirichlet(source) for face in FACES},
        backend="distributed",
    )
    wrapped_solution = wrapped.solve(forcing)
    serial_solution = CutCellOperator(
        build(MPI.COMM_SELF, True),
        body=body,
        boundary=Dirichlet(source),
        faces={face: Dirichlet(source) for face in FACES},
    ).solve(forcing)
    check(
        np.max(np.abs(wrapped_solution - serial_solution)) < 1e-8,
        "CellOperator distributed cut solve differs from serial LU",
    )
    check(
        wrapped.backend_used == "distributed-gmres",
        f"CellOperator used {wrapped.backend_used}",
    )

    # A floating conductor crossing the patch seam: zero net source on its row.
    floating = EmbeddedFloating(
        lambda points: (points[0] - 0.5) ** 2 + (points[1] - 0.5) ** 2 < 0.25**2,
        0.0,
    )
    operator = compare_operator(
        build(WORLD, True),
        build(MPI.COMM_SELF, True),
        body,
        boundary=floating,
    )
    solution = operator.solve(forcing)
    augmented = np.concatenate(
        [operator.group_values(solution), operator.floating_values(solution)]
    )
    body_row = float((operator.matrix @ augmented)[-1])
    check(abs(body_row) < 1e-8, f"distributed floating row is {body_row:.2e}")
    patched = np.unique(operator.cells.patch[operator._floating_masks[0]])
    check(
        patched.size > 1,
        f"floating body does not span patches: {patched.tolist()}",
    )

    # Analytic log conductor: independent of the assembled row.
    log_u0 = 0.3
    log_a = -1.0 / (2.0 * np.pi)

    def log_exact(x, y):
        radius = np.hypot(x - 0.5, y - 0.5)
        return log_u0 + log_a * np.log(radius / 0.25)

    log_floating = CutCellOperator(
        build(WORLD, True),
        body=body,
        boundary=EmbeddedFloating(
            lambda points: (points[0] - 0.5) ** 2 + (points[1] - 0.5) ** 2 < 0.25**2,
            1.0,
        ),
        faces={face: Dirichlet(log_exact) for face in FACES},
        backend="distributed",
    )
    log_solution = log_floating.solve(lambda x, y: 0.0 * x)
    log_value = float(log_floating.floating_values(log_solution)[0])
    check(
        abs(log_value - log_u0) < 2e-3,
        f"distributed floating conductor value {log_value:.5f} vs {log_u0}",
    )
    log_reference = CutCellOperator(
        build(MPI.COMM_SELF, True),
        body=body,
        boundary=EmbeddedFloating(
            lambda points: (points[0] - 0.5) ** 2 + (points[1] - 0.5) ** 2 < 0.25**2,
            1.0,
        ),
        faces={face: Dirichlet(log_exact) for face in FACES},
    ).solve(lambda x, y: 0.0 * x)
    check(
        np.max(np.abs(log_solution - log_reference)) < 1e-8,
        "distributed analytic floating solve differs from serial LU",
    )

    # A rank with no cut cells: the body lies wholly in a patch on the last rank.
    no_cut_body = Circle((0.78, 0.78), 0.12)

    def build_no_cut(comm):
        mesh = AMRHierarchy(base_shape=(16, 16), comm=comm)
        if comm.Get_size() > 1:
            mesh.add_patch(
                level=1, box=((16, 32), (16, 32)), ranks=(comm.Get_size() - 1,)
            )
        else:
            mesh.add_patch(level=1, box=((16, 32), (16, 32)))
        return mesh

    no_cut_mesh = build_no_cut(WORLD)
    no_cut_reference = build_no_cut(MPI.COMM_SELF)
    no_cut = CutCellOperator(
        no_cut_mesh,
        body=no_cut_body,
        boundary=Dirichlet(source),
        faces={face: Dirichlet(source) for face in FACES},
        backend="distributed",
    )
    no_cut_solution = no_cut.solve(forcing)
    no_cut_expected = CutCellOperator(
        no_cut_reference,
        body=no_cut_body,
        boundary=Dirichlet(source),
        faces={face: Dirichlet(source) for face in FACES},
    ).solve(forcing)
    check(
        np.max(np.abs(no_cut_solution - no_cut_expected)) < 1e-8,
        "no-cut rank distributed solve differs from serial LU",
    )
    no_cut_counts = [
        int(np.sum(no_cut.geometry.cut_cells[no_cut.cells.patch == number]))
        for number in range(len(no_cut_mesh.patches))
    ]
    check(
        no_cut_counts[0] == 0,
        f"no-cut rank: base patch has cut cells {no_cut_counts}",
    )
    if SIZE > 1:
        check(
            0 not in no_cut_mesh.patches[1].ranks,
            "no-cut rank: rank 0 owns the cut-cell patch",
        )
    rng_probe = np.random.default_rng(5)
    no_cut_geometry = CutCellGeometry(no_cut_mesh, no_cut_body)
    no_cut_ref_geometry = CutCellGeometry(no_cut_reference, no_cut_body)
    probe_points = np.concatenate(
        [
            rng_probe.random((2, 80)),
            np.array([[0.78, 0.78, 0.78, 0.95], [0.78, 0.92, 0.62, 0.95]]),
        ],
        axis=1,
    )
    probe_charges = rng_probe.normal(size=probe_points.shape[1])
    probe_mine = np.arange(probe_points.shape[1]) % SIZE == RANK
    probe_expected = no_cut_ref_geometry.deposit(probe_points, probe_charges)
    probe_local = no_cut_geometry.deposit(
        probe_points[:, probe_mine], probe_charges[probe_mine], comm=WORLD
    )
    check(
        np.max(np.abs(probe_local - probe_expected)) < 1e-12,
        "no-cut rank marker deposit differs from serial",
    )

    # A rank owning only an all-body patch: collectives and zero fluid there.
    all_body = implicit_body(
        lambda points: 0.45 - points[0], (0.0, 0.0), (1.0, 1.0), ndim=2, exact=True
    )

    def build_all_body(comm):
        boxes = [((0, 4), (0, 4)), ((4, 8), (0, 4))]
        if comm.Get_size() > 1:
            return AMRHierarchy(
                base_shape=(8, 4),
                base_boxes=boxes,
                base_ranks=[0, comm.Get_size() - 1],
                comm=comm,
            )
        return AMRHierarchy(base_shape=(8, 4), base_boxes=boxes, comm=comm)

    all_body_mesh = build_all_body(WORLD)
    all_body_reference = build_all_body(MPI.COMM_SELF)
    all_body_operator = CutCellOperator(
        all_body_mesh,
        body=all_body,
        boundary=Dirichlet(source),
        faces={face: Dirichlet(source) for face in FACES},
        backend="distributed",
    )
    all_body_solution = all_body_operator.solve(forcing)
    all_body_expected = CutCellOperator(
        all_body_reference,
        body=all_body,
        boundary=Dirichlet(source),
        faces={face: Dirichlet(source) for face in FACES},
    ).solve(forcing)
    check(
        np.max(np.abs(all_body_solution - all_body_expected)) < 1e-10,
        "all-body rank distributed solve differs from serial LU",
    )
    all_body_rows = WORLD.allgather(
        all_body_operator.solver_info.get("rows")
        if all_body_operator.solver_info.get("rows") is not None
        else np.zeros(0, dtype=np.int64)
    )
    all_body_covered = np.concatenate(all_body_rows)
    check(
        np.array_equal(
            np.sort(all_body_covered), np.arange(all_body_operator.num_unknowns)
        ),
        "all-body rank rows do not cover the unknowns",
    )
    all_body_patch1_fluid = int(
        np.sum(all_body_operator.fluid[all_body_operator.cells.patch == 1])
    )
    check(
        all_body_patch1_fluid == 0,
        f"all-body rank patch has fluid cells: {all_body_patch1_fluid}",
    )
    if SIZE > 1:
        check(
            all_body_mesh.patches[1].ranks == (SIZE - 1,),
            "all-body patch is not owned only by the last rank",
        )

    # A rank with no rows (one fluid cell, more ranks than unknowns).
    tiny = CutCellOperator(
        AMRHierarchy(base_shape=(1, 1), comm=WORLD),
        body=Circle((0.5, 0.5), 0.1),
        boundary=Dirichlet(1.0),
        faces={face: Dirichlet(1.0) for face in FACES},
        reaction=1.0,
        backend="distributed",
    )
    tiny_reference = CutCellOperator(
        AMRHierarchy(base_shape=(1, 1), comm=MPI.COMM_SELF),
        body=Circle((0.5, 0.5), 0.1),
        boundary=Dirichlet(1.0),
        faces={face: Dirichlet(1.0) for face in FACES},
        reaction=1.0,
    )
    tiny_solution = tiny.solve(lambda x, y: 2.0 + 0.0 * x)
    tiny_expected = tiny_reference.solve(lambda x, y: 2.0 + 0.0 * x)
    check(
        np.max(np.abs(tiny_solution - tiny_expected)) < 1e-10,
        "zero-row distributed solve differs",
    )
    check(
        np.array_equal(WORLD.bcast(tiny_solution, root=0), tiny_solution),
        "zero-row distributed rank differs",
    )
    tiny_rows = WORLD.allgather(
        tiny.solver_info.get("rows")
        if tiny.solver_info.get("rows") is not None
        else np.zeros(0, dtype=np.int64)
    )
    covered = np.concatenate(tiny_rows)
    check(
        np.array_equal(np.sort(covered), np.arange(tiny.num_unknowns)),
        f"zero-row distributed rows cover {covered.size} of {tiny.num_unknowns}",
    )
    if SIZE > 1:
        check(
            any(part.size == 0 for part in tiny_rows),
            "zero-row distributed solve: no rank has zero rows",
        )

    # Markers: each rank deposits its share, the collective sum is the global one.
    geometry = CutCellGeometry(AMRHierarchy(base_shape=(16, 16), comm=WORLD), body)
    reference_geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(16, 16), comm=MPI.COMM_SELF), body
    )
    rng = np.random.default_rng(23)
    points = rng.random((2, 400))
    # include markers in the body, on the cut surface and just either side of it
    points = np.concatenate(
        [
            points,
            np.array(
                [
                    [0.5, 0.75, 0.5 - 0.25 - 1e-9, 0.5 - 0.25 + 1e-9, 0.5],
                    [0.5, 0.5, 0.5, 0.5, 0.5 + 0.25 + 1e-9],
                ]
            ),
        ],
        axis=1,
    )
    charges = rng.normal(size=points.shape[1])
    shared = rng.random((2, 37))
    points = np.concatenate([points, shared], axis=1)
    charges = np.concatenate([charges, rng.normal(size=37)])
    expected_charge = reference_geometry.deposit(points, charges)
    mine = np.arange(points.shape[1]) % SIZE == RANK
    local_charge = geometry.deposit(points[:, mine], charges[mine], comm=WORLD)
    check(
        np.max(np.abs(local_charge - expected_charge)) < 1e-12,
        "distributed marker deposit differs from the global one",
    )
    fluid = reference_geometry.in_fluid(points)
    total = float(WORLD.allreduce(float(charges[mine & fluid].sum())))
    expected_total = float(charges[fluid].sum())
    check(
        abs(total - expected_total) < 1e-12,
        f"marker total {total:.3e} vs fluid total {expected_total:.3e}",
    )
    check(
        np.max(np.abs(local_charge.sum() - expected_charge.sum())) < 1e-12,
        "distributed marker charge total differs",
    )

    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
