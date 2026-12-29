"""`CellOperator` on several ranks: rank 0 solves with the compiled multigrid, or all with the LU.

Run under ``mpirun -n N`` (N >= 2). Prints ``MPI_JOB_OK`` on rank 0 if all checks
pass.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, CellOperator, Dirichlet, EmbeddedDirichlet, Neumann
from patchwork.solvers import cell_operator
from patchwork.solvers.cell_fast import CompiledCellSolver
from patchwork.solvers.distributed_multigrid import threads_per_rank

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def raises(kind: type[Exception], text: str, call: Callable[[], Any]) -> None:
    """``call`` raises on every rank."""
    try:
        call()
    except kind as error:
        check(text in str(error), f"{text!r} is not in {error}")
    else:
        check(False, f"nothing raised, expected {text!r}")


def centred(n: int = 48, levels: int = 3, **options: Any) -> AMRHierarchy:
    """One centred ``n x n`` patch per level: 5760 cells with the default sizes."""
    mesh = AMRHierarchy(base_shape=(n, n), comm=WORLD, **options)
    for level in range(1, levels):
        low = (n * 2**level - n) // 2
        mesh.add_patch(level=level, box=((low, low + n),) * 2)
    return mesh


def diffusion(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 1.0 + 0.5 * np.sin(5.0 * x) * np.cos(3.0 * y)


def source(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.exp(-20.0 * ((x - 0.4) ** 2 + (y - 0.6) ** 2)) + x


def on_first_rank(operator: CellOperator) -> bool:
    return isinstance(operator.solver, CompiledCellSolver)


def same(found: np.ndarray, expected: np.ndarray, what: str) -> None:
    """The same bits on all ranks, and the LU's solution."""
    first = WORLD.bcast(found, root=0)
    check(found.dtype == first.dtype, f"{what}: {found.dtype}, rank 0 {first.dtype}")
    check(np.array_equal(found, first), f"{what}: another solution than rank 0")
    error = np.max(np.abs(found - expected)) / np.max(np.abs(expected))
    check(error < 1.0e-8, f"{what}: {error:.2e} from the LU")


def refusals() -> None:
    """Other meshes and backends: the LU, or an error."""
    small = AMRHierarchy(base_shape=(8, 8), comm=WORLD)
    for backend in ("multigrid", "amg"):
        raises(
            ValueError,
            "one rank",
            lambda backend=backend: CellOperator(small, reaction=1.0, backend=backend),
        )
    mesh = centred()
    body = EmbeddedDirichlet(lambda x: ((x - 0.5) ** 2).sum(axis=0) < 0.01, 1.0)
    varying = {"x_lower": Dirichlet(lambda x, y: y)}
    for options in ({"embedded": (body,)}, {"faces": varying}, {"reaction": diffusion}):
        raises(
            ValueError,
            "backend='auto' or 'lu'",
            lambda options=options: CellOperator(mesh, backend="multigrid", **options),
        )
        operator = CellOperator(mesh, **options)
        check(operator._chosen_backend.name == "lu", f"auto with {list(options)}")
    automatic = CellOperator(small, reaction=1.0)
    check(automatic._chosen_backend.name == "lu", "auto on a small mesh")
    automatic.solve(1.0)


def limit() -> None:
    """``auto`` takes the LU up to `AUTO_LU_UNKNOWNS_ON_RANKS` cells."""
    mesh = centred()
    count = CellOperator(mesh, factorize=False).cells.num_cells
    kept = cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS
    check(count < kept, "the mesh is above the limit")
    check(not on_first_rank(CellOperator(mesh)), "auto below the limit")
    for least, compiled in ((count, False), (count - 1, True)):
        cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = least
        try:
            operator = CellOperator(mesh)
        finally:
            cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = kept
        check(on_first_rank(operator) == compiled, f"auto with the limit {least}")
    # 128 cells per axis are halved down to 4, 132 to 33
    for n in (132, 128):
        operator = CellOperator(centred(n))
        check(on_first_rank(operator), f"auto on {n} cells per axis")


def solutions(**placement: Any) -> None:
    """Every kind of source, against the LU."""
    mesh = centred(**placement)
    faces = {"x_lower": Dirichlet(1.0), "y_upper": Neumann(0.5)}
    options: dict[str, Any] = {"diffusion": diffusion, "reaction": 2.0, "faces": faces}
    lu = CellOperator(mesh, backend="lu", **options)
    operator = CellOperator(mesh, backend="multigrid", **options)
    check(on_first_rank(operator), "the compiled solver was not taken")
    check(
        operator.solver.num_threads == threads_per_rank(WORLD),
        f"{operator.solver.num_threads} threads",
    )
    values = source(*lu.cells.centers.T)
    for given in (1.0, source, values, values * (1.0 + 2.0j)):
        what = f"{type(given).__name__} source, {placement}"
        same(operator.solve(given), lu.solve(given), what)
        check(operator.last_solve == "iterative", what)
        counts = WORLD.allgather((operator.iterations, operator.solver.last_residual))
        check(0 < counts[0][0] < 20 and len(set(counts)) == 1, f"{what}: {counts}")
    load = values * lu.cells.volumes
    same(operator.solve(integrated=load), lu.solve(values), "integrated")
    mesh.allocate_field("f")
    operator.cells.to_patches(values, "f")
    found = operator.solve("f", "phi")
    same(found, lu.solve(values), "a field as source")
    same(operator.cells.from_patches("phi"), found, "the potential's field")
    check(operator.solver._workspace_ready == (RANK == 0), "work arrays on each rank")


def changes() -> None:
    """The setters, `close` and `rebuild`."""
    mesh = centred()
    both = [
        CellOperator(mesh, reaction=1.0, backend=name) for name in ("multigrid", "lu")
    ]
    steps: tuple[tuple[str, Callable[[CellOperator], Any]], ...] = (
        ("set_reaction", lambda o: o.set_reaction(3.0)),
        ("set_diffusion", lambda o: o.set_diffusion(diffusion)),
        ("new values", lambda o: o.set_conditions({"x_lower": Dirichlet(2.0)})),
        ("new kinds", lambda o: o.set_conditions({"x_upper": Neumann(1.0)})),
        ("close", lambda o: o.close()),
    )
    for name, step in steps:
        for operator in both:
            step(operator)
        same(both[0].solve(source), both[1].solve(source), name)
        check(on_first_rank(both[0]), f"{name}: the compiled solver is gone")
    rebuilt = both[0].rebuild(centred())
    check(on_first_rank(rebuilt), "rebuild: the compiled solver is gone")
    same(rebuilt.solve(source), both[1].solve(source), "rebuild")


def failures() -> None:
    """What goes wrong on rank 0 is raised, or handed over, on all ranks."""
    mesh = centred()
    operator = CellOperator(mesh, reaction=1.0, backend="multigrid")
    lu = CellOperator(mesh, reaction=1.0, backend="lu")

    def broken(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        raise KeyError("no such source")

    raises(ValueError, "cells, got (3,)", lambda: operator.solve(integrated=np.ones(3)))
    raises(ValueError, "", lambda: operator.solve(np.ones(3)))
    if RANK == 0:
        raises(KeyError, "no such source", lambda: operator.solve(broken))
    else:
        raises(RuntimeError, "no such source", lambda: operator.solve(broken))
    same(operator.solve(source), lu.solve(source), "after an error")

    # too few iterations: 'multigrid' refuses and stays as it was, 'auto' takes the LU
    for given in (source, lambda x, y: x * np.nan):
        operator.solver.max_iterations = 1
        raises(ValueError, "'auto' or 'lu'", lambda given=given: operator.solve(given))
        same(operator.solve(source), lu.solve(source), "after no convergence")
    kept = cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS
    cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = 5000
    try:
        automatic = CellOperator(mesh, reaction=1.0)
        check(on_first_rank(automatic), "auto did not take the compiled solver")
        automatic.solver.max_iterations = 1
        same(automatic.solve(source), lu.solve(source), "auto without convergence")
        check(automatic._chosen_backend.name == "lu", "auto did not go on with the LU")
        check(automatic.last_solve == "direct", "auto did not solve with the LU")
        automatic = CellOperator(mesh, reaction=1.0)
        check(not np.any(np.isfinite(automatic.solve(np.nan))), "a NaN source")
        same(automatic.solve(source), lu.solve(source), "after a NaN source")
    finally:
        cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = kept


def handovers() -> None:
    """``auto`` leaves a slow multigrid once the LU pays off, ``multigrid`` keeps it."""

    def jump(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.where((x - 0.31) ** 2 + (y - 0.37) ** 2 < 0.15**2, 100.0, 1.0)

    sides = ("x_lower", "x_upper", "y_lower", "y_upper")
    closed = {side: Neumann(0.0) for side in sides}
    most = cell_operator.AUTO_FAST_ITERATIONS
    kept = cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS
    cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = 5000
    try:
        for options in (
            {"diffusion": jump, "reaction": 1.0},
            {"faces": closed, "reaction": 1.0e-6},
        ):
            mesh, what = centred(), f"auto with {list(options)}"
            lu = CellOperator(mesh, backend="lu", **options)
            automatic = CellOperator(mesh, **options)
            check(on_first_rank(automatic), f"{what}: not the compiled solver")
            expected = lu.solve(source)
            if "faces" in options:  # without convergence: the LU at once, and for good
                automatic.solver.max_iterations = 1
                same(automatic.solve(source), expected, what)
                check(automatic.last_solve == "direct", f"{what}: not the LU")
                automatic.set_reaction(2.0e-6)
                check(not on_first_rank(automatic), f"{what}: back again")
                continue
            for _ in range(2):  # a new coefficient early: back to the multigrid
                count = 0
                while on_first_rank(automatic) and count < 40:
                    same(automatic.solve(source), expected, what)
                    count += 1
                counts = WORLD.allgather((count, automatic._lu_saving))
                check(3 < count < 40, f"{what}: the LU after {count} solves")
                check(len(set(counts)) == 1, f"{what}: {counts} on the ranks")
                check(automatic.last_solve == "direct", f"{what}: not the LU")
                automatic._lu_saving = 0.0  # as if the LU had not paid
                automatic.set_reaction(options["reaction"])
                check(on_first_rank(automatic), f"{what}: not back")
        mesh = centred()
        slow = CellOperator(mesh, diffusion=jump, backend="multigrid")
        lu = CellOperator(mesh, diffusion=jump, backend="lu")
        same(slow.solve(source), lu.solve(source), "multigrid with a jump")
        check(slow.iterations > most, f"the jump takes {slow.iterations} iterations")
        fast = CellOperator(centred(), reaction=1.0)
        fast.solve(source)
        check(on_first_rank(fast) and fast.iterations <= most, "auto left too early")
    finally:
        cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = kept


def cancelled() -> None:
    """A reaction that cancels the diagonal: every rank takes the LU, or refuses."""
    kept = cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS
    cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = 5000
    try:
        options = {"faces": {"y_upper": Neumann(0.0)}, "reaction": -4.0 * 48**2}
        mesh = centred()
        lu = CellOperator(mesh, backend="lu", **options)
        automatic = CellOperator(mesh, **options)
        check(not on_first_rank(automatic), "the compiled solver has no diagonal")
        same(automatic.solve(source), lu.solve(source), "a cancelled diagonal")
        automatic = CellOperator(mesh, **options | {"reaction": 1.0})
        check(on_first_rank(automatic), "not the compiled solver")
        automatic.set_reaction(options["reaction"])
        same(automatic.solve(source), lu.solve(source), "a diagonal cancelled later")
        square = centred(80, 1)
        text = "singular: the negative reaction"
        raises(ValueError, text, lambda: CellOperator(square, reaction=-4.0 * 80**2))
    finally:
        cell_operator.AUTO_LU_UNKNOWNS_ON_RANKS = kept


def main() -> None:
    check(SIZE >= 2, "the job needs at least two ranks")
    refusals()
    limit()
    solutions()
    solutions(placement="balanced")
    changes()
    failures()
    handovers()
    cancelled()
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - the other ranks would wait for this one
        traceback.print_exc()
        WORLD.Abort(1)
