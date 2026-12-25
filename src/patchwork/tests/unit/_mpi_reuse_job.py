"""Rebuilding solvers on placed hierarchies under MPI; see test_reuse.py.

Run under ``mpirun -n N`` (N >= 2). Base boxes and patches sit on the first
ranks (the last rank is empty for N = 3), a level is added and removed, and
the rebuilt solver answers like a fresh one. Prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

from maybempi import MPI

from patchwork import AMRHierarchy, CellOperator, Dirichlet, NodalPoisson

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def _boxes(shape: tuple[int, int], parts: int) -> list[tuple]:
    cuts = [round(k * shape[0] / parts) for k in range(parts + 1)]
    return [((a, b), (0, shape[1])) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


def _mesh(owned: int, level: bool) -> AMRHierarchy:
    shape = (8, 8)
    mesh = AMRHierarchy(
        base_shape=shape,
        base_boxes=_boxes(shape, owned),
        base_ranks=list(range(owned)),
        comm=WORLD,
    )
    if level:
        mesh.add_patch(level=1, box=((4, 12), (4, 12)), ranks=0)
    return mesh


def _relative(found, expected) -> float:
    import numpy as np

    scale = max(float(np.abs(expected).max()), 1.0)
    return float(np.abs(found - expected).max() / scale)


def main() -> None:
    import numpy as np

    check(SIZE >= 2, "the job needs at least two ranks")
    faces = {face: Dirichlet(0.0) for face in FACES}
    for owned in sorted({min(2, SIZE), SIZE}):
        base = _mesh(owned, False)
        refined = _mesh(owned, True)
        together = _mesh(owned, False)

        # Nodal: same layout, a level added and a level removed.
        solver = NodalPoisson(
            base, faces=faces, coefficient=2.0, reaction=1.0, backend="lu"
        )
        copy = solver.rebuild(together)
        source = np.ones(solver.nodes.num_nodes)
        fresh = NodalPoisson(
            together, faces=faces, coefficient=2.0, reaction=1.0, backend="lu"
        )
        check(
            _relative(copy.solve(source), fresh.solve(source)) < 1.0e-10,
            f"nodal same-layout rebuild on {owned} owned ranks",
        )
        added = solver.rebuild(refined)
        source_added = np.ones(added.nodes.num_nodes)
        fresh_added = NodalPoisson(
            refined, faces=faces, coefficient=2.0, reaction=1.0, backend="lu"
        )
        check(
            _relative(added.solve(source_added), fresh_added.solve(source_added))
            < 1.0e-10,
            f"nodal added-level rebuild on {owned} owned ranks",
        )
        removed = added.rebuild(base)
        source_removed = np.ones(removed.nodes.num_nodes)
        fresh_removed = NodalPoisson(
            base, faces=faces, coefficient=2.0, reaction=1.0, backend="lu"
        )
        check(
            _relative(
                removed.solve(source_removed), fresh_removed.solve(source_removed)
            )
            < 1.0e-10,
            f"nodal removed-level rebuild on {owned} owned ranks",
        )

        # Cell operator: the same moved layout keeps the configuration.
        cells = CellOperator(
            base, diffusion=1.5, reaction=2.0, faces=faces, backend="lu"
        )
        cells_refined = cells.rebuild(refined)
        cell_source = np.ones(cells_refined.cells.num_cells)
        fresh_cells = CellOperator(
            refined, diffusion=1.5, reaction=2.0, faces=faces, backend="lu"
        )
        check(
            _relative(cells_refined.solve(cell_source), fresh_cells.solve(cell_source))
            < 1.0e-10,
            f"cells added-level rebuild on {owned} owned ranks",
        )
        cells_removed = cells_refined.rebuild(base)
        cell_source = np.ones(cells_removed.cells.num_cells)
        fresh_cells = CellOperator(
            base, diffusion=1.5, reaction=2.0, faces=faces, backend="lu"
        )
        check(
            _relative(cells_removed.solve(cell_source), fresh_cells.solve(cell_source))
            < 1.0e-10,
            f"cells removed-level rebuild on {owned} owned ranks",
        )
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
