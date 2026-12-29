"""The default (Chebyshev) multigrid solve on the device against the host's, one rank.

`main` runs on whatever device CuPy has: ``test_device.py`` calls it on the fake CuPy with
every launch emulated, and ``CUNUMPY_BACKEND=cupy python -m
patchwork.tests.unit._device_solve_job`` on a real GPU.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
from cunumpy.profiling import count_transfers

from patchwork import AMRHierarchy, CompositeCells, Neumann, NodalPoisson
from patchwork.solvers import device_cycle, multigrid
from patchwork.solvers.multigrid import MultigridBackend
from patchwork.solvers.reuse import copy_solver

#: Largest difference from the host, relative to the largest value.
TOLERANCE = 1e-9
#: The same for one V-cycle, which differs by round-off only.
CYCLE_TOLERANCE = 1e-11


def poisson(
    ndim: int, singular: bool = False, levels: int = 2, **options: Any
) -> NodalPoisson:
    """A solver on a refined box of 16 (3D: 8) base cells per axis."""
    n = 8 if ndim == 3 else 16
    mesh = AMRHierarchy(base_shape=(n,) * ndim)
    if levels > 1:
        mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * ndim)
    if levels > 2:
        mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * ndim)
    faces = None
    if singular:
        names = [
            f"{axis}_{side}" for axis in "xyz"[:ndim] for side in ("lower", "upper")
        ]
        faces = {name: Neumann(0.0) for name in names}
    # the device runs the assembled multigrid: the same one on the host
    options = {"coarsest_unknowns": 5, "matrix_free": False, **options}
    return NodalPoisson(mesh, faces=faces, backend=MultigridBackend(**options))


def source(solver: NodalPoisson, seed: int = 3) -> np.ndarray:
    """A random value at every node."""
    return np.random.default_rng(seed).standard_normal(solver.nodes.num_nodes)


def compare_cycle(cycle: Any, what: str) -> None:
    """One V-cycle alone: a wrong one still converges to the right solution."""
    b = np.random.default_rng(5).standard_normal(cycle.matrix.shape[0])
    host, device = cycle.cycle(b), xp.to_numpy(cycle.cycle(xp.to_cupy(b)))
    difference = abs(device - host).max()
    assert difference <= CYCLE_TOLERANCE * abs(host).max(), (what, difference)


def compare(solver: NodalPoisson, what: str) -> None:
    """The same V-cycle, iterations and, within `TOLERANCE`, the same potential."""
    compare_cycle(solver.solver, what)
    b = source(solver)
    host = solver.solve(b)
    iterations = solver.solver.iterations
    device = solver.solve(xp.to_cupy(b))
    assert xp.is_gpu(device), what
    assert solver.solver.iterations == iterations, (what, solver.solver.iterations)
    difference = abs(xp.to_numpy(device) - host).max()
    assert difference <= TOLERANCE * abs(host).max(), (what, difference)


def main() -> None:
    """Every case; prints ``DEVICE_SOLVE_OK`` and their number."""
    cases = 0
    for ndim in (1, 2, 3):
        for singular in (False, True):
            for levels in (1, 2, 3):
                for steps in (1, 2, 3):
                    solver = poisson(ndim, singular, levels, smoothing_steps=steps)
                    assert solver.solver.num_levels > 1
                    compare(solver, f"{ndim}D {singular} {levels} {steps}")
                    assert solver.solver._device_cycle is not None
                    cases += 1

    # one level: a direct solve, no cycle
    solver = poisson(2, levels=1, coarsest_unknowns=1000)
    assert solver.solver.num_levels == 1
    compare(solver, "one level")
    assert solver.solver._device_cycle is None

    # a second solve copies no array, and leaves the first solution alone
    solver = poisson(3)
    first = solver.solve(xp.to_cupy(source(solver, 1)))
    kept, other = xp.to_numpy(first).copy(), xp.to_cupy(source(solver, 2))
    with count_transfers() as transfers:
        second = solver.solve(other)
    # the fake CuPy also notes the residual norms read back, one per iteration
    copies = [event for event in transfers.events if event.kind != "sync"]
    assert not copies, copies
    assert len(transfers.events) <= solver.solver.iterations + 1, transfers.events
    assert np.array_equal(xp.to_numpy(first), kept)
    assert not np.array_equal(xp.to_numpy(second), kept)

    # nor does the multigrid itself hand out its work vectors
    right = [xp.to_cupy(solver.load @ source(solver, seed)) for seed in (1, 2)]
    for method in (solver.solver.solve, solver.solver.cycle):
        first = method(right[0])
        kept = xp.to_numpy(first).copy()
        method(right[1])
        assert np.array_equal(xp.to_numpy(first), kept), method

    # nothing to solve for
    solver = poisson(2)
    assert not xp.to_numpy(solver.solve(xp.to_cupy(0.0 * source(solver)))).any()
    assert solver.solver.iterations == 0

    # NaN ends with the host's error
    wrong = source(solver)
    wrong[solver.nodes.num_nodes // 2] = np.nan
    for b in (wrong, xp.to_cupy(wrong)):
        try:
            solver.solve(b)
        except RuntimeError as error:
            assert "did not converge" in str(error)
        else:
            raise AssertionError("NaN was solved")

    # a new operator reaches the device, and a copy of the solver keeps the old one
    for change in ("reaction", "coefficient", "diagonal"):
        solver = poisson(2)
        compare(solver, f"before the new {change}")
        copied, right = copy_solver(solver.solver), solver.load @ source(solver)
        old = copied.solve(right)
        if change == "reaction":
            solver.set_reaction(50.0)
        elif change == "coefficient":
            cells = CompositeCells(solver.nodes.hierarchy)
            solver.set_coefficient(1.0 + cells.centers[:, 0])
        else:
            solver.solver.update_diagonal(3.0 * solver.solver.matrix.diagonal())
        compare(solver, f"after the new {change}")
        again = xp.to_numpy(copied.solve(xp.to_cupy(right)))
        assert abs(again - old).max() <= TOLERANCE * abs(old).max(), change

    # a coarsest level too large for a dense inverse is solved on the host, also in a copy
    limit, multigrid.DENSE_COARSEST = multigrid.DENSE_COARSEST, 0
    try:
        for singular in (False, True):
            solver = poisson(2, singular)
            compare(solver, "a large coarsest level")
            assert callable(solver.solver._device_cycle._coarsest)
        copied, right = copy_solver(solver.solver), solver.load @ source(solver)
        old = copied.solve(right)
        solver.set_reaction(50.0)
        compare_cycle(copied, "the copy with a large coarsest level")
        again = xp.to_numpy(copied.solve(xp.to_cupy(right)))
        assert abs(again - old).max() <= TOLERANCE * abs(old).max()
    finally:
        multigrid.DENSE_COARSEST = limit

    # more entries than the indices hold: the cycle runs on the host
    limit, device_cycle.LARGEST_INDEX = device_cycle.LARGEST_INDEX, 100
    try:
        solver = poisson(2)
        compare(solver, "large indices")
        assert solver.solver._device_cycle is None
    finally:
        device_cycle.LARGEST_INDEX = limit
    print(f"DEVICE_SOLVE_OK {cases} cases")


if __name__ == "__main__":
    main()
