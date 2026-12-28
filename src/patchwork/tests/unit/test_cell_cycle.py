"""One iteration of the compiled cell solver against its NumPy version, piece by piece."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from cunumpy.kernel_testing import emulation_compiler

JOB = r"""
import importlib
import itertools
import json
import sys

import numpy as np

from patchwork import AMRHierarchy, CellOperator, CompositeCells, Dirichlet, Neumann
from patchwork.kernels.cell_solve import kernel
from patchwork.solvers import cell_operator

cell_operator.FAST_MULTIGRID_MIN_CELLS = 0
numpy_solve = importlib.import_module(
    "patchwork.kernels.cell_solve.cell_solve_numpy"
).cell_solve
assert kernel.selected() == "cpp"
n, levels, fixed = json.loads(sys.argv[1])
mesh = AMRHierarchy(base_shape=(n, n))
for level in range(1, levels):
    start = (2**level - 1) * n // 2
    mesh.add_patch(level=level, box=((start, start + n),) * 2)
cells = CompositeCells(mesh)
x, y = cells.centers.T
diffusion = 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(3.0 * np.pi * y)
rng = np.random.default_rng(n + levels)
source = rng.random(cells.num_cells) - 0.3
hole = np.zeros((levels, n, n), dtype=bool)
hole[:-1, n // 4 : 3 * n // 4, n // 4 : 3 * n // 4] = True
hole = hole.ravel()
faces_given = {
    side: Dirichlet(0.3) if side in fixed else Neumann(0.0)
    for side in ("x_lower", "x_upper", "y_lower", "y_upper")
}
rows = {}
for faces, mean, steps in itertools.product(
    ("symmetric", "conservative"), ("harmonic", "arithmetic"), (0, 1, 2)
):
    operator = CellOperator(
        mesh, diffusion=diffusion, reaction=1.0, cells=cells, coarse_fine=faces,
        mean=mean, backend="multigrid", faces=faces_given,
    )
    solver = operator._ensure_fast_solver()
    assert (len(solver.levels) == 1) == (n == 4)  # the dense inverse alone
    b = solver.prepare_leaf_rhs(source).copy()
    for iterations in (1, 2):
        found = []
        # the last run has NaN under the finer patches: these cells are never read
        for solve, unset in ((kernel, 0.0), (numpy_solve, 0.0), (kernel, np.nan)):
            data = solver._packed.astype(np.float64)
            work = [np.zeros(solver.m) for _ in range(6)]
            load = b.copy()
            for vector in (load, *work):
                vector[hole] = unset
            stats = np.zeros(4)
            solve(
                data, solver._meta, solver.outer_sx, solver.outer_sy, solver.outer_cf,
                solver._side_values.ravel(), load, *work, stats, solver.m, solver.n,
                solver.npatches, len(solver.levels), solver.arithmetic,
                int(solver.symmetric), iterations, 1e-30, solver.omega, steps, 0,
                solver.reaction, solver.vol0, solver.boundary_mask,
            )
            found.append([work[0], work[1], work[3], work[5], stats])
        for name, ours, theirs in zip(("x", "r", "v", "t"), *found[:2]):
            # these can be all rounding: they are measured by the right-hand side
            scale = np.abs((theirs if name == "x" else b)[~hole]).max()
            assert scale > 0
            gap = np.abs(ours - theirs)[~hole].max() / scale
            rows[f"{faces} {mean} {steps} steps, iteration {iterations}: {name}"] = gap
            assert not ours[hole].any(), "a cell under a finer patch was written"
        for ours, theirs in zip(found[2], found[0]):
            if ours.size == hole.size:
                ours, theirs = ours[~hole], theirs[~hole]
            np.testing.assert_array_equal(ours, theirs)
        assert not found[2][0][hole].any()
        gap = abs(found[0][4][1] - found[1][4][1])
        rows[f"{faces} {mean} {steps} steps, iteration {iterations}: residual"] = gap
print(json.dumps(rows))
"""


@pytest.mark.slow
@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.parametrize(
    ("size", "levels", "threads", "fixed"),
    # 16384 cells is the least for several threads: 96 is below, 160 above
    [
        (4, 1, 1, ["x_lower", "y_lower"]),
        (8, 1, 1, ["x_lower", "y_lower"]),
        (8, 1, 1, ["x_upper"]),
        (16, 3, 1, ["y_lower"]),
        (16, 3, 1, []),
        # their coarsest levels of 17 and 25 cells per axis have a banded factor
        (68, 3, 1, ["x_lower", "y_lower"]),
        (100, 2, 4, []),
        (96, 1, 4, ["x_lower", "y_lower"]),
        (160, 1, 3, ["y_upper"]),
        (160, 2, 1, ["x_lower", "y_lower"]),
        (160, 2, 4, ["x_lower", "x_upper", "y_lower", "y_upper"]),
        (160, 3, 3, ["x_lower", "y_lower"]),
    ],
)
def test_an_iteration_matches_the_numpy_version(size, levels, threads, fixed) -> None:
    """Solution, residual and both products after one and two iterations, to 1e-10."""
    result = subprocess.run(
        [sys.executable, "-c", JOB, json.dumps([size, levels, fixed])],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=os.environ | {"PATCHWORK_OPENMP": "1", "OMP_NUM_THREADS": str(threads)},
    )
    assert result.returncode == 0, result.stderr[-3000:]
    rows = json.loads(result.stdout.splitlines()[-1])
    assert len(rows) == 2 * 2 * 3 * 2 * 5
    wrong = {name: gap for name, gap in rows.items() if not gap < 1e-10}
    assert not wrong
