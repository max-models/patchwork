"""The compiled cell kernels and solver give the serial results at every thread count."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from cunumpy.kernel_testing import emulation_compiler

JOB = r"""
import ctypes
import hashlib
import json
import os
import sys

import numpy as np

from patchwork import AMRHierarchy, CellOperator, CompositeCells
from patchwork.kernels.cell_level_apply import kernel as apply_kernel
from patchwork.kernels.cell_level_setup import kernel as setup_kernel
from patchwork.kernels.cell_transfer import kernel as transfer_kernel
from patchwork.kernels.cell_vector import kernel as vector_kernel
from patchwork.solvers import cell_operator

cell_operator.FAST_MULTIGRID_MIN_CELLS = 0  # the compiled solver on the small mesh too
assert apply_kernel.selected() == "cpp"
digest = hashlib.sha256()


def take(*arrays):
    for array in arrays:
        assert np.isfinite(array).all()
        digest.update(array.tobytes())


# CELL_MIN_PARALLEL is 16384: 128 x 128 is at it, 124 x 124 below, 3 x 256 x 256 above
for n, p in ((4, 1), (12, 3), (124, 1), (128, 1), (128, 3), (256, 3)):
    rng = np.random.default_rng(n + p)
    nc, dense = n * n, p * n * n
    for dtype in (np.float32, np.float64):
        coeff = (rng.random(dense) + 0.1).astype(dtype)
        coarse, inner = (p - 1) * nc, (n // 2) ** 2
        sizes = {0: (coarse, dense), 1: (dense, coarse), 2: (inner, nc)}
        sizes |= {3: (nc, inner), 4: (coarse, dense), 5: (inner, nc)}
        for mode, (first, second) in sizes.items():
            if p == 1 and mode in (0, 1, 4):
                continue  # between the patches of a hierarchy: needs two
            for _ in range(3):
                a = np.random.default_rng(mode).random(first).astype(dtype)
                b = np.random.default_rng(mode + 9).random(second).astype(dtype)
                transfer_kernel(a, b, n, p, mode)
                take(a, b)
        for symmetric in (0, 1):
            parts = [np.zeros(dense, dtype=dtype) for _ in range(4)]
            setup_kernel(
                coeff, *parts, n, p, 1.0 / nc, 1.0, 0, symmetric, 15, 1
            )
            cf = rng.random(max(p - 1, 0) * n * 8).astype(dtype) + dtype(0.1)
            x, b = rng.random((2, dense)).astype(dtype)
            for mode in range(4):
                for _ in range(3):
                    out = np.zeros(dense, dtype=dtype)
                    apply_kernel(
                        cf, *parts, x, b, out, n, p, 0, symmetric, mode, 0.8
                    )
                    take(out)
        a, b, c = rng.random((3, dense)).astype(dtype)
        for size in (0, 1, min(dense, 16383), min(dense, 16384), dense):
            for mode in (0, 1):
                out = np.zeros_like(a)
                vector_kernel(a, b, c, out, 0.75, -0.25, 0.0, size, mode)
                take(out)

solves = []
for n in (16, 160):
    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * 2)
    cells = CompositeCells(mesh)
    x, y = cells.centers.T
    diffusion = 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)
    source = np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)
    for coarse_fine in ("symmetric", "conservative"):
        operator = CellOperator(
            mesh, diffusion=diffusion, reaction=1.0, cells=cells,
            coarse_fine=coarse_fine, backend="multigrid",
        )
        runs = [operator.solve(source) for _ in range(3)]
        assert all((run == runs[0]).all() for run in runs), "a repeat changed bits"
        solver = operator._fast
        assert solver is not None
        solves.append(
            [solver.iterations, solver.last_residual, solver.rtol, runs[0][::97].tolist()]
        )


# The threads that a call starts (Linux). The earlier ones are told to end first, but may
# still be listed for a moment: compare the ids, not the counts.
def started(call):
    ctypes.CDLL("libgomp.so.1").omp_pause_resource_all(2)  # omp_pause_hard
    before = set(os.listdir("/proc/self/task"))
    call()
    return len(set(os.listdir("/proc/self/task")) - before)


def kernels(n):
    p, dense = 3, 3 * n * n
    a, b, c, d, e, f, g = np.ones((7, dense))
    out, cf = np.zeros(dense), np.ones(2 * n * 8)
    calls = {
        f"apply {mode}": lambda mode=mode: apply_kernel(
            cf, a, b, c, d, e, f, out, n, p, 0, 1, mode, 0.8
        )
        for mode in range(4)
    }
    calls |= {
        f"transfer {mode}": lambda mode=mode: transfer_kernel(a, out, n, p, mode)
        for mode in range(6)
    }
    calls |= {
        f"vector {mode}": lambda mode=mode: vector_kernel(
            a, b, c, out, 1.0, 1.0, 0.0, dense, mode
        )
        for mode in (0, 1)
    }
    return calls


threads = {}
if sys.platform == "linux" and os.environ["PATCHWORK_OPENMP"] == "1":
    solver_calls = {"solve": lambda: operator.solve(source)}  # of the large mesh
    threads["small"] = {name: started(call) for name, call in kernels(64).items()}
    threads["large"] = {
        name: started(call) for name, call in (kernels(256) | solver_calls).items()
    }
print(json.dumps({"digest": digest.hexdigest(), "solves": solves, "threads": threads}))
"""


FORK = r"""
import multiprocessing
import os

import numpy as np
from cunumpy.threads import openmp_threads

from patchwork import AMRHierarchy, CellOperator, CompositeCells


def solve(n, child=False):
    if child and openmp_threads() != 1:
        os._exit(77)  # a threaded kernel would wait forever
    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    cells = CompositeCells(mesh)
    operator = CellOperator(
        mesh, diffusion=1.0, reaction=1.0, cells=cells, backend="multigrid"
    )
    operator.solve(np.ones(len(cells.centers)))
    assert operator._fast is not None


solve(160)
child = multiprocessing.get_context("fork").Process(target=solve, args=(160, True))
child.start()
child.join(60)
exitcode = child.exitcode
child.kill()
print(exitcode)
"""


def _run(threads: str, job: str = JOB):
    env = os.environ | {"PATCHWORK_OPENMP": "1", "OMP_NUM_THREADS": threads}
    if threads == "no OpenMP":
        env |= {"PATCHWORK_OPENMP": "0", "OMP_NUM_THREADS": "4"}
    result = subprocess.run(
        [sys.executable, "-c", job],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.splitlines()[-1])


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
def test_the_cell_kernels_and_the_solver_do_not_depend_on_the_threads() -> None:
    """The kernels to the last bit, the solver to its tolerance and iteration count.

    The sums of the solver are added per thread (and in SIMD lanes with OpenMP), so its
    rounding, but not more, changes with the thread count; at one count the bits repeat
    (the job checks it).
    """
    serial = _run("no OpenMP")
    for threads in ("1", "2", "4"):
        found = _run(threads)
        assert found["digest"] == serial["digest"], threads
        if found["threads"]:
            assert set(found["threads"]["small"].values()) == {0}
            assert set(found["threads"]["large"].values()) == {int(threads) - 1}
        for one, two in zip(found["solves"], serial["solves"], strict=True):
            assert one[0] == two[0], threads
            assert one[1] <= one[2], threads
            assert one[3] == pytest.approx(two[3], rel=1e-9, abs=1e-12), threads


@pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
@pytest.mark.skipif(sys.platform != "linux", reason="forks")
def test_the_solver_finishes_in_a_forked_child() -> None:
    exitcode = _run("3", FORK)
    if exitcode == 77:
        pytest.skip("this cunumpy does not set one thread in forked processes")
    assert exitcode == 0
