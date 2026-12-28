"""The multigrid split over the ranks (`DistributedMultigridBackend`), on one rank and under ``mpirun``."""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sparse
from cunumpy import kernel_testing

from patchwork import AMRHierarchy, DistributedMultigridBackend, NodalPoisson
from patchwork.kernels import csr_apply, csr_relax
from patchwork.solvers import distributed_multigrid
from patchwork.solvers.distributed_multigrid import Bisection, threads_per_rank
from patchwork.solvers.multigrid import coarser_hierarchies
from patchwork.tests.unit import _mpi_multigrid_job

JOB = Path(_mpi_multigrid_job.__file__)
SETUP_JOB = JOB.with_name("_mpi_local_setup_job.py")
MPIRUN = shutil.which("mpirun")


@pytest.mark.parametrize("values", [np.float32, np.float64])
def test_one_rank_gives_what_the_serial_multigrid_gives(capsys, values) -> None:
    """Every case of the job, in this process: the split levels without neighbours."""
    _mpi_multigrid_job.main(values)
    assert "MPI_JOB_OK" in capsys.readouterr().out


@pytest.mark.slow
def test_with_cupy_as_the_active_backend() -> None:
    """The solver stays on the host (cunumpy's stand-in for CuPy, in a new process)."""
    env = os.environ | {
        "CUNUMPY_BACKEND": "cupy", "CUNUMPY_FAKE_CUPY": "1", "OMP_NUM_THREADS": "1"
    }  # fmt: skip
    result = subprocess.run(
        [sys.executable, str(JOB)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


def _run(job: Path, ranks: int, backend: str = "numpy", *arguments: str) -> None:
    """Run ``job`` under ``mpirun``; a rank that waits for another ends at the time limit."""
    assert MPIRUN is not None
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    if backend == "cupy":
        env.update(CUNUMPY_BACKEND="cupy", CUNUMPY_FAKE_CUPY="1")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [
            MPIRUN,
            "-n",
            str(ranks),
            "--oversubscribe",
            sys.executable,
            str(job),
            *arguments,
        ],  # fmt: skip
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


needs_mpirun = pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)


@needs_mpirun
@pytest.mark.parametrize(
    ("ranks", "backend"),
    [
        (3, "numpy"),
        (2, "cupy"),
        pytest.param(2, "numpy", marks=pytest.mark.slow),
        pytest.param(5, "numpy", marks=pytest.mark.slow),
    ],
)
def test_the_ranks_give_what_the_serial_multigrid_gives(
    ranks: int, backend: str
) -> None:
    """The same cycle on any number of ranks; see the job's docstring."""
    _run(JOB, ranks, backend)


@pytest.mark.slow
@needs_mpirun
def test_the_ranks_agree_with_single_precision_values_in_the_serial_cycle() -> None:
    """As users run it: the cycles agree to 1e-5, the solutions as in double."""
    _run(JOB, 2, "numpy", "single")


@pytest.mark.slow
@needs_mpirun
@pytest.mark.parametrize("ranks", [2, 5])
def test_no_rank_sets_up_the_whole_mesh(ranks: int) -> None:
    """The levels from each rank's part are those of the whole numbering; see the job."""
    _run(SETUP_JOB, ranks)


@pytest.mark.parametrize("parts", [1, 3, 8, 13])
def test_the_bisection_balances_points_with_holes(parts: int) -> None:
    axes = np.meshgrid(*[np.arange(40)] * 3, indexing="ij")
    points = np.stack(axes, -1).reshape(-1, 3)
    # a plate with a hole, as an electrode, and half of the box empty
    x, y, z = points.T
    points = points[~((x > 10) & (x < 25) & (y**2 + z**2 > 200)) & (z < 20)]
    owner = Bisection(points, parts).owner(points)
    counts = np.bincount(owner, minlength=parts)
    assert counts.size == parts
    assert counts.max() < 1.15 * len(points) / parts


@pytest.mark.parametrize("parts", [1, 5, 8])
def test_the_boxes_of_the_bisection_hold_their_parts(parts: int) -> None:
    """The boxes of the parts cover the lattice once and agree with `Bisection.owner`."""
    cells = np.array([11, 6])
    axes = np.meshgrid(*(np.arange(n + 1) for n in cells), indexing="ij")
    lattice = np.stack(axes, -1).reshape(-1, 2)
    split = Bisection(lattice[lattice.sum(axis=1) > 6], parts)
    owner = np.full(len(lattice), -1)
    for part in range(parts):
        low, high = split.box(part, cells)
        inside = np.all((lattice >= low) & (lattice <= high), axis=1)
        assert np.all(owner[inside] == -1)
        owner[inside] = part
    np.testing.assert_array_equal(owner, split.owner(lattice))


def test_a_bisection_into_more_parts_than_points() -> None:
    points = np.zeros((1, 2), dtype=np.int64)
    assert Bisection(points, 5).owner(points)[0] in range(5)
    assert Bisection(points[:0], 3).owner(points).size == 1


def _matrix() -> tuple[sparse.csr_matrix, np.ndarray]:
    """Rows of a random matrix with its diagonal (the first 20 do not couple)."""
    rng = np.random.default_rng(0)
    dense = np.where(rng.random((50, 60)) < 0.2, rng.standard_normal((50, 60)), 0.0)
    dense[:20, :20] = 0.0
    dense[np.arange(50), np.arange(50)] = 5.0
    return sparse.csr_matrix(dense), dense


@pytest.mark.parametrize("version", ["host", "numpy", "cuda"])
def test_the_kernels_apply_and_relax_rows(version: str) -> None:
    matrix, dense = _matrix()
    rows = (
        matrix.indptr.astype(np.int64),
        matrix.indices.astype(np.int64),
        matrix.data,
    )
    rng = np.random.default_rng(1)
    x, b = rng.standard_normal(60), rng.standard_normal(50)

    def run(module, name: str, args: tuple, count: int) -> None:
        if version == "cuda":
            if shutil.which("c++") is None:
                pytest.skip("no C++ compiler")
            kernel_testing.emulate_cuda_kernel(
                module.kernel.cuda_kernel, *args, n_threads=count
            )
            assert module.kernel.cuda_kernel.n_threads_from(args) == count
        elif version == "numpy":
            path = f"patchwork.kernels.{name}.{name}_numpy"
            getattr(importlib.import_module(path), name)(*args)
        else:
            module.kernel(*args)

    out = b.copy()
    run(csr_apply, "csr_apply", (*rows, 0.5, -2.0, 2, x, out), 50)
    np.testing.assert_allclose(out, 0.5 * b - 2.0 * dense @ x, rtol=1e-13, atol=1e-13)
    relaxed = x.copy()
    run(csr_relax, "csr_relax", (*rows, 0, 20, 2, b, relaxed), 20)
    # the rows of the colour are solved, and nothing else has changed
    np.testing.assert_allclose((dense @ relaxed)[:20], b[:20], atol=1e-13)
    np.testing.assert_array_equal(relaxed[20:], x[20:])


def test_boxes_with_odd_bounds_coarsen_if_they_fill_the_rectangle() -> None:
    boxes = [((0, 13), (0, 24)), ((13, 32), (0, 24))]
    split = AMRHierarchy(base_shape=(32, 24), base_boxes=boxes)
    whole = AMRHierarchy(base_shape=(32, 24))
    shapes = [mesh.base_shape for mesh in coarser_hierarchies(split, 10)]
    assert shapes
    assert shapes == [mesh.base_shape for mesh in coarser_hierarchies(whole, 10)]
    hole = AMRHierarchy(base_shape=(32, 24), base_boxes=boxes[:1])
    assert not list(coarser_hierarchies(hole, 10))


def test_the_threads_of_a_rank(monkeypatch) -> None:
    class Node:
        """Three ranks of a node: two on cores 0-3, one on cores 2-7."""

        def __init__(self, cores: list[int]) -> None:
            self.cores = cores

        def Get_size(self) -> int:
            return 3

        def Split_type(self, _: int) -> Node:
            return self

        def allgather(self, cores: list[int]) -> list[list[int]]:
            assert cores == self.cores
            return [[0, 1, 2, 3], [0, 1, 2, 3], [2, 3, 4, 5, 6, 7]]

        def Free(self) -> None:
            pass

    for cores, share in ((range(4), 1), (range(2, 8), 4)):
        monkeypatch.setattr(
            distributed_multigrid.os, "sched_getaffinity",
            lambda _, cores=cores: set(cores), raising=False,
        )  # fmt: skip
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        assert threads_per_rank(Node(list(cores))) == share
        monkeypatch.setenv("OMP_NUM_THREADS", "3,1")
        assert threads_per_rank(Node(list(cores))) == 3


def test_errors_and_options() -> None:
    backend = DistributedMultigridBackend(rtol=1e-6)
    assert "rtol=1e-06" in repr(backend)
    solver = NodalPoisson(AMRHierarchy(base_shape=(16, 16)), backend=backend)
    with pytest.raises(ValueError, match="this rank's"):
        solver.solver.solve(np.zeros(3))
    nothing = solver.solver.solve(np.zeros(solver.rows.size))
    assert not nothing.any() and solver.solver.iterations == 0
    solver.solver._stiffness = None
    with pytest.raises(ValueError, match="without a reaction"):
        solver.solver.update_reaction(np.zeros(solver.nodes.num_nodes))
    named = NodalPoisson(
        AMRHierarchy(base_shape=(16, 16)), backend="distributed-multigrid"
    )
    ones = np.ones(named.nodes.num_nodes)
    direct = NodalPoisson(AMRHierarchy(base_shape=(16, 16)))
    np.testing.assert_allclose(named.solve(ones), direct.solve(ones), atol=1e-10)
