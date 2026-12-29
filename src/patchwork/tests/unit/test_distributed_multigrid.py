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

from patchwork import AMRHierarchy, DistributedMultigridBackend, Neumann, NodalPoisson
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


@pytest.mark.parametrize("version", ["host", "numpy", "pyccel", "cuda"])
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("values", [np.float32, np.float64])
def test_the_kernels_apply_and_relax_rows(version: str, index, values) -> None:
    matrix, dense = _matrix()
    rows = (
        matrix.indptr.astype(index),
        matrix.indices.astype(index),
        matrix.data,
    )
    rng = np.random.default_rng(1)
    x, b = rng.standard_normal(60), rng.standard_normal(50)

    def run(module, name: str, args: tuple, count: int) -> None:
        if version == "cuda":
            if shutil.which("c++") is None:
                pytest.skip("no C++ compiler")
            types = {"Index": index}
            if module is csr_apply:
                types["Real"] = values
            kernel_testing.emulate_cuda_kernel(
                module.kernel.cuda_kernel.instantiate(**types), *args, n_threads=count
            )
            assert module.kernel.cuda_kernel.n_threads_from(args) == count
        elif version == "numpy":
            path = f"patchwork.kernels.{name}.{name}_numpy"
            getattr(importlib.import_module(path), name)(*args)
        elif version == "pyccel":
            host = module.kernel.host_kernel.kernel
            if shutil.which("pyccel") is None:
                pytest.skip("Pyccel is not installed")
            assert host.available("pyccel"), host.errors
            host.get("pyccel")(*args)
        else:
            module.kernel(*args)

    # matrix and vectors in the same precision
    data, vector, out = (v.astype(values) for v in (matrix.data, x, b))
    product, rounding = dense @ x, 200 * float(np.finfo(values).eps)
    run(csr_apply, "csr_apply", (*rows[:2], data, 0.5, -2.0, 2, vector, out), 50)
    np.testing.assert_allclose(out, 0.5 * b - 2.0 * product, rtol=0, atol=rounding)
    out = np.full(50, np.nan, dtype=values)  # not read with keep = 0
    run(csr_apply, "csr_apply", (*rows[:2], data, 0.0, 1.0, 2, vector, out), 50)
    np.testing.assert_allclose(out, product, rtol=0, atol=rounding)
    relaxed = x.copy()
    run(csr_relax, "csr_relax", (*rows, 0, 20, 2, b, relaxed), 20)
    # the rows of the colour are solved, and nothing else has changed
    np.testing.assert_allclose((dense @ relaxed)[:20], b[:20], atol=1e-13)
    np.testing.assert_array_equal(relaxed[20:], x[20:])


def _refined(**options) -> tuple[NodalPoisson, np.ndarray]:
    """A 3D solver with split levels above the least work for threads, and a source."""
    mesh = AMRHierarchy(base_shape=(24, 24, 24))
    mesh.add_patch(level=1, box=((12, 36),) * 3)
    solver = NodalPoisson(mesh, backend=DistributedMultigridBackend(**options))
    x = solver.nodes.coordinates.T
    return solver, np.exp(-sum((c - 0.45) ** 2 for c in x) / 0.02)


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_the_threads_change_only_the_rounding(smoother: str) -> None:
    found = []
    for threads in (1, 2, 4):
        solver, source = _refined(num_threads=threads, smoother=smoother)
        assert solver.solver.num_distributed > 1
        found.append((solver.solve(source), solver.solver.iterations))
    for potential, iterations in found[1:]:
        assert iterations == found[0][1]
        np.testing.assert_allclose(
            potential, found[0][0], rtol=0, atol=1e-12 * abs(found[0][0]).max()
        )


def test_long_indices_where_short_ones_do_not_fit(monkeypatch) -> None:
    solver, source = _refined(num_threads=1)
    expected = solver.solve(source)
    rows = solver.solver.levels[0].matrix
    assert rows.columns.dtype == rows.pointers.dtype == np.int32
    monkeypatch.setattr(
        distributed_multigrid, "index_type",
        lambda n: np.int32 if n < 150000 else np.int64,
    )  # fmt: skip
    solver, _ = _refined(num_threads=1)
    kinds = {level.matrix.columns.dtype for level in solver.solver.levels}
    assert kinds == {np.dtype(np.int32), np.dtype(np.int64)}
    # vector instructions add the products of a row in another order for each width of the indices
    np.testing.assert_allclose(
        solver.solve(source), expected, rtol=0, atol=1e-12 * abs(expected).max()
    )


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_solve_after_a_source_with_a_nan(smoother: str) -> None:
    solver, source = _refined(num_threads=2, smoother=smoother, max_iterations=20)
    expected = solver.solve(source)
    broken = source.copy()
    broken[source.size // 2] = np.nan
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(broken)
    np.testing.assert_array_equal(solver.solve(source), expected)


def _kind(solver: NodalPoisson) -> type:
    """The precision of the cycle."""
    return solver.solver.levels[0].b.dtype.type


@pytest.mark.parametrize("size", [1e-100, 1e100])
def test_a_source_of_any_size(size: float) -> None:
    solver, source = _refined()
    assert _kind(solver) is np.float32
    expected, iterations = solver.solve(source), solver.solver.iterations
    found = solver.solve(size * source)
    assert solver.solver.iterations == iterations
    np.testing.assert_allclose(
        found / size, expected, rtol=0, atol=1e-9 * abs(expected).max()
    )


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_cycle_of_any_size_is_close_to_the_solution(smoother: str) -> None:
    solver, source = _refined(smoother=smoother)
    right = source[solver.rows]
    solution = solver.solver.solve(right)
    cycle = solver.solver.cycle(right)
    assert abs(cycle - solution).max() < 0.1 * abs(solution).max()
    scaled = solver.solver.cycle(1e-60 * right) / 1e-60
    np.testing.assert_allclose(scaled, cycle, rtol=0, atol=1e-5 * abs(cycle).max())


def test_the_directions_are_conjugate() -> None:
    """At a jump of the coefficient the cycle alone, without them, converges slowly."""
    solver, source = _refined()
    centers = solver.nodes.cell_centers.T
    inside = sum((c - 0.5) ** 2 for c in centers) < 0.06
    solver.set_coefficient(np.where(inside, 1e4, 1.0))
    solver.solve(source)
    assert solver.solver.iterations <= 17


@pytest.mark.parametrize("size", [1e-35, 1e35])
def test_diagonals_beyond_single_precision(size: float) -> None:
    """The same pattern goes to double precision and back."""
    solver, source = _refined()
    expected, iterations = solver.solve(source), solver.solver.iterations
    solver.set_coefficient(np.full(len(solver.nodes.cell_centers), size))
    assert _kind(solver) is np.float64
    found = solver.solve(source)
    assert abs(solver.solver.iterations - iterations) <= 1
    np.testing.assert_allclose(
        found * size, expected, rtol=0, atol=1e-8 * abs(expected).max()
    )
    solver.set_coefficient(None)
    assert _kind(solver) is np.float32
    np.testing.assert_allclose(
        solver.solve(source), expected, rtol=0, atol=1e-12 * abs(expected).max()
    )


def test_a_nearly_singular_operator_keeps_double_precision() -> None:
    """No flux through any face and a tiny reaction: single precision took 20 iterations."""
    mesh = AMRHierarchy(base_shape=(128, 128))
    mesh.add_patch(level=1, box=((64, 192), (64, 192)))
    faces = {f: Neumann(0.0) for f in ("x_lower", "x_upper", "y_lower", "y_upper")}
    solver = NodalPoisson(mesh, faces=faces, backend=DistributedMultigridBackend())
    assert solver.solver.singular and _kind(solver) is np.float32
    x = solver.nodes.coordinates.T
    source = np.exp(-sum((c - 0.45) ** 2 for c in x) / 0.02)
    for reaction, kind in ((1.0, np.float32), (1e-7, np.float64)):
        solver.set_reaction(np.full(solver.nodes.num_nodes, reaction))
        assert _kind(solver) is kind
        potential = solver.solve(source)
        assert solver.solver.iterations <= 8
        # the integral of the reaction is that of the source
        total = float(solver.volumes @ source)
        found = reaction * float(solver.volumes @ potential)
        np.testing.assert_allclose(found, total, rtol=1e-4)


FORK = """
import os, signal, sys, numpy as np
from patchwork import AMRHierarchy, DistributedMultigridBackend, NodalPoisson
backend = DistributedMultigridBackend(num_threads=2, smoother=sys.argv[1])
solver = NodalPoisson(AMRHierarchy(base_shape=(192, 192)), backend=backend)
source = np.ones(solver.nodes.num_nodes)
solver.solve(source)
child = os.fork()
if child == 0:
    signal.alarm(20)  # a child that waits for the parent's threads
    solver.solve(source)
    os._exit(0)
print("FORKED", os.waitpid(child, 0)[1])
"""


@pytest.mark.skipif(sys.platform != "linux", reason="forks")
@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_forked_child_solves_after_a_threaded_solve(smoother: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", FORK, smoother],
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert "FORKED 0" in done.stdout, done.stderr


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


@pytest.mark.parametrize(
    ("name", "shape", "box"),
    [
        ("annulus", (32, 32), ((16, 32), (16, 32))),
        ("tokamak", (24, 24), ((12, 24), (12, 24))),
        ("core_disc", (24, 24), ((12, 24), (12, 24))),
        ("colella", (16, 16), ((8, 16), (8, 16))),
        ("square_ring", (16, 16), ((8, 16), (8, 16))),
    ],
)
def test_mapped_meshes_match_the_lu(name, shape, box) -> None:
    mesh = AMRHierarchy(base_shape=shape, map=name)
    mesh.add_patch(level=1, box=box)
    solver = NodalPoisson(mesh, backend=DistributedMultigridBackend())
    source = np.cos(3.0 * solver.nodes.coordinates[:, 0])
    exact = NodalPoisson(mesh).solve(source)
    assert np.allclose(solver.solve(source), exact, atol=1e-8 * abs(exact).max())
    assert solver.solver.iterations <= 50


def test_auto_takes_the_distributed_multigrid_on_a_mapped_mesh() -> None:
    mesh = AMRHierarchy(base_shape=(48, 48), map="annulus")
    mesh.add_patch(level=1, box=((24, 48), (24, 48)))
    solver = NodalPoisson(mesh, backend="auto")
    assert solver.backend.choose(solver.system).name == "distributed-multigrid"
    assert "distributed-multigrid" in solver.backend.reason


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
