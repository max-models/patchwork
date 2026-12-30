"""The block-split Poisson solve (`BlockPoisson`, `BlockMultigrid`), on one rank and under ``mpirun``."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import mpiarray as mpa
import numpy as np
import pytest
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    BlockMultigridBackend,
    BlockPoisson,
    Dirichlet,
    EmbeddedDirichlet,
    Neumann,
    NodalPoisson,
    PetscBackend,
)
from patchwork.kernels import (
    block_cg,
    block_chebyshev,
    block_prolong,
    block_restrict,
    block_stencil,
)
from patchwork.solvers.block_multigrid import (
    BlockMultigrid,
    coarser_cuts,
    coarser_shape,
    interpolation,
    layout_index,
    layout_rows,
)
from patchwork.solvers.block_poisson import default_backend

NEEDS_PETSC = pytest.mark.skipif(
    importlib.util.find_spec("petsc4py") is None, reason="needs petsc4py"
)
BACKENDS = [
    pytest.param(lambda: PetscBackend(rtol=1e-12), marks=NEEDS_PETSC, id="petsc"),
    pytest.param(
        lambda: BlockMultigridBackend(rtol=1e-12, coarsest_nodes=30),
        id="block-multigrid",
    ),
]

JOB = Path(__file__).with_name("_mpi_block_job.py")
MPIRUN = shutil.which("mpirun")
SHAPE = (25, 21)
BOUNDS = ((0.0, 1.0), (0.0, 0.8))


def _layout(shape=SHAPE, **kwargs) -> mpa.Layout:
    return mpa.Layout(shape, comm=MPI.COMM_SELF, **kwargs)


def _whole(faces, embedded=(), periodic=(False, False)):
    cells = tuple(n if p else n - 1 for n, p in zip(SHAPE, periodic, strict=True))
    solver = NodalPoisson(
        AMRHierarchy(
            base_shape=cells, bounds=BOUNDS, periodic=periodic, comm=MPI.COMM_SELF
        ),
        faces=faces,
        embedded=embedded,
    )
    hierarchy = solver.nodes.hierarchy
    numbers = solver.nodes.patch_nodes(hierarchy.patches[0])
    return solver, numbers[: SHAPE[0], : SHAPE[1]]


#: Block multigrids whose levels give the kernels' arguments: a periodic axis, 3D,
#: and even grids (their coarse rows reach two nodes), with a fixed body.
KERNEL_CASES = {
    "periodic": ((25, 21), (False, True), False),
    "3d": ((9, 8, 7), (False, False, False), False),
    "even-body": ((24, 20), (False, False), True),
}


def block_levels(name: str) -> list:
    """The levels of the block multigrid of case ``name`` of `KERNEL_CASES`."""
    shape, periodic, body = KERNEL_CASES[name]
    names = ("x_lower", "x_upper", "y_lower", "y_upper", "z_lower", "z_upper")
    faces = {
        face: Dirichlet(0.1 * k)
        for k, face in enumerate(names[: 2 * len(shape)])
        if not periodic[k // 2]
    }
    embedded = []
    if body:
        embedded = [
            EmbeddedDirichlet(
                lambda p: (p[0] - 0.4) ** 2 + (p[1] - 0.5) ** 2 < 0.04, 1.0
            )
        ]
    block = BlockPoisson(
        _layout(shape, periodic=periodic),
        ((0.0, 1.0),) * len(shape),
        periodic=periodic,
        faces=faces,
        embedded=embedded,
        backend=BlockMultigridBackend(coarsest_nodes=10),
    )
    return block.system.levels


def kernel_arguments(level, seed: int) -> dict:
    """Arguments of the five block kernels on ``level``, with random vectors."""
    rng = np.random.default_rng(seed)
    stencil = level.stencil
    local = stencil.coef.shape[1]
    box = int(np.prod(stencil.box))
    geometry = (stencil.shape, stencil.ghost, stencil.shifts, stencil.coef)
    cases = {
        f"stencil-{residual}": (
            block_stencil.kernel,
            (*geometry, rng.standard_normal(box), rng.standard_normal(local),
             residual, 2, np.zeros(local)),
        )
        for residual in (0, 1)
    }  # fmt: skip
    own = np.zeros(3, dtype=np.int64)
    for zero, keep, a, into in ((1, 1, 0.0, box), (0, 1, 0.3, box), (0, 0, 0.0, local),
                                (0, 0, 0.3, box)):  # fmt: skip
        cases[f"chebyshev-{zero}-{keep}-{a}-{into}"] = (
            block_chebyshev.kernel,
            (*geometry, a, 0.7, zero, keep, 2,
             rng.standard_normal(local), rng.standard_normal(box),
             rng.standard_normal(local), stencil.ghost if into == box else own,
             np.zeros(into)),
        )  # fmt: skip
    for direction in (0, 1):
        cases[f"cg-{direction}"] = (
            block_cg.kernel,
            (stencil.shape, stencil.ghost, 0.4, direction, 2,
             *(rng.standard_normal(local) for _ in range(3)), np.zeros(box),
             rng.standard_normal(local)),
        )  # fmt: skip
    transfer = getattr(level, "transfer", None)
    if transfer is not None:
        cells = int(np.prod(transfer.cbox))
        tables = (transfer.shape, transfer.cbox)
        steps = (transfer.left, transfer.right, transfer.weight, transfer.active)
        cases["prolong"] = (
            block_prolong.kernel,
            (
                *tables,
                *steps,
                rng.standard_normal(cells),
                transfer.ghost,
                2,
                rng.standard_normal(box),
            ),
        )
        cases["restrict"] = (
            block_restrict.kernel,
            (*tables, transfer.start, transfer.fine, transfer.share, *steps,
             rng.standard_normal(local), 2, np.zeros(cells)),
        )  # fmt: skip
    return cases


def _run(kernel, arguments: tuple) -> list:
    """Run ``kernel`` on copies of ``arguments``; the arrays afterwards."""
    copies = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in arguments)
    kernel(*copies)
    return [a for a in copies if isinstance(a, np.ndarray) and a.dtype == float]


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(KERNEL_CASES))
def test_the_compiled_block_kernels_give_what_the_numpy_ones_give(name: str) -> None:
    """Every kernel on every level, every mode, Pyccel against NumPy."""
    if importlib.util.find_spec("pyccel") is None:
        pytest.skip("needs Pyccel")
    for depth, level in enumerate(block_levels(name)):
        for case, (kernel, arguments) in kernel_arguments(level, depth).items():
            results = {}
            for implementation in ("numpy", "pyccel"):
                with xp.kernels.use_host_kernel_implementation(implementation):
                    results[implementation] = _run(kernel, arguments)
            for a, b in zip(*results.values(), strict=True):
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, err_msg=case)


def _interpolated(fine, coarse, c: np.ndarray) -> np.ndarray:
    """``P c`` on the fine level's own nodes, through the levels' boxes."""
    x = np.zeros(int(np.prod(fine.stencil.box)))
    coarse_box = np.zeros(int(np.prod(coarse.stencil.box)))
    coarse.stencil.interior(coarse_box)[...] = c.reshape(
        coarse.stencil.interior(coarse_box).shape
    )
    fine.transfer.correct(x, coarse_box)
    return fine.stencil.interior(x).ravel()


@pytest.mark.parametrize("name", sorted(KERNEL_CASES))
def test_the_stencil_is_the_rows_and_restriction_the_transposed_interpolation(
    name: str,
) -> None:
    """The kernels' operator is the assembled one; ``<P^T r, c> = <r, P c>``."""
    rng = np.random.default_rng(5)
    levels = block_levels(name)
    # a coarse level whose rows reach two nodes (two ghost layers)
    assert any(int(level.stencil.ghost.max()) == 2 for level in levels)
    for fine, coarse in zip(levels[:-1], levels[1:], strict=True):
        x = rng.standard_normal(fine.rows.local)
        np.testing.assert_allclose(
            fine.product(x), fine.rows.matrix @ x, rtol=1e-12, atol=1e-12
        )
        r = rng.standard_normal(fine.rows.local)
        c = rng.standard_normal(coarse.rows.local)
        corrected = _interpolated(fine, coarse, c)
        restricted = fine.transfer.restrict(r, np.empty(coarse.rows.local))
        np.testing.assert_allclose(restricted @ c, r @ corrected, rtol=1e-12)
        # prolongation reproduces a constant away from the fixed nodes
        constant = _interpolated(fine, coarse, np.ones(coarse.rows.local))
        np.testing.assert_allclose(constant, fine.active.astype(float), atol=1e-12)


def test_the_rows_are_numbered_as_mpiarray_numbers_the_blocks() -> None:
    cuts = ((0, 4, 9, 12), (0, 3, 7))
    shape = (12, 7)
    index = np.stack(
        [axis.ravel() for axis in np.meshgrid(*map(np.arange, shape), indexing="ij")],
        axis=1,
    )
    rows = layout_rows(index, cuts, (3, 2)).reshape(shape)
    np.testing.assert_array_equal(rows, mpa.block_numbering(shape, cuts))
    np.testing.assert_array_equal(layout_index(rows.ravel(), cuts, (3, 2)), index)


def test_the_coarser_lattice() -> None:
    """Every other node, cut where the blocks hold them; a block left empty stops it."""
    assert coarser_cuts([[0, 4, 9]], (9,), (5,), (False,)) == [[0, 2, 5]]
    assert coarser_cuts([[0, 1, 9]], (9,), (5,), (False,)) == [[0, 1, 5]]
    assert coarser_cuts([[0, 1, 2, 9]], (9,), (5,), (False,)) is None
    assert coarser_cuts([[0, 4, 8]], (8,), (4,), (True,)) == [[0, 2, 4]]
    index = np.stack(np.meshgrid(np.arange(9), np.arange(8), indexing="ij"), -1)
    matrix = interpolation(index.reshape(-1, 2), (9, 8), (5, 4), (False, True))
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
    # an axis of three nodes is not coarsened
    assert coarser_shape((3, 9), (False, False)) == (3, 5)
    assert coarser_cuts([[0, 1, 3], [0, 9]], (3, 9), (3, 5), (False,) * 2) == [
        [0, 1, 3],
        [0, 5],
    ]
    short = interpolation(np.array([[1, 4], [2, 3]]), (3, 9), (3, 5), (False,) * 2)
    np.testing.assert_allclose(short.toarray()[0, 7], 1.0)  # node (1, 4) is (1, 2)
    np.testing.assert_allclose(short.toarray()[1, [11, 12]], 0.5)
    # the nodes of the coarse lattice are nodes of the fine one
    on_coarse = (index[..., 0] % 2 == 0) & (index[..., 1] % 2 == 0)
    assert (matrix[on_coarse.ravel()].getnnz(axis=1) == 1).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_block_gives_what_the_whole_grid_gives(backend) -> None:
    faces = {
        "x_lower": Dirichlet(lambda x, y: np.sin(3 * y)),
        "y_upper": Neumann(0.4),
    }
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.4) ** 2 < 0.04, 2.0
    )
    whole, numbers = _whole(faces, [body])
    x, y = whole.nodes.coordinates.T
    source = np.exp(-x) * np.cos(y)
    block = BlockPoisson(
        _layout(),
        BOUNDS,
        faces=faces,
        embedded=[body],
        backend=backend(),
    )
    potential = block.solve(source[numbers])
    np.testing.assert_allclose(potential, whole.solve(source)[numbers], atol=1e-9)
    assert block.num_unknowns == whole.free.size
    assert block.shape == SHAPE


@pytest.mark.parametrize("backend", BACKENDS)
def test_new_face_values_need_no_assembly(backend) -> None:
    time = {"t": 0.0}
    faces = {"x_lower": Dirichlet(lambda x, y: time["t"] + 0 * y)}
    whole, numbers = _whole(faces)
    block = BlockPoisson(_layout(), BOUNDS, faces=faces, backend=backend())
    source = np.zeros(SHAPE)
    time["t"] = 3.0
    matrix = block.matrix
    block.set_conditions()
    whole.set_conditions()
    np.testing.assert_allclose(
        block.solve(source), whole.solve(np.zeros(whole.nodes.num_nodes))[numbers],
        atol=1e-8,
    )  # fmt: skip
    assert block.matrix is matrix
    block.set_conditions(faces={"x_upper": Dirichlet(-1.0)})
    whole.set_conditions(faces={"x_upper": Dirichlet(-1.0)})
    np.testing.assert_allclose(
        block.solve(source), whole.solve(np.zeros(whole.nodes.num_nodes))[numbers],
        atol=1e-8,
    )  # fmt: skip


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_periodic_grid_keeps_its_wrap_on_one_block(backend) -> None:
    periodic = (False, True)
    whole, numbers = _whole({}, periodic=periodic)
    x, y = whole.nodes.coordinates.T
    source = np.sin(2 * np.pi * y / 0.8) * x
    block = BlockPoisson(
        _layout(periodic=periodic),
        BOUNDS,
        periodic=periodic,
        backend=backend(),
    )
    np.testing.assert_allclose(
        block.solve(source[numbers]), whole.solve(source)[numbers], atol=1e-9
    )


def test_what_it_refuses() -> None:
    with pytest.raises(ValueError, match="unknown faces"):
        BlockPoisson(_layout(), BOUNDS, faces={"z_lower": Dirichlet(0.0)})
    with pytest.raises(ValueError, match="axes must order"):
        BlockPoisson(_layout(), BOUNDS, axes=(0, 0))
    with pytest.raises(ValueError, match="singular"):
        BlockPoisson(
            _layout(), BOUNDS, faces={face: Neumann(0.0) for face in
                                      ("x_lower", "x_upper", "y_lower", "y_upper")},
        )  # fmt: skip
    block = BlockPoisson(_layout(), BOUNDS)
    with pytest.raises(ValueError, match="source of the block"):
        block.solve(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="unknown faces"):
        block.set_conditions(faces={"inner": Dirichlet(0.0)})
    with pytest.raises(ValueError, match="solves a BlockPoisson"):
        NodalPoisson(
            AMRHierarchy(base_shape=(4, 4), bounds=BOUNDS, comm=MPI.COMM_SELF),
            backend=BlockMultigridBackend(),
        )


def test_the_default_backend() -> None:
    """The block multigrid, with or without petsc4py."""
    assert isinstance(default_backend(), BlockMultigridBackend)
    assert isinstance(BlockPoisson(_layout(), BOUNDS).system, BlockMultigrid)


def test_the_block_multigrid_starts_from_the_last_solution() -> None:
    faces = {"x_lower": Dirichlet(1.0)}
    block = BlockPoisson(
        _layout(), BOUNDS, faces=faces, backend=BlockMultigridBackend(coarsest_nodes=30)
    )
    system = block.system
    assert isinstance(system, BlockMultigrid)
    assert len(system.levels) > 2
    source = np.ones(SHAPE)
    first = block.solve(source)
    assert system.iterations > 2
    np.testing.assert_allclose(block.solve(source), first)
    assert system.iterations == 0  # the last solution already solves it
    assert system.residuals[-1] <= system.rtol
    # nothing to solve: zero, and the next solve starts from zero
    np.testing.assert_array_equal(system.solve_local(np.zeros(source.size)), 0.0)
    assert system.iterations == 0


def test_the_block_multigrid_says_when_it_does_not_converge() -> None:
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.4) ** 2 < 0.04, 1.0
    )
    for embedded in ([], [body]):  # CG, then BiCGStab
        block = BlockPoisson(
            _layout(),
            BOUNDS,
            faces={"x_lower": Dirichlet(1.0)},
            embedded=embedded,
            backend=BlockMultigridBackend(
                rtol=1e-14, max_iterations=1, coarsest_nodes=30
            ),
        )
        with pytest.raises(RuntimeError, match="did not converge in 1 iterations"):
            block.solve(np.ones(SHAPE))


@pytest.mark.parametrize("periodic", [False, True])
def test_the_block_multigrid_graph_gives_the_gpu_solution(periodic: bool) -> None:
    """The captured V-cycle on the real GPU against a direct solve of the assembled rows."""
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy cannot compile CUDA kernels")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    if not xp.is_gpu(xp.zeros(1)):
        pytest.skip("run with CUNUMPY_BACKEND=cupy")
    from scipy.sparse.linalg import spsolve

    shape = (33, 33)
    periodic_axes = (periodic, False)
    faces = {
        "y_lower": Dirichlet(0.5),
        "y_upper": Neumann(-0.2),
    }
    if not periodic:
        faces.update({"x_lower": Dirichlet(0.5), "x_upper": Dirichlet(-0.5)})
    block = BlockPoisson(
        _layout(shape, periodic=periodic_axes),
        ((0.0, 1.0), (0.0, 1.0)),
        periodic=periodic_axes,
        faces=faces,
        backend=BlockMultigridBackend(coarsest_nodes=30),
    )
    system = block.system
    x, y = np.meshgrid(
        np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij"
    )
    source = np.exp(-((x - 0.4) ** 2 + (y - 0.6) ** 2) / 0.02)
    expected = spsolve(
        block.matrix.tocsc(), np.asarray(block.right_hand_side(source)).ravel()
    ).reshape(shape)
    device = block.solve(xp.asarray(source))
    assert xp.is_gpu(device)
    if not periodic:
        assert system._graph is not None and system._graph[0].captured
        assert system._cg is not None
        assert system._cg["down"].captured and system._cg["up"].captured
    assert system._coarsest.on_device
    np.testing.assert_allclose(
        xp.to_numpy(device), expected, rtol=0, atol=1e-8 * abs(expected).max()
    )
    # a second right-hand side reuses the graph
    other = source * (1.0 + x)
    expected_other = spsolve(
        block.matrix.tocsc(), np.asarray(block.right_hand_side(other)).ravel()
    ).reshape(shape)
    result = block.solve(xp.asarray(other))
    np.testing.assert_allclose(
        xp.to_numpy(result),
        expected_other,
        rtol=0,
        atol=1e-8 * abs(expected_other).max(),
    )


@pytest.mark.parametrize(
    ("shape", "coarsest_nodes", "levels"), [((33, 33), 2000, 1), ((65, 65), 300, 3)]
)
def test_the_block_multigrid_captures_its_device_cg(
    shape: tuple[int, ...], coarsest_nodes: int, levels: int
) -> None:
    """One rank on the real GPU: each CG step is two captured graphs, one or more levels."""
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy makes no CUDA graphs")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    if not xp.is_gpu(xp.zeros(1)):
        pytest.skip("run with CUNUMPY_BACKEND=cupy")
    from scipy.sparse.linalg import spsolve

    faces = {
        "x_lower": Dirichlet(0.5),
        "x_upper": Dirichlet(-0.5),
        "y_lower": Dirichlet(0.5),
        "y_upper": Neumann(-0.2),
    }
    block = BlockPoisson(
        _layout(shape),
        ((0.0, 1.0), (0.0, 1.0)),
        faces=faces,
        backend=BlockMultigridBackend(coarsest_nodes=coarsest_nodes),
    )
    system = block.system
    assert len(system.levels) == levels
    x, y = np.meshgrid(
        np.linspace(0, 1, shape[0]), np.linspace(0, 1, shape[1]), indexing="ij"
    )
    source = np.exp(-((x - 0.4) ** 2 + (y - 0.6) ** 2) / 0.02)
    result = block.solve(xp.asarray(source))
    assert xp.is_gpu(result)
    assert system._cg is not None
    assert system._cg["down"].captured and system._cg["up"].captured
    expected = spsolve(
        block.matrix.tocsc(), np.asarray(block.right_hand_side(source)).ravel()
    ).reshape(shape)
    np.testing.assert_allclose(
        xp.to_numpy(result), expected, rtol=0, atol=1e-8 * abs(expected).max()
    )


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize(
    "ranks",
    [
        pytest.param(2, marks=pytest.mark.slow),
        3,
        pytest.param(4, marks=pytest.mark.slow),
    ],
)
def test_the_blocks_give_what_the_whole_grid_gives(ranks: int) -> None:
    """Every split of the ranks over the axes; see the job's docstring."""
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(JOB)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
        env=env,
    )

    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]
