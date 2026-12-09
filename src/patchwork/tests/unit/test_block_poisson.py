"""The block-split Poisson solve (`BlockPoisson`, `BlockMultigrid`), on one rank and under ``mpirun``."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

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


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize("ranks", [2, 3, 4])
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
