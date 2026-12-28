"""The distributed FFT solve of a split grid (`BlockFFT`) on one rank; ``mpirun`` in test_block_poisson."""

from __future__ import annotations

from functools import partial

import mpiarray as mpa
import numpy as np
import pytest
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    BlockFFT,
    BlockFFTBackend,
    BlockPoisson,
    Dirichlet,
    EmbeddedDirichlet,
    Neumann,
    NodalPoisson,
)
from patchwork.solvers.block_fft import _eigenvalues, _factor, _sweep

CASES = {
    "3d slab": dict(
        shape=(17, 12, 10),
        periodic=(False, True, True),
        bounds=((0.0, 1.0), (0.0, 0.8), (0.0, 0.7)),
        faces={"x_upper": Dirichlet(lambda x, y, z: 1.0 + y * z)},
    ),
    "neumann": dict(
        shape=(13, 15),
        periodic=(False, False),
        bounds=((0.0, 1.0), (0.0, 1.2)),
        faces={
            "x_lower": Dirichlet(1.0),
            "x_upper": Dirichlet(-0.5),
            "y_lower": Neumann(0.3),
            "y_upper": Neumann(-0.2),
        },
    ),
    "odd periodic": dict(
        shape=(11, 9), periodic=(True, False), bounds=((0.0, 1.0), (0.0, 1.0)), faces={}
    ),
}


def _whole(case):
    shape, periodic = case["shape"], case["periodic"]
    cells = tuple(n if p else n - 1 for n, p in zip(shape, periodic, strict=True))
    solver = NodalPoisson(
        AMRHierarchy(
            base_shape=cells,
            bounds=case["bounds"],
            periodic=periodic,
            comm=MPI.COMM_SELF,
        ),
        faces=case["faces"],
    )
    numbers = solver.nodes.patch_nodes(solver.nodes.hierarchy.patches[0])
    return solver, numbers[tuple(slice(0, n) for n in shape)]


def _block(case, precision="double", **kwargs):
    layout = mpa.Layout(
        case["shape"], comm=MPI.COMM_SELF, periodic=case["periodic"], **kwargs
    )
    return BlockPoisson(
        layout,
        case["bounds"],
        periodic=case["periodic"],
        faces=case["faces"],
        backend=BlockFFTBackend(precision=precision),
    )


@pytest.mark.parametrize("precision, tolerance", [("double", 1e-12), ("single", 1e-6)])
@pytest.mark.parametrize("name", CASES)
def test_one_block_gives_what_the_whole_grid_gives(
    name: str, precision: str, tolerance: float
) -> None:
    case = CASES[name]
    whole, numbers = _whole(case)
    x = whole.nodes.coordinates
    source = np.cos(3 * x[:, 0]) * (1 + x[:, 1] ** 2)
    block = _block(case, precision)
    assert isinstance(block.system, BlockFFT)
    assert block.system.moves == 0  # nothing split: no redistribution
    potential = block.solve(source[numbers])
    assert potential.dtype == np.float64  # the result is double in either precision
    reference = whole.solve(source)[numbers]
    np.testing.assert_allclose(
        potential, reference, atol=tolerance * abs(reference).max()
    )
    assert block.num_unknowns == whole.free.size


def test_new_face_values_need_no_assembly() -> None:
    case = dict(CASES["neumann"])
    whole, numbers = _whole(case)
    block = _block(case)
    faces = {"x_upper": Dirichlet(2.0), "y_lower": Neumann(-1.0)}
    block.set_conditions(faces=faces)
    whole.set_conditions(faces=faces)
    source = np.ones(case["shape"])
    np.testing.assert_allclose(
        block.solve(source), whole.solve(np.ones(whole.nodes.num_nodes))[numbers],
        atol=1e-12,
    )  # fmt: skip


@pytest.mark.parametrize("n", [1, 2, 7, 8])
def test_the_real_fft_keeps_the_eigenvalues_of_its_half_spectrum(n: int) -> None:
    whole = _eigenvalues("periodic", n, 0.5)
    half = _eigenvalues("periodic", n, 0.5, real=True)
    assert half.size == n // 2 + 1
    np.testing.assert_array_equal(half, whole[: half.size])


def test_the_eigenvalues_of_the_periodic_second_difference() -> None:
    n, h = 6, 0.5
    stencil = 2 * np.eye(n) - np.roll(np.eye(n), 1, 0) - np.roll(np.eye(n), -1, 0)
    k = np.arange(n)
    modes = np.exp(2j * np.pi * np.outer(k, k) / n)
    # every Fourier vector is an eigenvector, with the eigenvalue of its wave number
    np.testing.assert_allclose(
        stencil / h**2 @ modes, modes * _eigenvalues("periodic", n, h), atol=1e-12
    )
    assert _eigenvalues("dirichlet", 5, 1.0)[[0, -1]].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("rows", [1, 2, 9])
def test_the_factored_lines_solve_their_tridiagonal_systems(rows: int) -> None:
    rng = np.random.default_rng(4)
    off, diagonal = -4.0, 8.0 + rng.random(5)
    upper, inverse = _factor(diagonal, rows, off)
    data = rng.standard_normal((rows, 5))
    solution = data.copy()
    _sweep(solution, upper, inverse, off)
    for mode in range(5):
        matrix = (
            np.diag(np.full(rows, diagonal[mode]))
            + off * np.eye(rows, k=1)
            + off * np.eye(rows, k=-1)
        )
        np.testing.assert_allclose(matrix @ solution[:, mode], data[:, mode])


def test_what_it_refuses() -> None:
    case = CASES["odd periodic"]
    layout = mpa.Layout(case["shape"], comm=MPI.COMM_SELF, periodic=case["periodic"])
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2 < 0.04, 1.0
    )
    with pytest.raises(ValueError, match="no embedded bodies"):
        BlockPoisson(
            layout, case["bounds"], periodic=case["periodic"], embedded=[body],
            backend=BlockFFTBackend(),
        )  # fmt: skip
    with pytest.raises(ValueError, match="same kind of condition"):
        BlockPoisson(
            layout, case["bounds"], periodic=case["periodic"],
            faces={"y_upper": Neumann(0.0)}, backend=BlockFFTBackend(),
        )  # fmt: skip
    with pytest.raises(ValueError, match="Cartesian"):
        BlockPoisson(
            mpa.Layout((5, 5), comm=MPI.COMM_SELF), ((0.0, 1.0), (0.0, 1.0)),
            geometry="cylindrical", faces={"x_upper": Dirichlet(0.0)},
            backend=BlockFFTBackend(),
        )  # fmt: skip
    with pytest.raises(ValueError, match="solves a BlockPoisson"):
        NodalPoisson(
            AMRHierarchy(base_shape=(4, 4), bounds=case["bounds"], comm=MPI.COMM_SELF),
            backend=BlockFFTBackend(),
        )
    assert "Dirichlet" in BlockFFTBackend.refuses(["periodic"] * 2, shape=(4, 4))
    kinds = ["dirichlet", "periodic"]
    assert "pencil" in BlockFFTBackend.refuses(kinds, shape=(9, 3), size=4)
    assert "2 x 4" in BlockFFTBackend.refuses(kinds, shape=(7, 4), size=4)
    assert BlockFFTBackend.refuses(kinds, shape=(8, 4), size=4) is None
    # with the blocks' grid only the ranks along the lines need nodes there
    slab = ["dirichlet", "periodic", "periodic"]
    nodes = (65, 64, 64)
    assert BlockFFTBackend.refuses(slab, shape=nodes, size=32) is None
    assert "2 x 80" in BlockFFTBackend.refuses(slab, shape=nodes, size=80)
    refused = partial(BlockFFTBackend.refuses, slab, size=80)
    assert refused(shape=nodes, grid=(5, 4, 4)) is None
    assert "2 x 80" in refused(shape=nodes, grid=(40, 2, 1))  # one node per rank
    # 16 ranks beside the lines, but 11 modes of the half spectrum on 20 nodes
    assert "2 x 80" in refused(shape=(65, 20, 20), grid=(5, 4, 4))
    # in 2D the pencil has only the lines' axis to cut
    kinds = ["dirichlet", "periodic"]
    assert "2 x 4" in BlockFFTBackend.refuses(kinds, shape=(7, 8), size=4, grid=(2, 2))
    assert "workers=2" in repr(BlockFFTBackend(workers=2))
    assert "'single'" in repr(BlockFFTBackend(precision="single"))
    with pytest.raises(ValueError, match="precision 'half'"):
        BlockFFTBackend(precision="half")
