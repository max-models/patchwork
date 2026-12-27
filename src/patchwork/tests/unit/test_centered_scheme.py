"""The centered scheme of `NodalPoisson`: strongly anisotropic coefficients.

The coefficient acts on the gradient at the cell centre, so a conductivity
along the field that is 1e9 times the one across it does not leak across.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import sympy

from patchwork import (
    AMRHierarchy,
    ColellaMap,
    CompositeEdges,
    Dirichlet,
    EmbeddedDirichlet,
    LinearSystem,
    LUBackend,
    Neumann,
    NodalPoisson,
)
from patchwork.spaces.mass import (
    centered_stiffness_blocks,
    smallest_eigenvalue,
    stiffness_blocks,
)

X, Y = sympy.symbols("x y")


def _function(expression: sympy.Expr) -> Callable[..., np.ndarray]:
    function = sympy.lambdify((X, Y), expression, "numpy")
    return lambda x, y: np.broadcast_to(function(x, y), np.shape(x)).astype(float)


def _along_contours(
    temperature: sympy.Expr, points: np.ndarray, ratio: float
) -> np.ndarray:
    """``ratio b b + (I - b b)`` with ``b`` along the contours; the identity where they have none."""
    gx, gy = (_function(sympy.diff(temperature, s))(*points) for s in (X, Y))
    square = gx**2 + gy**2
    square = np.where(square == 0.0, 1.0, square)
    along = np.stack((-gy, gx), axis=1)
    return (
        np.eye(2)
        + (ratio - 1.0)
        * along[:, :, None]
        * along[:, None, :]
        / (square[:, None, None])
    )


#: a saddle at (0.02, 0.11), off the grid lines, between two O-points; zero on the boundary
X_POINT = (
    sympy.cos(sympy.pi * X)
    * sympy.cos(sympy.pi * Y)
    * (1 + 15 * (Y - sympy.Rational(7, 100)) ** 2)
    * (1 + X / 5)
)


def _leak(n: int, ratio: float, refine: bool = False, mass: str = "centered") -> float:
    """The numerical diffusion across the field, relative to the physical one."""
    mesh = AMRHierarchy((n, n), ((-0.5, 0.5), (-0.5, 0.5)))
    if refine:
        mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    solver = NodalPoisson(mesh, mass=mass)
    nodes = solver.nodes
    solver = NodalPoisson(
        mesh,
        mass=mass,
        nodes=nodes,
        coefficient=_along_contours(X_POINT, nodes.cell_centers.T, ratio),
    )
    source = _function(-sympy.diff(X_POINT, X, 2) - sympy.diff(X_POINT, Y, 2))(
        *nodes.coordinates.T
    )
    exact = _function(X_POINT)(*nodes.coordinates.T)
    weight = nodes.volumes * source
    return float(weight @ exact / (weight @ solver.solve(source)) - 1.0)


def test_little_leaks_across_the_field_at_an_x_point() -> None:
    """The limits of 128 and 256 cells; the lumped scheme leaks 1e5 times more."""
    assert abs(_leak(128, 1e9)) < 0.1
    assert abs(_leak(256, 1e9)) < 0.01
    assert _leak(64, 1e9, mass="lumped") > 1e5


def test_the_leak_across_a_refined_x_point() -> None:
    """Coarse-fine edges cost accuracy on coarse meshes only."""
    assert abs(_leak(128, 1e9, refine=True)) < 0.2
    assert abs(_leak(256, 1e9, refine=True)) < 0.01


def test_a_new_coefficient_equals_a_fresh_solver() -> None:
    mesh = AMRHierarchy((32, 32), ((-0.5, 0.5), (-0.5, 0.5)))
    mesh.add_patch(level=1, box=((16, 48),) * 2)
    solver = NodalPoisson(mesh, mass="centered")
    # without a coefficient: the consistent operator, the load of the control volumes
    consistent, lumped = NodalPoisson(mesh, mass="consistent"), NodalPoisson(mesh)
    assert abs(solver.matrix - consistent.matrix).max() < 1e-13
    np.testing.assert_allclose((solver.load - lumped.load).data, 0.0, atol=1e-15)
    source = np.cos(solver.nodes.coordinates.sum(axis=1))
    np.testing.assert_allclose(
        solver.solve(source), solver.solve_reduced(solver.load @ source), rtol=1e-12
    )
    unit = np.tile(np.eye(2), (solver.nodes.cell_size.shape[0], 1, 1))
    solver.set_coefficient(unit)
    assert abs(solver.matrix - consistent.matrix).max() < 1e-13
    tensor = _along_contours(X_POINT, solver.nodes.cell_centers.T, 1e6)
    solver.set_coefficient(tensor)
    fresh = NodalPoisson(mesh, mass="centered", coefficient=tensor)
    assert abs(solver.matrix - fresh.matrix).max() == 0.0
    np.testing.assert_allclose(solver.solve(source), fresh.solve(source), rtol=1e-5)


def _moved(first: int) -> AMRHierarchy:
    mesh = AMRHierarchy((32, 32), ((-0.5, 0.5), (-0.5, 0.5)))
    for corner in (first, 40):
        mesh.add_patch(level=1, box=((corner, corner + 8),) * 2)
    return mesh


def test_a_rebuild_after_a_move_equals_a_fresh_solver() -> None:
    def tensor(mesh: AMRHierarchy) -> np.ndarray:
        centers = NodalPoisson(mesh).nodes.cell_centers.T
        return _along_contours(X_POINT, centers, 1e6)

    old, new = _moved(8), _moved(16)
    solver = NodalPoisson(old, mass="centered", coefficient=tensor(old))
    rebuilt = solver.rebuild(new, coefficient=tensor(new))
    fresh = NodalPoisson(new, mass="centered", coefficient=tensor(new))
    assert rebuilt.mass == "centered"
    assert rebuilt.assembled_rows < fresh.assembled_rows
    assert abs(rebuilt.matrix - fresh.matrix).max() < 1e-12 * abs(fresh.matrix).max()


@pytest.mark.parametrize("ndim", [2, 3])
def test_the_blocks_give_the_energy_of_a_linear_potential(ndim: int) -> None:
    rng = np.random.default_rng(3)
    size = 0.5 + rng.random((4, ndim))
    root = rng.standard_normal((4, ndim, ndim))
    tensor = root @ np.swapaxes(root, 1, 2) + np.eye(ndim)
    slope = rng.standard_normal(ndim)
    corners = np.array(
        [[(k >> axis) & 1 for axis in range(ndim)] for k in range(2**ndim)]
    )
    values = (corners[None] * size[:, None, :]) @ slope
    blocks = centered_stiffness_blocks(size, tensor)
    energy = np.einsum("mi,mij,mj->m", values, blocks, values)
    exact = np.prod(size, axis=1) * np.einsum("i,mij,j->m", slope, tensor, slope)
    np.testing.assert_allclose(energy, exact, rtol=1e-12)
    np.testing.assert_allclose(
        smallest_eigenvalue(tensor), np.linalg.eigvalsh(tensor)[:, 0]
    )
    # only a constant has no energy: no checkerboard
    assert np.linalg.eigvalsh(blocks)[:, 1].min() > 1e-2
    # an isotropic coefficient (no field: b = 0) is the consistent scheme
    np.testing.assert_allclose(
        centered_stiffness_blocks(size, np.tile(3.0 * np.eye(ndim), (4, 1, 1))),
        3.0 * stiffness_blocks(size, lumped=False),
        atol=1e-13,
    )


@pytest.mark.parametrize(
    ("ndim", "periodic"),
    [(2, (True, True)), (2, (False, False)), (3, (False, True, True))],
)
@pytest.mark.parametrize("mapped", [False, True])
def test_no_checkerboard_survives(
    ndim: int, periodic: tuple[bool, ...], mapped: bool
) -> None:
    """Without Dirichlet faces around, only the constant has no energy."""
    mesh = AMRHierarchy(
        (6,) * ndim, periodic=periodic, map=ColellaMap(ndim, 0.05) if mapped else None
    )
    field = np.arange(1.0, ndim + 1.0) / np.linalg.norm(np.arange(1.0, ndim + 1.0))
    tensor = np.eye(ndim) + 1e6 * np.outer(field, field)
    tensor = np.tile(tensor, (6**ndim, 1, 1))
    faces = {
        f"{'xyz'[axis]}_{side}": Neumann(0.0)
        for axis in range(2)
        for side in ("lower", "upper")
        if not periodic[axis]
    }
    pinned = [0]
    if ndim == 3:  # one axis fixed: a checkerboard of the other two would stay
        faces, pinned = {"x_upper": Neumann(0.0)}, []
    solver = NodalPoisson(
        mesh, mass="centered", faces=faces, coefficient=tensor, pinned=pinned
    )
    isotropic = NodalPoisson(mesh, mass="consistent", faces=faces, pinned=pinned)
    lowest = np.linalg.eigvalsh(solver.matrix.toarray())[0]
    # k_perp = 1: at least the isotropic operator
    assert lowest > 0.99 * np.linalg.eigvalsh(isotropic.matrix.toarray())[0]


def _manufactured(
    mesh: AMRHierarchy, exact: sympy.Expr, tensor: list[list[sympy.Expr]]
) -> float:
    """The L2 error for ``-div(K grad u) = f`` with a tensor in physical components."""
    potential = _function(exact)
    slope = [sympy.diff(exact, s) for s in (X, Y)]
    flux = [sum(tensor[i][j] * slope[j] for j in range(2)) for i in range(2)]
    source = _function(-(sympy.diff(flux[0], X) + sympy.diff(flux[1], Y)))
    faces = {
        f"{'xy'[axis]}_{side}": Dirichlet(potential)
        for axis in range(2)
        for side in ("lower", "upper")
        if not mesh.periodic[axis]
    }
    nodes = NodalPoisson(mesh, faces=faces).nodes
    centers = nodes.cell_centers.T
    values = np.array([[_function(k)(*centers) for k in row] for row in tensor])
    solver = NodalPoisson(
        mesh,
        faces=faces,
        nodes=nodes,
        mass="centered",
        coefficient=np.moveaxis(values, 2, 0),
    )
    points = nodes.coordinates.T
    error = solver.solve(source(*points)) - potential(*points)
    return float(np.sqrt(np.sum(error**2 * nodes.volumes)))


def _mapped_mesh(name: str, n: int, refine: bool) -> AMRHierarchy:
    if name == "tokamak":  # the core of the map is a third of the cells
        mesh = AMRHierarchy((3 * n, 3 * n), map="tokamak")
        box = ((n, 5 * n),) * 2
    elif name == "annulus":
        mesh = AMRHierarchy(
            (n, 4 * n),
            ((1.0, 2.0), (0.0, 2.0 * np.pi)),
            periodic=(False, True),
            map="annulus",
        )
        box = ((n // 2, 3 * n // 2), (n, 4 * n))
    else:
        mesh = AMRHierarchy(
            (2 * n, 2 * n), map=ColellaMap(2, 0.08) if name == "colella" else None
        )
        box = ((n, 3 * n),) * 2
    if refine:
        mesh.add_patch(level=1, box=box)
    return mesh


@pytest.mark.parametrize("refine", [False, True])
@pytest.mark.parametrize("name", ["cartesian", "annulus", "colella", "tokamak"])
def test_a_manufactured_solution_converges_at_second_order(
    name: str, refine: bool
) -> None:
    exact = sympy.sin(2 * X + Y / 2) * sympy.cos(Y - X / 3)
    tensor = [
        [8 + X * Y / 4, 2 + X / 3],
        [2 + X / 3, 4 + sympy.sin(X) / 2],
    ]
    errors = [
        _manufactured(_mapped_mesh(name, n, refine), exact, tensor) for n in (8, 16, 32)
    ]
    orders = np.log2(np.divide(errors[:-1], errors[1:]))
    assert orders.min() > 1.85, (errors, orders)


@pytest.mark.parametrize("ndim", [2, 3])
def test_an_identity_map_gives_the_cartesian_operator(ndim: int) -> None:
    def mesh(**kwargs: object) -> AMRHierarchy:
        box = AMRHierarchy((8,) * ndim, **kwargs)  # type: ignore[arg-type]
        box.add_patch(level=1, box=((4, 12),) * ndim)
        return box

    plain, mapped = mesh(), mesh(map=ColellaMap(ndim, 0.0))
    count = NodalPoisson(plain).nodes.cell_size.shape[0]
    root = np.random.default_rng(5).standard_normal((count, ndim, ndim))
    tensor = np.eye(ndim) + root @ np.swapaxes(root, 1, 2)
    first, second = (
        NodalPoisson(one, mass="centered", coefficient=tensor)
        for one in (plain, mapped)
    )
    assert second.nodes.mapped
    difference = abs(first.matrix - second.matrix).max()
    assert difference < 1e-12 * abs(first.matrix).max()


def test_what_the_scheme_refuses() -> None:
    mesh = AMRHierarchy((8, 8))
    count = 64
    solver = NodalPoisson(mesh, mass="centered")
    indefinite = np.tile([[1.0, 2.0], [2.0, 1.0]], (count, 1, 1))
    skew = np.tile([[2.0, 1.0], [0.0, 2.0]], (count, 1, 1))
    for mass in ("lumped", "consistent", "centered"):
        one = NodalPoisson(mesh, mass=mass)
        for bad in (indefinite, -1.0, 0.0, np.full((count, 2), -1.0)):
            with pytest.raises(ValueError, match="positive"):
                one.set_coefficient(bad)
        with pytest.raises(ValueError, match="symmetric"):
            one.set_coefficient(skew)
        with pytest.raises(ValueError, match="finite"):
            one.set_coefficient(np.nan)
    edges = CompositeEdges(solver.nodes)
    with pytest.raises(ValueError, match="not per edge"):
        solver.set_coefficient(edge_coefficient=np.ones(edges.num_edges))
    body = EmbeddedDirichlet(lambda points: points[0] > 0.9, 1.0)
    with pytest.raises(ValueError, match="mass='lumped'"):
        NodalPoisson(mesh, mass="centered", embedded=(body,))
    for backend in ("fft", "multigrid", "distributed-multigrid"):
        with pytest.raises(ValueError, match="stencil|anisotropic"):
            NodalPoisson(mesh, mass="centered", backend=backend)
    mapped = NodalPoisson(AMRHierarchy((8, 8), map=ColellaMap(2, 0.05)))
    with pytest.raises(NotImplementedError, match="mass='centered'"):
        mapped.set_coefficient(np.tile([[2.0, 1.0], [1.0, 2.0]], (count, 1, 1)))


@pytest.mark.parametrize("scale", [1.0, 8.85e-12])
@pytest.mark.parametrize("mass", ["lumped", "consistent", "centered"])
def test_the_checks_are_relative_to_the_size_of_the_tensor(
    mass: str, scale: float
) -> None:
    mesh = AMRHierarchy((8, 8))
    solver = NodalPoisson(mesh, mass=mass)
    skew = np.tile([[2.0, 1.0], [0.0, 2.0]], (64, 1, 1))
    slightly = np.tile([[1e9, 1.0], [0.0, 1.0]], (64, 1, 1))
    # a difference far below the entries but far above round-off
    hidden = np.tile([[5e8 + 1.0, 5e8 + 2e3], [5e8, 5e8 + 1.0]], (64, 1, 1))
    for bad in (skew, slightly, hidden):
        with pytest.raises(ValueError, match="symmetric"):
            solver.set_coefficient(scale * bad)
    with pytest.raises(ValueError, match="positive"):
        solver.set_coefficient(scale * np.array([[1.0, 2.0]] * 64) * [1.0, -1.0])
    # round-off in the symmetry is fine, also that of single precision
    good = np.tile([[2.0, 0.7], [0.7, 1.0]], (64, 1, 1))
    good[:, 0, 1] *= 1.0 + 1e-15
    solver.set_coefficient(scale * good)
    good[:, 0, 1] *= 1.0 + 1e-7
    solver.set_coefficient((scale * good).astype(np.float32))
    with pytest.raises(TypeError, match="complex"):
        solver.set_coefficient(scale * (1.0 + 1.0j))
    with pytest.raises(TypeError, match="complex"):  # NumPy only warns for an array
        solver.set_coefficient(np.full(64, scale * (1.0 + 1.0j)))
    if mass != "centered":
        mapped = NodalPoisson(AMRHierarchy((8, 8), map=ColellaMap(2, 0.05)), mass=mass)
        with pytest.raises(NotImplementedError, match="mass='centered'"):
            mapped.set_coefficient(scale * np.tile([1.0, 50.0], (64, 1)))
        mapped.set_coefficient(scale * np.full((64, 2), 3.0))


def _solved(backend: str, ratio: float) -> tuple[np.ndarray, NodalPoisson]:
    mesh = AMRHierarchy((64, 64), ((-0.5, 0.5), (-0.5, 0.5)))
    solver = NodalPoisson(mesh, mass="centered", backend=backend)
    solver.set_coefficient(_along_contours(X_POINT, solver.nodes.cell_centers.T, ratio))
    return solver.solve(np.cos(solver.nodes.coordinates.sum(axis=1))), solver


def test_auto_takes_the_lu_at_any_ratio() -> None:
    """Above the size where it takes a multigrid otherwise, which does not converge here."""
    direct, _ = _solved("lu", 1e9)
    auto, solver = _solved("auto", 1e9)
    assert solver.free.size > 2000
    assert "LU" in solver.backend.reason
    np.testing.assert_allclose(auto, direct, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    ("cells", "ratio", "petsc", "backend"),
    [
        ((64, 64), 1.0, True, "petsc"),
        ((64, 64), 100.0, True, "lu"),
        ((16, 16, 16), 1.0, True, "petsc"),
        ((16, 16, 16), 100.0, True, "petsc"),
        ((16, 16, 16), 1.0e6, True, "lu"),
        ((16, 16, 16), 1.0, False, "lu"),
        ((40, 40, 40), 1.0e6, True, "petsc"),  # too large for the LU
    ],
)
def test_auto_weighs_the_anisotropy_against_the_size(
    cells: tuple[int, ...],
    ratio: float,
    petsc: bool,
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The LU fills in on 3D meshes, where PETSc converges at a moderate ratio."""
    from patchwork.solvers import distributed
    from patchwork.solvers.backends import AutoBackend

    class Assembled(LUBackend):
        """Keeps the system and solves nothing."""

        def setup(self, system: LinearSystem) -> None:  # type: ignore[override]
            return None

    monkeypatch.setattr(distributed, "has_petsc", lambda: petsc)
    direction = np.arange(1.0, len(cells) + 1.0)
    direction /= np.linalg.norm(direction)
    tensor = np.eye(len(cells)) + (ratio - 1.0) * np.outer(direction, direction)
    solver = NodalPoisson(
        AMRHierarchy(cells),
        mass="centered",
        coefficient=np.tile(tensor, (int(np.prod(cells)), 1, 1)),
        backend=Assembled(),
    )
    assert solver.system.anisotropy == pytest.approx(ratio, rel=1e-6)
    assert AutoBackend().resolve(solver.system)[0].name == backend


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("ratio", [1.0, 1.0e6])
def test_what_auto_takes_on_several_ranks(
    monkeypatch: pytest.MonkeyPatch, ndim: int, ratio: float
) -> None:
    """The LU on every rank for a strong anisotropy in 2D only: it is too large in 3D."""
    from patchwork.solvers.backends import AutoBackend

    class TwoRanks:
        def Get_size(self) -> int:
            return 2

    monkeypatch.setattr("patchwork.solvers.distributed.has_petsc", lambda: True)
    tensor = np.diag([ratio] + [1.0] * (ndim - 1))
    mesh = AMRHierarchy((6,) * ndim)
    solver = NodalPoisson(
        mesh, mass="centered", coefficient=np.tile(tensor, (6**ndim, 1, 1))
    )
    system = replace(solver.system, comm=TwoRanks())
    backend, reason = AutoBackend().resolve(system)
    assert backend.name == "petsc"
    assert ("LU on every rank" in reason) == (ndim == 2 and ratio > 10.0)


def test_petsc_solves_a_moderate_ratio() -> None:
    pytest.importorskip("petsc4py")
    direct, _ = _solved("lu", 1e3)
    iterative, _ = _solved("petsc", 1e3)
    np.testing.assert_allclose(iterative, direct, atol=1e-6 * np.abs(direct).max())


def test_petsc_goes_on_when_the_true_residual_is_too_large() -> None:
    """From the solution it has, not with the weaker fallback."""
    pytest.importorskip("petsc4py")
    _, solver = _solved("petsc", 1e3)
    assert not solver.solver.fell_back
    assert solver.solver._solved()


@pytest.mark.skipif(
    shutil.which("mpirun") is None
    or importlib.util.find_spec("mpi4py") is None
    or importlib.util.find_spec("petsc4py") is None,
    reason="needs mpirun, mpi4py and petsc4py",
)
@pytest.mark.parametrize("ranks", [2, 4])
def test_auto_solves_a_strong_anisotropy_on_several_ranks(ranks: int) -> None:
    """At 1e6 the algebraic multigrid stops far from the solution or does not converge."""
    job = Path(__file__).with_name("_mpi_anisotropic_job.py")
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    mpirun = ["timeout", "-k", "5", "100", "mpirun"]  # stops the ranks too
    command = [*mpirun, "-n", str(ranks), "--oversubscribe", sys.executable, str(job)]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, env=env
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-3000:]
