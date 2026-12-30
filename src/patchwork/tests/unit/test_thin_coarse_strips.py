"""The cell operator on non-orthogonal maps beside coarse strips one cell wide.

A patch may leave one coarse cell between itself and a wall, a corner or another
patch. The cells there have no neighbour of their own size across the strip, so the
tangential difference of their faces takes the finer (or coarser) cells instead.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    Dirichlet,
    Neumann,
)
from patchwork.maps.mapping import CoordinateMap, Extruded
from patchwork.solvers.cell_operator import CellMultigridBackend

SHEAR = np.array([[1.0, 0.4], [0.2, 1.0]])
CASES = ("x strip", "y strip", "frame", "ring", "gap")
#: In 3D also a patch one cell away from all six walls.
CASES_2D_3D = [(2, case) for case in CASES] + [(3, case) for case in (*CASES, "box")]


class Sheared(CoordinateMap):
    """An affine map with oblique axes: every face vector is exact on it."""

    ndim = 2
    periodic = (False, False)

    def physical(self, logical):
        x, y = logical
        return x + 0.4 * y, 0.2 * x + y

    def inverse(self, physical):
        x, y = physical
        return (x - 0.4 * y) / 0.92, (y - 0.2 * x) / 0.92


def walls(ndim: int) -> list[str]:
    return [f"{axis}_{end}" for axis in "xyz"[:ndim] for end in ("lower", "upper")]


def refine(mesh: AMRHierarchy, case: str) -> AMRHierarchy:
    """Patches of ratio 2 that leave a strip one cell wide, at every resolution."""
    n, m = mesh.level_shape(0)[:2]
    rest = tuple((0, 2 * k) for k in mesh.level_shape(0)[2:])
    middle = (2 * (m // 4), 2 * (3 * m // 4))
    if case == "x strip":
        mesh.add_patch(1, ((2, 2 * n - 2), (0, 2 * m), *rest))
    elif case == "y strip":
        mesh.add_patch(1, ((0, 2 * n), (2, 2 * m - 2), *rest))
    elif case == "frame":
        mesh.add_patch(1, ((2, 2 * n - 2), (2, 2 * m - 2), *rest))
    elif case == "box":
        shape = mesh.level_shape(0)
        mesh.add_patch(1, tuple((2, 2 * k - 2) for k in shape))
    elif case == "ring":
        # level 1 is a ring one cell wide around level 2
        box = ((2 * (n // 4), 2 * (3 * n // 4)), middle)
        mesh.add_patch(1, (*box, *rest))
        finer = tuple((0, 2 * high) for _, high in rest)
        mesh.add_patch(2, (*((2 * a + 2, 2 * b - 2) for a, b in box), *finer))
    else:
        # one coarse cell between two patches
        mesh.add_patch(1, ((2 * (n // 4), n), middle, *rest))
        mesh.add_patch(1, ((n + 2, 2 * (3 * n // 4)), middle, *rest))
    return mesh


def wave(x, y, z=0.0):
    return np.sin(1.7 * x + 1.3 * y + 0.6 * z)


def slope(x, y, z=0.0):
    return np.cos(1.7 * x + 1.3 * y + 0.6 * z)


def wave_error(mesh: AMRHierarchy, faces: dict, **options) -> float:
    """The volume-weighted error of the wave with a reaction of 1."""
    square = 1.7**2 + 1.3**2 + (0.6**2 if mesh.ndim == 3 else 0.0)
    solver = CellOperator(
        mesh, reaction=1.0, faces=faces, **({"backend": "lu"} | options)
    )
    centers = solver.cells.centers.T
    difference = solver.solve(lambda *x: (square + 1.0) * wave(*x)) - wave(*centers)
    volumes = solver.cells.volumes
    return float(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))


def orders(error: Callable[[int], float], sizes: tuple[int, ...]) -> np.ndarray:
    errors = np.array([error(n) for n in sizes])
    return np.log2(errors[:-1] / errors[1:])


@pytest.mark.parametrize("wall", ["value", "gradient"])
@pytest.mark.parametrize(("ndim", "case"), CASES_2D_3D)
def test_a_linear_field_is_exact_beside_a_thin_strip(ndim, case, wall) -> None:
    """On oblique affine axes the reconstructed gradient has no error at all."""
    mapping = Sheared() if ndim == 2 else Extruded(Sheared())
    mesh = refine(
        AMRHierarchy((8, 8, 4)[:ndim], ((0.0, 1.0),) * ndim, map=mapping), case
    )
    gradient = np.array([1.0, 2.0, -0.7])[:ndim]

    def linear(*x):
        return sum(g * value for g, value in zip(gradient, x, strict=True))

    faces: dict[str, Dirichlet | Neumann] = {f: Dirichlet(linear) for f in walls(ndim)}
    if wall == "gradient":
        jacobian = np.eye(ndim)
        jacobian[:2, :2] = SHEAR
        normals = np.linalg.inv(jacobian)
        for axis, name in enumerate("xyz"[:ndim]):
            outward = float(normals[axis] @ gradient / np.linalg.norm(normals[axis]))
            faces[f"{name}_lower"] = Neumann(-outward)
            faces[f"{name}_upper"] = Neumann(outward)
    solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    found = solver.solve(linear)
    np.testing.assert_allclose(
        found, linear(*solver.cells.centers.T), rtol=0.0, atol=1.0e-11
    )


@pytest.mark.parametrize("ratio", [(2, 1), (1, 2), (2, 3), 3], ids=str)
def test_a_linear_field_is_exact_beside_a_patch_one_cell_wide(ratio) -> None:
    """With a ratio of 1 along an axis a fine cell may have coarser neighbours only."""
    mesh = AMRHierarchy(
        (6, 6), ((0.0, 1.0),) * 2, map=Sheared(), refinement_ratio=ratio
    )
    rx, ry = (ratio, ratio) if isinstance(ratio, int) else ratio
    mesh.add_patch(1, ((2 * rx, 3 * rx), (3 * ry, 4 * ry)))
    mesh.add_patch(1, ((4 * rx, 5 * rx), (0, 6 * ry)))

    def linear(x, y):
        return x + 2.0 * y

    faces = {face: Dirichlet(linear) for face in walls(2)}
    solver = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    np.testing.assert_allclose(
        solver.solve(linear), linear(*solver.cells.centers.T), rtol=0.0, atol=1.0e-11
    )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    "name", ["colella", "core_disc", "tokamak", "miller", "square_ring"]
)
def test_thin_strips_keep_second_order(name, case) -> None:
    ring = name in ("miller", "square_ring")

    def error(n: int) -> float:
        mesh = AMRHierarchy((n, 2 * n if ring else n), map=name, periodic=(False, ring))
        faces = {f: Dirichlet(wave) for f in walls(1 if ring else 2)}
        return wave_error(refine(mesh, case), faces)

    assert orders(error, (12, 24, 48)).min() > 1.85


@pytest.mark.parametrize("case", CASES)
def test_thin_strips_keep_second_order_at_walls_with_a_gradient(case) -> None:
    """No fixed value beside the strip hides a wrong flux there (Colella's walls are flat)."""
    faces = {
        "x_lower": Neumann(lambda x, y: -1.7 * slope(x, y)),
        "x_upper": Neumann(lambda x, y: 1.7 * slope(x, y)),
        "y_lower": Neumann(lambda x, y: -1.3 * slope(x, y)),
        "y_upper": Neumann(lambda x, y: 1.3 * slope(x, y)),
    }

    def error(n: int) -> float:
        return wave_error(refine(AMRHierarchy((n, n), map="colella"), case), faces)

    assert orders(error, (12, 24, 48)).min() > 1.8


@pytest.mark.parametrize("case", ["frame", "ring"])
def test_thin_strips_keep_second_order_on_an_extruded_map(case) -> None:
    faces: dict[str, Dirichlet | Neumann] = {f: Dirichlet(wave) for f in walls(3)}
    faces["x_lower"] = Neumann(lambda x, y, z: -1.7 * slope(x, y, z))
    faces["x_upper"] = Neumann(lambda x, y, z: 1.7 * slope(x, y, z))

    def error(n: int) -> float:
        mesh = AMRHierarchy((n, n, n // 2), map="colella")
        return wave_error(refine(mesh, case), faces)

    assert orders(error, (4, 8)).min() > 1.8


@pytest.mark.parametrize(("ndim", "case"), CASES_2D_3D)
def test_the_fluxes_beside_a_thin_strip_are_conservative(ndim, case) -> None:
    """What leaves a cell enters another, and a constant field has no flux."""
    mesh = refine(AMRHierarchy((8, 8, 4)[:ndim], map="colella"), case)
    solver = CellOperator(
        mesh,
        diffusion=lambda x, y, *_: 1.0 + 0.5 * x + 0.3 * y,
        reaction=1.0,
        faces={face: Neumann(0.0) for face in walls(ndim)},
        backend="lu",
    )
    matrix = solver.stiffness
    size = abs(matrix).max()
    ones = np.ones(solver.cells.num_cells)
    assert np.abs(matrix.T @ ones).max() < 1.0e-12 * size
    assert np.abs(matrix @ ones).max() < 1.0e-12 * size


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak"])
def test_a_regrid_to_a_thin_strip_is_solved(name) -> None:
    """Tags two cells from the wall leave one coarse cell, with the default buffer."""
    faces = {face: Dirichlet(wave) for face in walls(2)}
    errors = []
    for n in (12, 24):
        mesh = AMRHierarchy((n, n), map=name)
        mesh.allocate_field("u", halo=1)
        tags = np.zeros((n, n), dtype=bool)
        tags[2:-2] = True
        refined = mesh.regrid({0: tags})
        old = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
        moved = old.rebuild(refined)
        coarse = moved.cells.lattice[moved.cells.level == 0]
        assert set(coarse[:, 0] // 2) == {0, n - 1}
        fresh = CellOperator(refined, reaction=1.0, faces=faces, backend="lu")
        assert abs(moved.stiffness - fresh.stiffness).max() == 0.0
        errors.append(wave_error(refined, faces))
    assert np.log2(errors[0] / errors[1]) > 1.8


@pytest.mark.parametrize("case", ["frame", "ring"])
@pytest.mark.parametrize("name", ["colella", "tokamak"])
def test_multigrid_cycles_solve_beside_thin_strips(name, case) -> None:
    mesh = refine(AMRHierarchy((24, 24), map=name), case)
    faces = {face: Dirichlet(wave) for face in walls(2)}
    source = 5.0 * wave(*CompositeCells(mesh).centers.T)
    direct = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu")
    # a small coarsest level: the default would factorize this mesh directly
    backend = CellMultigridBackend(rtol=1.0e-10, coarsest_unknowns=100)
    iterative = CellOperator(mesh, reaction=1.0, faces=faces, backend=backend)
    found = iterative.solve(source)
    assert iterative.solver.vcycle.num_levels > 2
    assert 1 < iterative.iterations < 25
    np.testing.assert_allclose(found, direct.solve(source), rtol=0.0, atol=1.0e-8)


def test_a_base_of_one_cell_is_still_refused() -> None:
    mesh = AMRHierarchy((6, 1), ((0.0, 1.0),) * 2, map=Sheared())
    with pytest.raises(NotImplementedError, match="at least two"):
        CellOperator(mesh, reaction=1.0)
