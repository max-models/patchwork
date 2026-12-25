"""Bodies with a prescribed normal derivative (`EmbeddedNeumann`) in `NodalPoisson`."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    Neumann,
    NodalPoisson,
)
from patchwork.spaces.boundaries import _surface_normals

FACES = ("x_lower", "x_upper", "y_lower", "y_upper")
RADIUS = 0.37


def _disc(points: np.ndarray) -> np.ndarray:
    return np.sum(np.asarray(points) ** 2, axis=0) < RADIUS**2


def _radial(points: np.ndarray) -> np.ndarray:
    return points / np.linalg.norm(points, axis=0)


def _logarithm(x, y):
    """``ln(r / a)``: its normal derivative on the circle ``r = a`` is ``1 / a``."""
    return np.log(np.maximum(np.hypot(x, y), RADIUS) / RADIUS)


def _circle_error(
    cells: int, normal=None, refine: bool = False, outer: float = 0.9
) -> float:
    """The largest error of ``ln(r / a)`` around a Neumann disc, away from it."""
    mesh = AMRHierarchy(base_shape=(cells, cells), bounds=((-1.0, 1.0),) * 2)
    if refine:
        mesh.add_patch(level=1, box=((cells // 2, 3 * cells // 2),) * 2)
    solver = NodalPoisson(
        mesh,
        faces={face: Dirichlet(_logarithm) for face in FACES},
        embedded=[EmbeddedNeumann(_disc, 1.0 / RADIUS, normal=normal)],
    )
    potential = solver.solve(np.zeros(solver.nodes.num_nodes))
    x, y = solver.nodes.coordinates.T
    r = np.hypot(x, y)
    spacing = (1.0 if refine else 2.0) / cells
    sample = (r > RADIUS + 2.0 * spacing) & (r < outer)
    return float(np.abs(potential - _logarithm(x, y))[sample].max())


def test_estimated_normals_match_the_exact_ones() -> None:
    """The chords' normal is the circle's and the sphere's to round-off of the curvature."""
    angle = np.linspace(0.0, 2.0 * np.pi, 17)
    points = RADIUS * np.stack((np.cos(angle), np.sin(angle)))
    normal = _surface_normals(_disc, points, np.full(angle.size, 0.02))
    assert np.abs(normal - _radial(points)).max() < 1e-3

    rng = np.random.default_rng(3)
    directions = rng.normal(size=(3, 20))
    points = RADIUS * directions / np.linalg.norm(directions, axis=0)
    normal = _surface_normals(_disc, points, np.full(20, 0.02))
    assert np.abs(normal - _radial(points)).max() < 1e-3


def test_a_body_without_an_outside_has_no_normal() -> None:
    with pytest.raises(ValueError, match="no surface normal"):
        _surface_normals(
            lambda points: np.ones(points.shape[1], dtype=bool),
            np.zeros((2, 1)),
            np.array([0.1]),
        )


def test_the_logarithm_around_a_neumann_disc_converges() -> None:
    """Second order where the gradient is normal to the surface, as for ln(r)."""
    errors = [_circle_error(cells) for cells in (24, 48, 96)]
    assert errors[1] < errors[0] / 3.0
    assert errors[2] < errors[1] / 2.0
    assert errors[2] < 3e-4
    # the given normals give the same answer
    assert _circle_error(48, normal=_radial) == pytest.approx(errors[1], rel=1e-2)


def test_a_refined_patch_over_the_body_keeps_the_answer() -> None:
    """A patch around the body: its rows are those of the patch's cells.

    The error stays that of the coarse mesh: for this smooth potential the
    coarse–fine interface dominates, as it does around a Dirichlet body.
    """
    refined = _circle_error(48, refine=True, outer=0.49)
    assert refined < 1.5 * _circle_error(48, outer=0.49)


def test_an_insulator_in_a_uniform_field() -> None:
    """Zero normal derivative: the field of a cylinder in a uniform field, first order."""

    def exact(x, y):
        r2 = np.maximum(x * x + y * y, RADIUS**2)
        return -x * (1.0 + RADIUS**2 / r2)

    errors = []
    for cells in (32, 64):
        mesh = AMRHierarchy(base_shape=(cells, cells), bounds=((-1.0, 1.0),) * 2)
        solver = NodalPoisson(
            mesh,
            faces={face: Dirichlet(exact) for face in FACES},
            embedded=[EmbeddedNeumann(_disc)],
        )
        potential = solver.solve(np.zeros(solver.nodes.num_nodes))
        x, y = solver.nodes.coordinates.T
        outside = x * x + y * y >= RADIUS**2
        errors.append(np.abs(potential - exact(x, y))[outside].max())
        # nodes inside are no unknowns and hold zero
        assert np.all(potential[~outside] == 0.0)
    assert errors[1] < errors[0]
    assert errors[1] < 0.03


def _spherical(*coordinates):
    """``-a^2 / rho``: its normal derivative on the sphere ``rho = a`` is 1."""
    rho = np.sqrt(sum(c * c for c in coordinates))
    return -(RADIUS**2) / np.maximum(rho, RADIUS)


def test_a_neumann_sphere_in_3d() -> None:
    cells = 24
    mesh = AMRHierarchy(base_shape=(cells,) * 3, bounds=((-1.0, 1.0),) * 3)
    faces = {
        f"{a}_{s}": Dirichlet(_spherical) for a in "xyz" for s in ("lower", "upper")
    }
    solver = NodalPoisson(mesh, faces=faces, embedded=[EmbeddedNeumann(_disc, 1.0)])
    potential = solver.solve(np.zeros(solver.nodes.num_nodes))
    coordinates = solver.nodes.coordinates.T
    rho = np.linalg.norm(coordinates, axis=0)
    sample = (rho > RADIUS + 4.0 / cells) & (rho < 0.9)
    error = np.abs(potential - _spherical(*coordinates))[sample].max()
    assert error < 2e-3


def test_a_neumann_sphere_in_the_rz_plane() -> None:
    """The ring rows (1/r d/dr) take the surface derivative too."""
    errors = []
    for cells in (16, 32, 64):
        mesh = AMRHierarchy(
            base_shape=(cells, 2 * cells),
            bounds=((0.0, 1.0), (-1.0, 1.0)),
            geometry="cylindrical",
        )
        solver = NodalPoisson(
            mesh,
            faces={
                face: Dirichlet(_spherical)
                for face in ("x_upper", "y_lower", "y_upper")
            },
            embedded=[EmbeddedNeumann(_disc, 1.0)],
            metric="cylindrical",
        )
        potential = solver.solve(np.zeros(solver.nodes.num_nodes))
        coordinates = solver.nodes.coordinates.T
        rho = np.linalg.norm(coordinates, axis=0)
        sample = (rho > RADIUS + 2.0 / cells) & (rho < 0.9)
        errors.append(np.abs(potential - _spherical(*coordinates))[sample].max())
    assert errors[1] < errors[0] / 3.0
    assert errors[2] < errors[1]
    assert errors[2] < 1e-4


def test_the_gradient_is_a_body_value() -> None:
    """``set_conditions(body_values=...)`` sets the derivative; the answer is linear in it."""
    mesh = AMRHierarchy(base_shape=(24, 24), bounds=((-1.0, 1.0),) * 2)
    solver = NodalPoisson(mesh, embedded=[EmbeddedNeumann(_disc, 1.0)])
    zero = np.zeros(solver.nodes.num_nodes)
    one = solver.solve(zero)
    solver.set_conditions(body_values=[3.0])
    assert solver.solve(zero) == pytest.approx(3.0 * one, abs=1e-12)
    assert solver._embedded[0].gradient == 3.0


def test_a_neumann_body_fixes_no_potential() -> None:
    """With Neumann faces and only a Neumann body the problem is singular."""
    mesh = AMRHierarchy(base_shape=(16, 16), bounds=((-1.0, 1.0),) * 2)
    faces = {face: Neumann(0.0) for face in FACES}
    with pytest.raises(ValueError, match="singular"):
        NodalPoisson(mesh, faces=faces, embedded=[EmbeddedNeumann(_disc)])
    # a Dirichlet body next to it fixes it
    solver = NodalPoisson(
        mesh,
        faces=faces,
        embedded=[
            EmbeddedNeumann(_disc),
            EmbeddedDirichlet(lambda p: (p[0] - 0.7) ** 2 + p[1] ** 2 < 0.04, 2.0),
        ],
    )
    assert not solver.system.singular
    potential = solver.solve(np.zeros(solver.nodes.num_nodes))
    assert potential[solver.fixed & ~_disc(solver.nodes.coordinates.T)] == (
        pytest.approx(2.0)
    )
