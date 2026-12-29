"""The Miller D-shaped ring, its torus and the Poisson solve on it."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CompositeNodes,
    Dirichlet,
    MillerMap,
    NodalPoisson,
    Torus,
)

TURN = 2.0 * np.pi
PARAMETERS = {
    "major_radius": 1.7,
    "minor_radius": 0.5,
    "elongation": 1.8,
    "triangularity": 0.4,
    "inner": 0.3,
}


def miller() -> MillerMap:
    """A Miller ring with a round major radius, D-shaped boundary and hole."""
    return MillerMap(2, **PARAMETERS)


def test_the_miller_formula_boundary_and_determinant() -> None:
    mapping = miller()
    rng = np.random.default_rng(5)
    radius = rng.uniform(mapping.inner, 1.0, 100)
    angle = rng.uniform(0.0, TURN, 100)
    major = PARAMETERS["major_radius"]
    minor = PARAMETERS["minor_radius"]
    kappa = PARAMETERS["elongation"]
    delta = PARAMETERS["triangularity"]
    shifted = angle + delta * np.sin(angle)
    R, Z = mapping.physical((radius, angle))
    np.testing.assert_allclose(R, major + minor * radius * np.cos(shifted))
    np.testing.assert_allclose(Z, kappa * minor * radius * np.sin(angle))
    # the outer line is Miller's D: R = R0 + a cos(theta + delta sin theta)
    R_out, Z_out = mapping.physical((np.ones_like(angle), angle))
    np.testing.assert_allclose(R_out, major + minor * np.cos(shifted), atol=1e-15)
    np.testing.assert_allclose(Z_out, kappa * minor * np.sin(angle), atol=1e-15)
    # the map closes at the periodic ends
    seam = (np.array([0.4, 0.9]), np.array([1e-12, TURN]))
    left = np.asarray(mapping.physical((seam[0], np.zeros(2))))
    right = np.asarray(mapping.physical(seam))
    np.testing.assert_allclose(left, right, atol=1e-11)
    # the determinant in closed form, positive on the whole ring
    determinant = (
        kappa
        * minor**2
        * radius
        * (
            np.cos(delta * np.sin(angle))
            + delta * np.cos(angle) * np.sin(shifted) * np.sin(angle)
        )
    )
    np.testing.assert_allclose(mapping.det((radius, angle)), determinant, atol=1e-11)
    assert mapping.det((radius, angle)).min() > 0.0
    assert mapping.kinks == ((), ())
    assert mapping.singular_corners is False


def test_the_miller_inverse_round_trips_scalar_and_array() -> None:
    mapping = miller()
    scalar = (np.array(0.7), np.array(1.3))
    physical = mapping.physical(scalar)
    back = mapping.inverse(physical)
    for axis in range(2):
        assert np.shape(back[axis]) == ()
        value = back[axis] if axis == 0 else (back[axis] + np.pi) % TURN - np.pi
        expected = scalar[axis] if axis == 0 else (scalar[axis] + np.pi) % TURN - np.pi
        np.testing.assert_allclose(value, expected, atol=1e-12)
    rng = np.random.default_rng(11)
    logical = (
        rng.uniform(mapping.inner, 1.0, 80),
        rng.uniform(0.0, TURN, 80),
    )
    found = mapping.inverse(mapping.physical(logical))
    np.testing.assert_allclose(found[0], logical[0], atol=1e-11)
    angular = (found[1] - logical[1] + np.pi) % TURN - np.pi
    np.testing.assert_allclose(angular, 0.0, atol=1e-11)


def test_the_miller_map_refuses_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="2D or the 3D"):
        MillerMap(1)
    for wrong in (
        {"major_radius": np.nan},
        {"minor_radius": 0.0},
        {"elongation": -1.0},
        {"triangularity": 1.0},
        {"inner": 0.0},
        {"inner": 1.5},
        {"major_radius": 1.0, "minor_radius": 1.0},
    ):
        with pytest.raises(ValueError):
            MillerMap(2, **wrong)


def test_the_miller_map_is_registered_and_keeps_its_parameters() -> None:
    given = miller()
    assert given.parameters() == {"ndim": 2, **PARAMETERS}
    again = MillerMap.from_parameters(given.parameters())
    assert again.parameters() == given.parameters()
    by_name = AMRHierarchy((8, 16), map="miller")
    default = MillerMap(2)
    assert type(by_name.map) is MillerMap
    assert by_name.bounds == default.bounds and by_name.periodic == default.periodic


def test_the_miller_poisson_solve_is_second_order() -> None:
    """-Laplacian(phi) = -4 on the D-shaped ring, phi = R^2 + Z^2 on both walls."""

    def exact(R, Z):
        return R * R + Z * Z

    faces = {"x_lower": Dirichlet(exact), "x_upper": Dirichlet(exact)}
    errors = []
    for n in (12, 24, 48):
        mesh = AMRHierarchy(
            (n, 2 * n), miller().bounds, periodic=(False, True), map=miller()
        )
        nodes = CompositeNodes(mesh)
        solver = NodalPoisson(mesh, faces=faces, backend="lu", mass="consistent")
        R, Z = nodes.coordinates.T
        potential = solver.solve(source=-4.0 * np.ones(nodes.num_nodes))
        errors.append(np.sqrt(np.mean((potential - exact(R, Z)) ** 2)))
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5


def test_the_miller_torus_is_three_dimensional_and_solves_at_second_order() -> None:
    mapping = MillerMap(3, **PARAMETERS)
    assert isinstance(mapping, Torus)
    assert mapping.bounds == miller().bounds + ((0.0, TURN),)
    assert mapping.periodic == (False, True, True)
    assert mapping.inner.triangularity == PARAMETERS["triangularity"]

    def exact(x, y, z):
        return x * x + y * z - 0.5 * z * z

    faces = {"x_lower": Dirichlet(exact), "x_upper": Dirichlet(exact)}
    errors = []
    for n in (6, 12):
        mesh = AMRHierarchy(
            (n, 2 * n, n), mapping.bounds, periodic=mapping.periodic, map=mapping
        )
        nodes = CompositeNodes(mesh)
        solver = NodalPoisson(mesh, faces=faces, backend="lu", mass="consistent")
        potential = solver.solve(source=-np.ones(nodes.num_nodes))
        errors.append(np.sqrt(np.mean((potential - exact(*nodes.coordinates.T)) ** 2)))
    assert errors[0] / errors[1] > 3.5
