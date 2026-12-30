"""Bodies on mapped meshes and with the centered scheme: ghost values behind the surface."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CompositeNodes,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    NodalPoisson,
)
from patchwork.spaces import ghosts

SQUARE = ("x_lower", "x_upper", "y_lower", "y_upper")
UNIT = ((0.0, 1.0), (0.0, 1.0))
OVER = ((0.5, 1.0), (0.125, 0.5))  # a patch that holds the body of the tokamak
CUT = ((0.75, 1.0), (0.25, 0.5))  # one whose edge crosses its surface


class Round:
    """``phi = 1 + (r^2 - R^2) (2 + sin(2 x + y))``: 1 on a circle, smooth across it."""

    def __init__(self, center=(3.34, -0.68), radius=0.26, ratio=1.0) -> None:
        self.center, self.radius, self.ratio = center, radius, ratio
        self.body = EmbeddedDirichlet(self.inside, 1.0)

    def inside(self, points):
        x, y = points[0] - self.center[0], points[1] - self.center[1]
        return x * x + y * y < self.radius**2

    def exact(self, x, y):
        a, b = x - self.center[0], y - self.center[1]
        return 1.0 + (a * a + b * b - self.radius**2) * (2.0 + np.sin(2.0 * x + y))

    def tensor(self, x, y):
        """``ratio`` along a field at the angle ``x + 0.3``, 1 across it."""
        along = np.array([np.cos(x + 0.3), np.sin(x + 0.3)])
        identity = np.eye(2)[(...,) + (None,) * np.ndim(x)]
        return identity + (self.ratio - 1.0) * along[:, None] * along[None]

    def source(self, x, y):
        """Minus the divergence of the tensor times the gradient."""
        a, b = x - self.center[0], y - self.center[1]
        q, s = a * a + b * b - self.radius**2, 2.0 + np.sin(2.0 * x + y)
        c, d = np.cos(2.0 * x + y), -np.sin(2.0 * x + y)
        slope = np.array([2.0 * a * s + 2.0 * q * c, 2.0 * b * s + q * c])
        mixed = 2.0 * a * c + 4.0 * b * c + 2.0 * q * d
        second = np.array(
            [
                [2.0 * s + 8.0 * a * c + 4.0 * q * d, mixed],
                [mixed, 2.0 * s + 4.0 * b * c + q * d],
            ]
        )
        angle = x + 0.3
        # d/dx of the first row of the tensor
        change = (self.ratio - 1.0) * np.array(
            [-np.sin(2.0 * angle), np.cos(2.0 * angle)]
        )
        return -(self.tensor(x, y) * second).sum(axis=(0, 1)) - (change * slope).sum(
            axis=0
        )


def solved(case, mesh, mass, inside=0.0, body=True):
    """The solver, the potential and its error (zero in the body)."""
    faces = {face: Dirichlet(case.exact) for face in SQUARE}
    faces = {
        face: v for face, v in faces.items() if not mesh.periodic["xy".index(face[0])]
    }
    coefficient = None
    if case.ratio != 1.0:
        centers = CompositeNodes(mesh).cell_centers.T
        coefficient = np.moveaxis(case.tensor(*centers), -1, 0)
    solver = NodalPoisson(
        mesh,
        faces=faces,
        mass=mass,
        coefficient=coefficient,
        embedded=[case.body] if body else [],
    )
    points = solver.nodes.coordinates.T
    within = case.inside(points)
    # what the source is inside the body must not matter
    potential = solver.solve(np.where(within & body, inside, case.source(*points)))
    return solver, potential, np.where(within, 0.0, potential - case.exact(*points))


def rms(solver, difference):
    """The volume-weighted root mean square."""
    return np.sqrt(np.average(difference**2, weights=solver.volumes))


def patched(n, where=None, name="tokamak"):
    """``n x n`` cells with one patch over a part ``where`` of the logical square."""
    mesh = AMRHierarchy((n, n), UNIT, map=name)
    if where:
        mesh.add_patch(
            level=1, box=tuple((round(2 * n * a), round(2 * n * b)) for a, b in where)
        )
    return mesh


@pytest.mark.parametrize("mass", ["lumped", "centered"])
@pytest.mark.parametrize("where", [None, OVER, CUT])
def test_second_order_in_a_tokamak(mass, where):
    """A round body off the axis, also refined and with the patch's edge across its surface."""
    errors = []
    for n in (48, 96):
        solver, potential, difference = solved(Round(), patched(n, where), mass)
        assert (potential[solver._owner >= 0] == 1.0)[
            ~solver.nodes.hanging[solver._owner >= 0]
        ].all()
        errors.append(rms(solver, difference))
    assert errors[1] < 8.0e-4
    assert np.log2(errors[0] / errors[1]) > 1.85


def places(name, seed, count):
    """Cases at a ratio of 1e6 with random centers of the body."""
    center, spread = ((0.5, 0.5), 0.05) if name is None else ((3.0, 0.3), 0.1)
    moves = np.random.default_rng(seed).uniform(-spread, spread, (count, 2))
    return [Round(tuple(center + move), 0.2, 1.0e6) for move in moves]


def with_and_without(case, n, name):
    """The errors with the body and, outside it, of the same mesh without one."""
    solver, _, difference = solved(case, patched(n, name=name), "centered")
    plain, _, without = solved(case, patched(n, name=name), "centered", body=False)
    without[case.inside(plain.nodes.coordinates.T)] = 0.0
    return rms(solver, difference), rms(plain, without)


@pytest.mark.parametrize(
    ("name", "place"), [(None, 23), (None, 95), ("tokamak", 83), ("tokamak", 40)]
)
def test_places_that_need_the_penalty(name, place, monkeypatch):
    """Without it the error is 65, 15, 8 and 6 times that of the mesh."""
    case = places(name, 11, 100)[place]
    error, without = with_and_without(case, 96, name)
    assert error < 2.0 * without
    monkeypatch.setattr(ghosts, "PENALTY", 0.0)
    assert with_and_without(case, 96, name)[0] > 5.0 * without


@pytest.mark.slow
@pytest.mark.parametrize("name", [None, "tokamak"])
def test_a_hundred_places_at_a_ratio_of_1e6(name):
    """The largest error too is close to that without a body and falls as fast.

    The order of the mesh itself is 2.0, in the tokamak 1.84 at these sizes.
    """
    largest = []
    for n in (48, 96, 144):
        errors = np.array(
            [with_and_without(case, n, name) for case in places(name, 2026, 100)]
        )
        assert (errors[:, 0] / errors[:, 1]).max() < 2.5
        largest.append(errors.max(axis=0))
    order, plain = np.log(largest[0] / largest[2]) / np.log(3.0)
    assert plain > 1.8
    assert order > plain - 0.15


def test_a_linear_potential_with_a_strong_tensor_is_exact():
    """The penalty vanishes with the misfit, also at hanging nodes and for two potentials."""

    def linear(x, y):
        return 2.0 + 3.0 * x

    bodies = [
        EmbeddedDirichlet(lambda p: p[0] < 0.27, linear(0.27, 0.0)),
        EmbeddedDirichlet(lambda p: p[0] > 0.81, linear(0.81, 0.0)),
    ]
    along = np.array([np.cos(0.4), np.sin(0.4)])
    tensor = np.eye(2) + 1.0e4 * along[:, None] * along
    mesh = patched(16, ((0.125, 0.5), (0.25, 0.5)), None)
    count = CompositeNodes(mesh).cell_centers.shape[0]
    solver = NodalPoisson(
        mesh,
        faces={face: Dirichlet(linear) for face in SQUARE},
        mass="centered",
        coefficient=np.broadcast_to(tensor, (count, 2, 2)),
        embedded=bodies,
    )
    found = solver.solve(np.zeros(solver.nodes.num_nodes))
    x, y = solver.nodes.coordinates.T
    outside = (x > 0.27) & (x < 0.81) & ~solver.nodes.hanging
    np.testing.assert_allclose(found[outside], linear(x, y)[outside], atol=1.0e-8)


@pytest.mark.parametrize("name", [None, "tokamak"])
def test_an_isotropic_coefficient_has_no_penalty(name, monkeypatch):
    """Its matrix is that without one; a new coefficient and new potentials are taken up."""
    case = places(name, 11, 1)[0]
    solver = solved(case, patched(24, name=name), "centered")[0]
    source = np.ones(solver.nodes.num_nodes)
    solver.set_conditions(body_values=[3.0])
    changed = solver.solve(source)
    case.body = EmbeddedDirichlet(case.inside, 3.0)
    fresh = solved(case, patched(24, name=name), "centered")[0]
    np.testing.assert_allclose(changed, fresh.solve(source), atol=1.0e-9)
    solver.set_coefficient(2.0)
    isotropic = solver.matrix
    monkeypatch.setattr(ghosts, "PENALTY", 0.0)
    solver.set_coefficient(2.0)
    np.testing.assert_array_equal(isotropic.toarray(), solver.matrix.toarray())


@pytest.mark.slow
def test_a_ball_with_a_strong_anisotropy(monkeypatch):
    """In 3D at 1e6, a field that turns along z: second order, with the penalty a smaller error."""
    center = np.array([0.52, 0.47, 0.51])

    def exact(*x):
        return 1.0 + sum((a - c) ** 2 for a, c in zip(x, center, strict=True)) - 0.0625

    def along(z):
        ones = np.ones_like(z)
        return np.stack((np.cos(z + 0.3), np.sin(z + 0.3), 0.7 * ones)) / np.sqrt(1.49)

    def source(x, y, z):
        # minus div(grad + (1e6 - 1) b (b . grad)) with div b = 0 and b . grad b = b_z db/dz
        b = along(z)
        turn = 0.7 / np.sqrt(1.49) * (b[0] * (y - center[1]) - b[1] * (x - center[0]))
        return -6.0 - (1.0e6 - 1.0) * 2.0 * (1.0 + turn)

    body = EmbeddedDirichlet(
        lambda p: ((p - center[:, None]) ** 2).sum(axis=0) < 0.0625, 1.0
    )
    faces = {f"{a}_{e}": Dirichlet(exact) for a in "xyz" for e in ("lower", "upper")}
    errors = []
    for n, penalty in ((12, ghosts.PENALTY), (24, ghosts.PENALTY), (24, 0.0)):
        monkeypatch.setattr(ghosts, "PENALTY", penalty)
        mesh = AMRHierarchy((n, n, n), (*UNIT, (0.0, 1.0)))
        b = along(CompositeNodes(mesh).cell_centers[:, 2]).T
        tensor = np.eye(3) + (1.0e6 - 1.0) * b[:, :, None] * b[:, None, :]
        solver = NodalPoisson(
            mesh, faces=faces, mass="centered", coefficient=tensor, embedded=[body]
        )
        points = solver.nodes.coordinates.T
        difference = solver.solve(source(*points)) - exact(*points)
        errors.append(rms(solver, np.where(body.inside(points), 0.0, difference)))
    assert np.log2(errors[0] / errors[1]) > 1.6
    assert errors[1] < 0.7 * errors[2]


def test_second_order_with_a_strong_anisotropy():
    """At 1e3, with a patch whose edge crosses the surface."""
    case = Round((0.55, 0.45), 0.2, 1.0e3)
    errors = []
    for n in (32, 64):
        mesh = patched(n, ((0.5, 0.875), (0.25, 0.5)), None)
        solver, _, difference = solved(case, mesh, "centered")
        errors.append(rms(solver, difference))
    assert np.log2(errors[0] / errors[1]) > 1.8


@pytest.mark.parametrize("mass", ["lumped", "centered"])
def test_a_body_across_a_periodic_seam(mass):
    """On a skewed map: the edges and the images across the seam are not the long way round."""

    def shape(x, y):
        return (x - 0.5) ** 2 + (np.sin(np.pi * (y - 0.03)) / np.pi) ** 2 - 0.04

    def source(x, y):
        turn = 2.0 * np.pi * (y - 0.03)
        return -2.0 - 2.0 * np.cos(turn)

    errors = []
    for n in (32, 128):
        mesh = AMRHierarchy((n, n), UNIT, periodic=(False, True), map=ColellaMap(2))
        body = EmbeddedDirichlet(lambda p: shape(*p) < 0.0, 0.0)
        ends = {f"x_{end}": Dirichlet(shape) for end in ("lower", "upper")}
        solver = NodalPoisson(mesh, faces=ends, mass=mass, embedded=[body])
        points = solver.nodes.coordinates.T
        difference = solver.solve(source(*points)) - shape(*points)
        difference[body.inside(points)] = 0.0
        errors.append(rms(solver, difference))
    assert np.log2(errors[0] / errors[1]) / 2.0 > 1.8


@pytest.mark.parametrize("fraction", [False, True])
@pytest.mark.parametrize("cut", [0.4, 0.5 - 1.0e-9, 0.5 + 1.0e-9, 0.53, 0.5624])
def test_a_plane_surface_is_exact(cut, fraction):
    """A linear potential, wherever the plane lies between two nodes."""

    def linear(x, y):
        return 2.0 + 3.0 * (x - cut)

    def crossing(outside, within):
        return (outside[0] - cut) / (outside[0] - within[0])

    body = EmbeddedDirichlet(
        lambda p: p[0] < cut, 2.0, fraction=crossing if fraction else None
    )
    mesh = patched(16, ((0.25, 0.75), (0.25, 0.5)), None)
    faces = {face: Dirichlet(linear) for face in SQUARE}
    solver = NodalPoisson(mesh, faces=faces, mass="centered", embedded=[body])
    found = solver.solve(np.zeros(solver.nodes.num_nodes))
    x, y = solver.nodes.coordinates.T
    outside = (x >= cut) & ~solver.nodes.hanging
    np.testing.assert_allclose(found[outside], linear(x, y)[outside], atol=1.0e-9)


@pytest.mark.slow
@pytest.mark.parametrize("name", [None, "tokamak"])
def test_three_dimensions(name):
    """A ball in a box and in a torus."""
    center = np.array([0.5, 0.45, 0.55] if name is None else [3.0, 0.3, 0.4])
    radius = 0.25 if name is None else 0.6

    def exact(*x):
        return (
            1.0 + sum((a - c) ** 2 for a, c in zip(x, center, strict=True)) - radius**2
        )

    errors = []
    for n in (6, 12) if name else (12, 24):
        ends = ((0.0, 2.0 * np.pi) if name else (0.0, 1.0),)
        mesh = AMRHierarchy(
            (n, n, 2 * n if name else n),
            UNIT + ends,
            periodic=(False, False, name is not None),
            map=name,
        )
        axes = "xy" if name else "xyz"
        faces = {f"{a}_{e}": Dirichlet(exact) for a in axes for e in ("lower", "upper")}
        body = EmbeddedDirichlet(
            lambda p: ((p - center[:, None]) ** 2).sum(axis=0) < radius**2, 1.0
        )
        solver = NodalPoisson(mesh, faces=faces, mass="centered", embedded=[body])
        points = solver.nodes.coordinates.T
        within = body.inside(points)
        assert within.any()
        difference = solver.solve(np.full(within.size, -6.0)) - exact(*points)
        errors.append(rms(solver, np.where(within, 0.0, difference)))
    assert np.log2(errors[0] / errors[1]) > 1.6


def test_the_source_in_the_body_does_not_matter():
    first = solved(Round(), patched(24), "lumped")[1]
    second = solved(Round(), patched(24), "lumped", inside=1.0e6)[1]
    np.testing.assert_allclose(first, second, atol=1.0e-10)


def test_bodies_in_a_narrow_gap_and_at_a_wall():
    """Less than a cell between two bodies, and one that ends at the domain's edge.

    There is no image there. The potential stays between the prescribed ones.
    """
    bodies = [
        EmbeddedDirichlet(lambda p: np.hypot(p[0] - 0.3, p[1] - 0.5) < 0.19, 1.0),
        EmbeddedDirichlet(lambda p: np.hypot(p[0] - 0.7, p[1] - 0.5) < 0.19, -1.0),
        EmbeddedDirichlet(lambda p: p[1] > 0.97, 0.5),
    ]
    for name in (None, ColellaMap(2)):
        mesh = AMRHierarchy((24, 24), UNIT, map=name)
        solver = NodalPoisson(mesh, mass="centered", embedded=bodies)
        found = solver.solve(np.zeros(solver.nodes.num_nodes))
        assert np.abs(found).max() <= 1.0 + 1.0e-12
        assert found.min() == -1.0
        assert found.max() == 1.0


def linear_between(bodies, exact, mesh, mass="centered"):
    """The largest error at the nodes outside the bodies, with ``exact`` at the edge."""
    ends = {
        f"{axis}_{end}": Dirichlet(exact)
        for axis, periodic in zip("xy", mesh.periodic, strict=True)
        for end in ("lower", "upper")
        if not periodic
    }
    solver = NodalPoisson(mesh, faces=ends, mass=mass, embedded=bodies)
    points = solver.nodes.coordinates.T
    difference = solver.solve(np.zeros(solver.nodes.num_nodes)) - exact(*points)
    return np.abs(difference[solver._owner < 0]).max()


@pytest.mark.parametrize("closed", [False, True])
def test_a_surface_through_the_nodes(closed):
    """Planes and a box on the lines of nodes, which belong to the body or do not."""

    def below(a, b):
        return a <= b if closed else a < b

    def exact(x, y):
        return 2.0 + 3.0 * (x - 0.5)

    for name in (None, ColellaMap(2)):
        for n in (16, 24):
            mesh = AMRHierarchy((n, n), UNIT, map=name)
            body = EmbeddedDirichlet(lambda p: below(p[0], 0.5), 2.0)
            error = linear_between([body], exact, mesh)
            assert error < (1.0e-9 if name is None else 2.0e-2)
    box = EmbeddedDirichlet(
        lambda p: below(abs(p[0] - 0.5), 0.25) & below(abs(p[1] - 0.5), 0.25), 1.0
    )
    solver = NodalPoisson(AMRHierarchy((16, 16), UNIT), mass="centered", embedded=[box])
    found = solver.solve(np.zeros(solver.nodes.num_nodes))
    assert found.min() >= -1.0e-12
    assert found.max() <= 1.0 + 1.0e-12


def test_a_plate_without_thickness():
    """One line of nodes: linear on both sides."""
    plate = EmbeddedDirichlet(lambda p: np.abs(p[0] - 0.5) < 1.0e-12, 1.0)
    error = linear_between(
        [plate], lambda x, y: 2.0 * np.minimum(x, 1.0 - x), AMRHierarchy((16, 16), UNIT)
    )
    assert error < 1.0e-9


@pytest.mark.parametrize("with_fraction", [False, True])
def test_the_value_in_a_gap_narrower_than_a_cell(with_fraction):
    """One line of nodes between two plates: no image there, and a linear potential is exact."""
    left, right = 0.468, 0.531  # the cells are 1/16 wide, the node is at 0.5

    def exact(x, y):
        return 1.0 + 40.0 * (x - left)

    def crossing(place):
        if not with_fraction:
            return None
        return lambda out, into: (out[0] - place) / (out[0] - into[0])

    plates = [
        EmbeddedDirichlet(lambda p: p[0] < left, 1.0, fraction=crossing(left)),
        EmbeddedDirichlet(
            lambda p: p[0] > right, exact(right, 0.0), fraction=crossing(right)
        ),
    ]
    assert linear_between(plates, exact, AMRHierarchy((16, 16), UNIT)) < 1.0e-9


@pytest.mark.parametrize("name", [None, ColellaMap(2)])
@pytest.mark.parametrize("left", [0.49, 0.499, 0.49999])
def test_a_gap_with_a_node_close_to_its_wall(name, left):
    """The line's factor is limited: a source that changes along the gap gives no large values."""
    plates = [
        EmbeddedDirichlet(lambda p: p[0] < left, 0.0),
        EmbeddedDirichlet(lambda p: p[0] > 0.53, 0.0),
    ]
    mesh = AMRHierarchy((16, 16), UNIT, map=name)
    solver = NodalPoisson(mesh, mass="centered", embedded=plates)
    y = solver.nodes.coordinates[:, 1]
    # with a gap of one cell at most h^2 / 2
    assert np.abs(solver.solve(np.sin(37.0 * y))).max() < 0.5 / 16**2


@pytest.mark.parametrize("name", [None, ColellaMap(2)])
@pytest.mark.parametrize("periodic", [False, True])
def test_the_body_is_asked_only_about_points_of_the_domain(name, periodic):
    """Its ``inside`` need not be defined elsewhere, and may end at a periodic seam."""

    def low(p):
        assert np.all((p >= -1.0e-9) & (p <= 1.0 + 1.0e-9))
        return p[1] < 0.07

    def everywhere(p):
        return (p[1] - 1.0 * periodic * np.floor(p[1])) < 0.07

    found = []
    for inside in (low, everywhere):
        mesh = AMRHierarchy((24, 24), UNIT, periodic=(False, periodic), map=name)
        body = EmbeddedDirichlet(inside, 1.0)
        solver = NodalPoisson(mesh, mass="centered", embedded=[body])
        found.append(solver.solve(np.ones(solver.nodes.num_nodes)))
    np.testing.assert_allclose(found[0], found[1], atol=1.0e-9)
    assert found[0].max() < 1.2


def test_new_potentials_new_bodies_and_a_new_mesh():
    """The same as a solver made with them from the start."""
    mesh = patched(24)
    case = Round()
    solver = NodalPoisson(mesh, embedded=[case.body])
    source = np.zeros(solver.nodes.num_nodes)
    one = solver.solve(source)
    solver.set_conditions(body_values=[3.0])
    np.testing.assert_allclose(solver.solve(source), 3.0 * one, atol=1.0e-13)
    other = Round((2.7, 0.4), 0.3)
    solver.set_conditions(embedded=[other.body])
    fresh = NodalPoisson(mesh, embedded=[other.body])
    np.testing.assert_allclose(solver.solve(source), fresh.solve(source), atol=1e-14)
    finer = patched(24, OVER)
    moved = solver.rebuild(finer)
    fresh = NodalPoisson(finer, embedded=[other.body])
    source = np.ones(fresh.nodes.num_nodes)
    np.testing.assert_allclose(moved.solve(source), fresh.solve(source), atol=1e-13)


def test_a_body_without_nodes_or_with_all_of_them():
    """A body between the nodes is not seen; one over the whole domain fixes everything."""
    mesh = patched(12)
    plain = NodalPoisson(mesh)
    source = np.ones(plain.nodes.num_nodes)
    small = NodalPoisson(mesh, embedded=[EmbeddedDirichlet(lambda p: p[0] > 99.0, 1.0)])
    np.testing.assert_array_equal(small.solve(source), plain.solve(source))
    whole = NodalPoisson(mesh, embedded=[EmbeddedDirichlet(lambda p: p[0] > 0.0, 1.5)])
    np.testing.assert_array_equal(whole.solve(source), 1.5)


def test_what_is_refused():
    mesh = patched(12)
    body = Round().body
    with pytest.raises(ValueError, match="'lumped' or 'centered'"):
        NodalPoisson(mesh, mass="consistent", embedded=[body])
    solver = NodalPoisson(mesh, mass="consistent")
    with pytest.raises(ValueError, match="'lumped' or 'centered'"):
        solver.set_conditions(embedded=[body])


def test_a_neumann_body_converges_with_the_centered_scheme():
    """A circle with a prescribed normal derivative in a Cartesian box."""
    radius = 0.37

    def inside(points):
        return np.sum(np.asarray(points) ** 2, axis=0) < radius**2

    def exact(x, y):
        return np.log(np.maximum(np.hypot(x, y), radius) / radius)

    errors = []
    for cells in (24, 48):
        mesh = AMRHierarchy((cells, cells), bounds=((-1.0, 1.0),) * 2)
        solver = NodalPoisson(
            mesh,
            faces={face: Dirichlet(exact) for face in SQUARE},
            embedded=[EmbeddedNeumann(inside, 1.0 / radius)],
            mass="centered",
        )
        potential = solver.solve(np.zeros(solver.nodes.num_nodes))
        x, y = solver.nodes.coordinates.T
        r = np.hypot(x, y)
        sample = (r > radius + 4.0 / cells) & (r < 0.9)
        errors.append(float(np.sqrt(np.mean((potential - exact(x, y))[sample] ** 2))))
    assert errors[1] < errors[0] / 3.0


@pytest.mark.parametrize("mass", ["lumped", "centered"])
def test_a_neumann_body_converges_on_mapped_meshes(mass):
    """A quadratic potential with a circle in a Colella square and an annulus."""
    center, radius = (0.5, 0.5), 0.2

    def inside(points):
        return (points[0] - center[0]) ** 2 + (points[1] - center[1]) ** 2 < radius**2

    def exact(x, y):
        return (x - center[0]) ** 2 + (y - center[1]) ** 2

    errors = []
    for cells in (16, 32):
        mesh = AMRHierarchy((cells, cells), UNIT, map=ColellaMap(2, amplitude=0.05))
        solver = NodalPoisson(
            mesh,
            faces={face: Dirichlet(exact) for face in SQUARE},
            embedded=[EmbeddedNeumann(inside, 2.0 * radius)],
            mass=mass,
        )
        potential = solver.solve(np.full(solver.nodes.num_nodes, -4.0))
        x, y = solver.nodes.coordinates.T
        r = np.hypot(x - center[0], y - center[1])
        errors.append(float(np.max(np.abs(potential - exact(x, y))[r >= radius])))
    assert errors[1] < errors[0] / 3.0

    center, radius = (0.75, 0.0), 0.15

    def case(x, y):
        return ((x - center[0]) ** 2 + y**2 - radius**2) / (2.0 * radius)

    previous = None
    for cells in (32, 64):
        mesh = AMRHierarchy(
            (cells, 2 * cells),
            bounds=((0.5, 1.0), (0.0, 2.0 * np.pi)),
            periodic=(False, True),
            map=AnnulusMap(2),
        )
        body = EmbeddedNeumann(
            lambda p: (p[0] - center[0]) ** 2 + p[1] ** 2 < radius**2, 1.0
        )
        solver = NodalPoisson(
            mesh,
            faces={"x_lower": Dirichlet(case), "x_upper": Dirichlet(case)},
            embedded=[body],
            mass=mass,
        )
        potential = solver.solve(np.full(solver.nodes.num_nodes, -2.0 / radius))
        x, y = solver.nodes.coordinates.T
        r = np.hypot(x - center[0], y)
        error = float(np.max(np.abs(potential - case(x, y))[r >= radius]))
        if previous is not None:
            assert error < previous / 2.5
        previous = error


def test_neumann_bodies_on_refined_and_3d_centered_meshes():
    """A patch whose edge crosses the surface, and a sphere in 3D."""
    radius = 0.37

    def inside(points):
        return np.sum(np.asarray(points) ** 2, axis=0) < radius**2

    def exact(x, y):
        return ((x * x + y * y) - radius**2) / (2.0 * radius)

    previous = None
    for cells in (24, 48):
        mesh = AMRHierarchy((cells, cells), bounds=((-1.0, 1.0),) * 2)
        mesh.add_patch(level=1, box=((cells // 2, 3 * cells // 2),) * 2)
        solver = NodalPoisson(
            mesh,
            faces={face: Dirichlet(exact) for face in SQUARE},
            embedded=[EmbeddedNeumann(inside, 1.0)],
            mass="centered",
        )
        potential = solver.solve(np.full(solver.nodes.num_nodes, -2.0 / radius))
        x, y = solver.nodes.coordinates.T
        error = float(
            np.sqrt(np.mean((potential - exact(x, y))[x * x + y * y >= radius**2] ** 2))
        )
        if previous is not None:
            assert error < previous / 3.0
        previous = error

    def sphere(*coordinates):
        rho = np.sqrt(sum(value * value for value in coordinates))
        return -(radius**2) / np.maximum(rho, radius)

    previous = None
    for cells in (12, 16):
        mesh = AMRHierarchy((cells,) * 3, bounds=((-1.0, 1.0),) * 3)
        faces = {
            f"{axis}_{side}": Dirichlet(sphere)
            for axis in "xyz"
            for side in ("lower", "upper")
        }
        solver = NodalPoisson(
            mesh,
            faces=faces,
            embedded=[EmbeddedNeumann(inside, 1.0)],
            mass="centered",
        )
        potential = solver.solve(np.zeros(solver.nodes.num_nodes))
        coordinates = solver.nodes.coordinates.T
        rho = np.linalg.norm(coordinates, axis=0)
        sample = (rho > 0.6) & (rho < 0.9)
        error = float(np.sqrt(np.mean((potential - sphere(*coordinates))[sample] ** 2)))
        if previous is not None:
            assert error < previous / 2.0
        previous = error


@pytest.mark.parametrize("mapped", [False, True])
def test_a_neumann_body_takes_new_derivatives_and_mixes(mapped):
    """``set_conditions`` scales the derivative, and a Dirichlet body adds linearly."""
    radius = 0.1

    def first(points):
        return (points[0] - 0.3) ** 2 + (points[1] - 0.5) ** 2 < radius**2

    def second(points):
        return (points[0] - 0.7) ** 2 + (points[1] - 0.5) ** 2 < radius**2

    if mapped:
        mesh = AMRHierarchy((24, 24), UNIT, map=ColellaMap(2, amplitude=0.05))
    else:
        mesh = AMRHierarchy((24, 24), bounds=((0.0, 1.0),) * 2)
    solver = NodalPoisson(
        mesh,
        embedded=[
            EmbeddedDirichlet(first, 1.0),
            EmbeddedNeumann(second, 1.0),
        ],
        mass="centered",
    )
    zero = np.zeros(solver.nodes.num_nodes)
    solver.set_conditions(body_values=[1.0, 0.0])
    only_dirichlet = solver.solve(zero)
    solver.set_conditions(body_values=[0.0, 1.0])
    only_neumann = solver.solve(zero)
    assert solver._embedded[1].gradient == 1.0
    solver.set_conditions(body_values=[2.5, -3.7])
    both = solver.solve(zero)
    np.testing.assert_allclose(
        both, 2.5 * only_dirichlet - 3.7 * only_neumann, atol=1.0e-10
    )


@pytest.mark.skipif(
    shutil.which("mpirun") is None
    or importlib.util.find_spec("mpi4py") is None
    or importlib.util.find_spec("petsc4py") is None,
    reason="needs mpirun, mpi4py and petsc4py",
)
def test_several_ranks_give_what_one_rank_gives():
    job = Path(__file__).with_name("_mpi_mapped_bodies_job.py")
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    mpirun = ["timeout", "-k", "5", "100", "mpirun"]  # stops the ranks too
    command = [*mpirun, "-n", "3", "--oversubscribe", sys.executable, str(job)]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, env=env
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-3000:]
