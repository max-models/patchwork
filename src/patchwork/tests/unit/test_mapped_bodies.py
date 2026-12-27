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
    ColellaMap,
    CompositeNodes,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    NodalPoisson,
)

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


@pytest.mark.parametrize("name", [None, "tokamak"])
def test_a_strong_anisotropy_is_stable_for_any_place_of_the_surface(name):
    """At 1e6, with the surface moved over the nodes: the same error, at second order."""
    worst = []
    for n in (36, 72):
        errors = []
        for k in range(6):
            center = (0.5, 0.5) if name is None else (3.0, 0.3)
            case = Round((center[0] + 0.008 * k, center[1] + 0.0054 * k), 0.2, 1.0e6)
            solver, _, difference = solved(case, patched(n, name=name), "centered")
            errors.append(rms(solver, difference))
        assert max(errors) < 1.6 * min(errors)
        worst.append(max(errors))
    assert worst[1] < 0.5 * worst[0]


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
    for options in ({"map": "tokamak"}, {}):
        one = AMRHierarchy((12, 12), UNIT, **options)
        mass = "lumped" if options else "centered"
        with pytest.raises(NotImplementedError, match="EmbeddedNeumann"):
            NodalPoisson(one, mass=mass, embedded=[EmbeddedNeumann(body.inside)])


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
