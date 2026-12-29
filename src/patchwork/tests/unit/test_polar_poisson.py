"""Mass matrices and Poisson's equation on polar splines, and one particle cycle."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI
from scipy.sparse.linalg import eigsh
from scipy.special import jn_zeros

from patchwork import Dirichlet, Neumann, PolarIntegrals, PolarPoisson, PolarSplines

TURN = 2.0 * np.pi
pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() > 1,
    reason="the job of test_the_cycle_* runs under mpirun",
)

SHAPES = {
    "disc": (2, {}),
    "section": (2, {"major_radius": 3.0, "elongation": 1.6, "triangularity": 0.4}),
    "column": (3, {"length": 2.0, "minor_radius": 0.7, "elongation": 1.3}),
    "torus": (3, {"major_radius": 3.0, "triangularity": -0.3, "toroidal": True}),
}


def space(name: str, cells=(4, 8, 5), degree: int = 3) -> PolarSplines:
    """The polar splines of one of the shapes."""
    ndim, shape = SHAPES[name]
    return PolarSplines(cells[:ndim], degree, **shape)


def inside(splines: PolarSplines, count: int = 1000) -> list[np.ndarray]:
    """Random logical points of the domain."""
    rng = np.random.default_rng(0)
    points = [np.sqrt(rng.uniform(0.0, 1.0, count))]
    return points + [rng.uniform(0.0, TURN, count) for _ in range(splines.ndim - 1)]


def solution(name: str):
    """A smooth potential, and its -laplacian, as functions of the physical point."""
    if name == "column":
        wave = TURN / 2.0

        def plane(x, y):
            return np.exp(0.6 * x) * np.cos(1.1 * y - 0.3)

        def potential(x, y, z):
            return plane(x, y) * (2.0 + np.sin(wave * z))

        def source(x, y, z):
            shape = (1.1**2 - 0.6**2) * (2.0 + np.sin(wave * z))
            return plane(x, y) * (shape + wave**2 * np.sin(wave * z))

        return potential, source
    k = (0.6, 1.1, -0.4)

    def phase(*x):
        return sum(a * b for a, b in zip(k, x, strict=False)) + 0.2

    return (
        lambda *x: np.sin(phase(*x)),
        lambda *x: sum(a * a for a in k[: len(x)]) * np.sin(phase(*x)),
    )


def stiffness(integrals: PolarIntegrals, coefficient=1.0):
    """The whole stiffness matrix, not split into modes."""
    gradient = integrals.splines.gradient()
    return (gradient.T @ integrals.mass(1, coefficient) @ gradient).tocsr()


# The matrices ---------------------------------------------------------------------#
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_masses_are_symmetric_and_positive(name, degree) -> None:
    splines = space(name, (2, 5, 3), degree)
    integrals = PolarIntegrals(splines)
    for form in (0, 1):
        mass = integrals.mass(form).toarray()
        assert mass.shape == (splines.num_dofs[form],) * 2
        assert np.abs(mass - mass.T).max() < 1e-14 * np.abs(mass).max()
        assert np.linalg.eigvalsh(mass)[0] > 0.0
    values = np.linalg.eigvalsh(stiffness(integrals).toarray())
    assert abs(values[0]) < 1e-12 * values[-1] < values[1]  # the constants only
    with pytest.raises(ValueError, match="0- and 1-forms"):
        integrals.mass(2)


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_masses_measure_the_volume_and_a_field(name) -> None:
    """The integrals of 1 and of the energy of the potential x, against the exact ones."""
    splines = space(name, (6, 24, 24))
    integrals = PolarIntegrals(splines)
    given = splines.map
    area = np.pi * given.minor_radius**2 * given.elongation
    volume = {
        "disc": area,
        "section": area,
        "column": 2.0 * area,
        # Pappus: the centre of the area lies at R0 - a delta / 4
        "torus": TURN * area * (3.0 + 0.3 / 4.0),
    }[name]
    one = np.ones(splines.num_dofs[0])
    assert integrals.volumes().sum() == pytest.approx(volume, rel=3e-5)
    np.testing.assert_allclose(
        integrals.mass(0) @ one, integrals.volumes(), rtol=1e-12, atol=1e-15
    )
    coordinate = integrals.load(lambda *x: x[0])
    x = np.linalg.solve(integrals.mass(0).toarray(), coordinate)
    assert x @ stiffness(integrals) @ x == pytest.approx(volume, rel=1e-4)


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_matrices_do_not_depend_on_the_quadrature(name) -> None:
    """No term with 1/s is lost: the default order is within 1e-6, two more are exact."""
    splines = space(name)
    found = []
    for order in (11, None, 7):
        integrals = PolarIntegrals(splines, order)
        found.append((integrals.mass(0), integrals.mass(1), stiffness(integrals)))
    for matrices, tolerance in zip(found[1:], (1e-6, 1e-9), strict=True):
        for low, high in zip(matrices, found[0], strict=True):
            assert abs(low - high).max() < tolerance * abs(high).max()


def test_the_coefficient_and_the_quadrature_are_checked() -> None:
    splines = space("torus")
    with pytest.raises(ValueError, match="at least 4"):
        PolarIntegrals(splines, 0)
    with pytest.raises(TypeError, match="third axis"):
        PolarPoisson(splines, lambda r, z, angle: 1.0 + 0.0 * angle)
    with pytest.raises(ValueError, match="shape"):
        PolarPoisson(splines, lambda r, z: np.ones(3))
    for bad in (0.0, -1.0, np.nan, np.inf, lambda r, z: r - 3.0):
        with pytest.raises(ValueError, match="positive"):
            PolarPoisson(splines, bad)
    with pytest.raises(ValueError, match="third axis"):
        PolarIntegrals(space("disc")).axial_masses()


# The solver -----------------------------------------------------------------------#
@pytest.mark.parametrize(("degree", "order"), [(2, 3.0), (3, 4.0)])
@pytest.mark.parametrize("name", list(SHAPES))
def test_a_known_potential_converges(name, degree, order) -> None:
    potential, source = solution(name)
    axial = 16 if name == "torus" else 8
    errors = []
    for fine in (1, 2):
        splines = space(name, (4 * fine, 8 * fine, axial * fine), degree)
        found = PolarPoisson(splines, wall=Dirichlet(potential)).solve(source)
        logical = inside(splines)
        exact = potential(*splines.physical_points(*logical))
        errors.append(
            np.abs(splines.evaluate(found, *logical, logical=True) - exact).max()
        )
    assert np.log2(errors[0] / errors[1]) > order - 0.2
    assert errors[1] < 2e-2


@pytest.mark.parametrize("degree", [2, 3])
def test_the_first_eigenvalue_of_the_disc(degree) -> None:
    """The square of the first zero of J0, at order 4 (the wall's distance to the circle)."""
    errors = []
    for cells in ((4, 8), (8, 16)):
        splines = PolarSplines(cells, degree)
        integrals = PolarIntegrals(splines)
        free = splines.num_dofs[0] - cells[1]
        value = eigsh(
            stiffness(integrals)[:free, :free].tocsc(),
            k=1,
            M=integrals.mass(0)[:free, :free].tocsc(),
            sigma=0.0,
        )[0][0]
        errors.append(abs(value / jn_zeros(0, 1)[0] ** 2 - 1.0))
    assert errors[1] < 2e-4
    assert np.log2(errors[0] / errors[1]) > 3.8


@pytest.mark.parametrize("axial", [1, 2, 5, 6])
@pytest.mark.parametrize("name", ["column", "torus"])
@pytest.mark.parametrize("held", [True, False])
def test_the_modes_solve_the_whole_system(name, axial, held) -> None:
    """The residual of the unsplit matrix, for odd and even numbers of axial cells."""
    splines = space(name, (3, 6, axial))

    def coefficient(r, z):
        return 1.0 + 0.3 * r * r + 0.1 * z

    load = np.random.default_rng(axial).normal(size=splines.num_dofs[0])
    wall = Dirichlet(lambda *x: x[0] * x[-1] + 1.0) if held else Neumann()
    solver = PolarPoisson(splines, coefficient, wall)
    if not held:
        volumes = solver.integrals.volumes()
        load -= load.sum() * volumes / volumes.sum()
    found = solver.solve(charge=load)
    residual = stiffness(solver.integrals, coefficient) @ found - load
    free = splines.num_dofs[0] - (6 * axial if held else 0)
    assert np.abs(residual[:free]).max() < 1e-11 * np.abs(load).max() * free
    if held:
        ring = [
            a.ravel()
            for a in np.meshgrid(
                splines.cell_size[1] * np.arange(6),
                splines.cell_size[2] * np.arange(axial),
                indexing="ij",
            )
        ]
        x = splines.physical_points(np.ones(6 * axial), *ring)
        values = splines.evaluate(found, np.ones(6 * axial), *ring, logical=True)
        np.testing.assert_allclose(values, x[0] * x[-1] + 1.0, atol=1e-11)
    else:
        assert abs(volumes @ found) < 1e-11


def test_a_constant_wall_shifts_the_potential() -> None:
    splines = space("torus")
    load = splines.deposit(*inside(splines), charges=1e-3, logical=True)
    zero = PolarPoisson(splines).solve(charge=load)
    lifted = PolarPoisson(splines, wall=Dirichlet(2.5)).solve(charge=load)
    np.testing.assert_allclose(lifted, zero + 2.5, atol=1e-12)
    assert not PolarPoisson(splines).solve(0.0).any()


def test_a_natural_wall_with_a_neutral_source() -> None:
    """cos(pi z) on a column has no flux through the wall."""
    errors = []
    for axial in (6, 12):
        splines = space("column", (3, 6, axial))
        found = PolarPoisson(splines, wall=Neumann()).solve(
            lambda x, y, z: np.pi**2 * np.cos(np.pi * z)
        )
        logical = inside(splines)
        logical[2] = np.mod(logical[2], 2.0)
        values = splines.evaluate(found, *logical, logical=True)
        errors.append(np.abs(values - np.cos(np.pi * logical[2])).max())
    assert errors[1] < 1e-3 and np.log2(errors[0] / errors[1]) > 3.8


def ring_solution(r):
    r"""$(1 - r^2)^2$ less its mean over the unit disc: no flux through the wall."""
    return (1.0 - r * r) ** 2 - 1.0 / 3.0


@pytest.mark.parametrize("name", ["disc", "column", "torus"])
def test_a_natural_wall_takes_a_neutral_source_on_every_mesh(name) -> None:
    """Neutral as a function; its integral over the mesh is the wall's error away from 0."""
    shape = {"column": {"length": 2.0}, "disc": {}}.get(
        name, {"major_radius": 3.0, "toroidal": True}
    )

    def radius(*x):
        if name == "torus":
            return np.hypot(np.hypot(x[0], x[1]) - 3.0, x[2])
        return np.hypot(x[0], x[1])

    def source(*x):
        r = radius(*x)
        plane = 8.0 - 16.0 * r * r
        if name != "torus":
            return plane
        # -1/R d/dR (R d phi/dR) adds -(1/R) d phi/dR = 4 (1 - r^2) (R - R0) / R
        big = np.hypot(x[0], x[1])
        return plane + 4.0 * (1.0 - r * r) * (big - 3.0) / big

    errors = []
    for cells in ((4, 8, 2), (8, 16, 2), (16, 32, 2)):
        if name == "disc":
            cells = cells[:2]
        splines = PolarSplines(cells, **shape)
        found = PolarPoisson(splines, wall=Neumann()).solve(source)
        logical = inside(splines)
        values = splines.evaluate(found, *logical, logical=True)
        exact = ring_solution(radius(*splines.physical_points(*logical)))
        # the mean over the torus is another one: compare up to a constant
        difference = values - exact
        errors.append(np.ptp(difference))
        if name != "torus":
            assert abs(difference).max() < 1e-2
    assert errors[-1] < 2e-5
    assert np.log2(errors[0] / errors[1]) > 3.6
    assert np.log2(errors[1] / errors[2]) > 3.6


@pytest.mark.parametrize("cells", [(4, 8), (8, 16), (8, 64)])
def test_the_net_charge_a_natural_wall_takes(cells) -> None:
    """For a source up to the mesh's error, for charges to round-off of single precision."""
    splines = PolarSplines(cells)
    solver = PolarPoisson(splines, wall=Neumann())
    volumes = solver.integrals.volumes()
    neutral = solver.integrals.load(lambda x, y: x)
    neutral -= neutral.sum() * volumes / volumes.sum()
    scale = np.abs(neutral).sum()
    for net, accepted in ((3e-7, True), (3e-6, False), (0.05, False)):
        load = neutral + net * scale * volumes / volumes.sum()
        if not accepted:
            with pytest.raises(ValueError, match="net charge"):
                solver.solve(charge=load)
            continue
        # what is left is spread as a uniform background, not put on one function
        found = solver.solve(charge=load)
        residual = stiffness(solver.integrals) @ found - neutral
        assert np.abs(residual).max() < 1e-12 * scale
    wall = abs(np.pi - volumes.sum()) / np.pi
    for net, accepted in ((0.5 * wall, True), (40 * wall + 1e-5, False)):
        # x has no mean on the disc: the net charge is that of the constant
        size = net * scale / np.pi

        def source(x, y, size=size):
            return x + size

        if accepted:
            solver.solve(source)
        else:
            with pytest.raises(ValueError, match="net charge"):
                solver.solve(source)


MESHES = [(4, 8), (4, 32), (16, 32), (64, 128)]


def beam(a: float, net: float = 0.0):
    """A uniform beam of radius ``a`` less its mean, and ``net`` of the absolute charge more."""
    more = net * 2.0 * a * a * (1.0 - a * a)
    return lambda x, y: (np.hypot(x, y) < a) - a * a + more


def beam_potential(r, a: float):
    """The potential of ``beam(a)`` with no flux at r = 1, less its mean."""

    def shape(r):
        outside = r * r / 4.0 - 0.5 * np.log(np.maximum(r, a) / a) - 0.25
        return np.where(r < a, -(1.0 - a * a) * r * r / 4.0, a * a * outside)

    nodes, weights = np.polynomial.legendre.leggauss(400)
    radius = 0.5 * (nodes + 1.0)
    return shape(r) - (weights * radius * shape(radius)).sum()


def narrow(width: float, net: float = 0.0):
    """A Gaussian less its mean, and ``net`` of the absolute charge more."""
    mean = width**2 * (1.0 - np.exp(-1.0 / width**2))
    # it is positive within r0 = width sqrt(-log(mean))
    inside = width**2 * (1.0 - mean) + mean * width**2 * np.log(mean)
    more = net * 2.0 * inside
    return lambda x, y: np.exp(-(x * x + y * y) / width**2) - mean + more


def test_a_natural_wall_takes_sharp_neutral_sources() -> None:
    """Beams of 20 radii and a Gaussian of width 0.1, on coarse and fine meshes."""
    radii = np.linspace(0.1, 0.95, 20)
    typical = []
    for cells in MESHES:
        splines = PolarSplines(cells)
        solver = PolarPoisson(splines, wall=Neumann())
        logical = inside(splines)
        r = np.hypot(*splines.physical_points(*logical))
        errors = []
        for a in radii:
            exact = beam_potential(r, a)
            values = splines.evaluate(solver.solve(beam(a)), *logical, logical=True)
            errors.append(np.sqrt(np.mean((values - exact) ** 2) / np.mean(exact**2)))
        typical.append((max(errors), np.mean(errors)))
        assert np.abs(solver.solve(narrow(0.1))).max() > 0.0
        # with 10 % more or less charge they are refused
        charged = [beam(a, net) for a, net in zip(radii, 10 * [0.1, -0.1], strict=True)]
        for source in [*charged, narrow(0.1, 0.1), narrow(0.1, -0.1)]:
            with pytest.raises(ValueError, match="net charge"):
                solver.solve(source)
    # first order, as the edge lies anywhere in a cell: 4 times the cells, twice
    worst, mean = np.array(typical).T
    assert worst[1] / worst[2] > 3.0 and worst[2] / worst[3] > 3.0
    assert mean[1] / mean[2] > 3.0 and mean[2] / mean[3] > 3.0
    assert worst[3] < 0.03 and mean[3] < 0.01


@pytest.mark.parametrize("order", [None, 4, 7])
def test_no_radius_of_a_beam_fools_the_error_bound(order) -> None:
    """Two quadrature orders agree by chance at some radii; the bound holds at all of them."""
    integrals = PolarIntegrals(PolarSplines((4, 8)), order)
    for a in np.linspace(0.05, 0.97, 150):
        net, error, absolute = integrals.net_charge(beam(a))
        wall = 3e-3 * absolute
        assert abs(net) <= error + wall
        assert error <= 0.02 * absolute
        exact = TURN * a * a * (1.0 - a * a)
        assert absolute == pytest.approx(exact, rel=0.05)
        # the points of the coarsest mesh see enough of every beam wider than half a cell
        load = integrals.load(beam(a)).sum()
        assert a < 0.1 or abs(load - net) < 0.4 * absolute


@pytest.mark.parametrize("cells", [(4, 8), (16, 32)])
def test_beams_off_the_axis_and_wedges(cells) -> None:
    """Jumps that cross the cells, and one along the angle only."""
    solver = PolarPoisson(PolarSplines(cells), wall=Neumann())

    def moved(net):
        source = beam(0.3, net)
        return lambda x, y: source(x - 0.35, y - 0.2)

    def wedge(net):
        return lambda x, y: (np.abs(np.arctan2(y, x)) < 1.0) - 1.0 / np.pi + 0.4 * net

    for source in (moved, wedge):
        assert np.abs(solver.solve(source(0.0))).max() > 0.0
        for net in (0.1, -0.1):
            with pytest.raises(ValueError, match="net charge"):
                solver.solve(source(net))


@pytest.mark.parametrize("name", ["column", "torus"])
def test_a_sharp_neutral_source_in_3d(name) -> None:
    """A beam along the third axis, and one of half its length: a jump along that axis."""
    torus = name == "torus"
    shape = {"major_radius": 3.0, "toroidal": True} if torus else {"length": 2.0}
    splines = PolarSplines((4, 8, 4), **shape)
    solver = PolarPoisson(splines, wall=Neumann())

    def source(net, half):
        def density(x, y, z):
            r = np.hypot(np.hypot(x, y) - 3.0, z) if torus else np.hypot(x, y)
            along = np.arctan2(-y, x) if torus else z - 1.0
            share = 0.16 * (0.5 if half else 1.0)
            kept = (r < 0.4) & ((along > 0.0) | (not half))
            return kept - share + net * 2.0 * share * (1.0 - share)

        return density

    for half in (False, True):
        assert np.abs(solver.solve(source(0.0, half))).max() > 0.0
        for net in (0.1, -0.1):
            with pytest.raises(ValueError, match="net charge"):
                solver.solve(source(net, half))


def test_a_source_the_mesh_does_not_resolve() -> None:
    """Refused, never solved without it, and the message names the resolution."""
    solver = PolarPoisson(PolarSplines((4, 8)), wall=Neumann())
    # a ring between two quadrature points, seen by no quadrature: only its mean is left
    width, radius = 1e-3, 0.335
    mean = 2.0 * np.sqrt(np.pi) * radius * width

    def ring(x, y):
        return np.exp(-(((np.hypot(x, y) - radius) / width) ** 2)) - mean

    with pytest.raises(ValueError, match="do not resolve.*more cells"):
        solver.solve(ring)
    # a beam within the third point: the finer points show it, the mesh has twice its charge
    with pytest.raises(ValueError, match="do not resolve the source.*more cells"):
        solver.solve(beam(0.06))
    fine = PolarPoisson(PolarSplines((16, 32)), wall=Neumann())
    assert np.abs(fine.solve(beam(0.06))).max() > 0.0
    assert not solver.solve(lambda x, y: 0.0 * x).any()


@pytest.mark.parametrize("name", ["disc", "torus"])
def test_a_known_potential_with_a_varying_coefficient(name) -> None:
    r"""$\varepsilon = 1 + r^2$ around the axis, $\phi = (1 - r^2)^2$: neither 1 nor its inverse."""
    torus = name == "torus"
    centre = 3.0 if torus else 0.0

    def coefficient(r, z):
        return 1.0 + (r - centre) ** 2 + z**2

    def source(*x):
        big = np.hypot(x[0], x[1]) if torus else x[0]
        square = (big - centre) ** 2 + x[-1] ** 2
        plane = 8.0 - 24.0 * square**2
        if not torus:
            return plane
        slope = -4.0 * (1.0 - square) * (big - centre)
        return plane - (1.0 + square) * slope / big

    errors = []
    for cells in ((4, 8, 2), (8, 16, 2)):
        splines = PolarSplines(
            cells if torus else cells[:2], major_radius=centre, toroidal=torus
        )
        found = PolarPoisson(splines, coefficient).solve(source)
        logical = inside(splines)
        x = splines.physical_points(*logical)
        big = np.hypot(x[0], x[1]) if torus else x[0]
        exact = (1.0 - (big - centre) ** 2 - x[-1] ** 2) ** 2
        values = splines.evaluate(found, *logical, logical=True)
        errors.append(np.abs(values - exact).max())
    assert errors[1] < 1e-3
    assert np.log2(errors[0] / errors[1]) > 3.7


@pytest.mark.parametrize("degree", [2, 3])
def test_too_few_quadrature_points_are_refused(degree) -> None:
    """With one point per cell the matrix is singular, and the solve gave 1e15."""
    splines = PolarSplines((4, 8), degree)
    for order in (0, 1, degree, degree + 1.5):
        with pytest.raises(ValueError, match=f"at least {degree + 1}"):
            PolarPoisson(splines, order=order)
    found = PolarPoisson(splines, order=degree + 1).solve(1.0)
    centre = splines.evaluate(found, 0.0, 0.0, logical=True)
    assert centre[0] == pytest.approx(0.25, abs=3e-3)


def test_complex_numbers_are_refused() -> None:
    splines = space("disc")
    solver = PolarPoisson(splines)
    for call in (
        lambda: solver.solve(charge=np.ones(splines.num_dofs[0]) * 1j),
        lambda: solver.solve(1j),
        lambda: solver.solve(lambda x, y: x + 1j * y),
        lambda: PolarPoisson(splines, lambda r, z: 1.0 + 1j * r),
        lambda: PolarPoisson(splines, 1.0 + 1j),
        lambda: PolarPoisson(splines, wall=Dirichlet(lambda x, y: 1j * x)).solve(1.0),
        lambda: PolarPoisson(splines, wall=Dirichlet(1j)).solve(1.0),
    ):
        with pytest.raises(TypeError, match="real|complex"):
            call()


def test_an_error_inside_the_coefficient_is_not_hidden() -> None:
    def broken(r, z):
        return r + None

    with pytest.raises(TypeError, match="NoneType"):
        PolarPoisson(space("disc"), broken)


def test_a_natural_wall_refuses_a_net_charge() -> None:
    splines = space("disc")
    solver = PolarPoisson(splines, wall=Neumann())
    with pytest.raises(ValueError, match="net charge"):
        solver.solve(1.0)
    with pytest.raises(ValueError, match="net charge"):
        solver.solve(charge=splines.deposit(0.1, 0.2, charges=1.0))
    pair = splines.deposit([0.1, -0.4], [0.2, 0.0], charges=[1.0, -1.0])
    assert np.abs(solver.solve(charge=pair)).max() > 0.0
    assert not solver.solve(charge=np.zeros(splines.num_dofs[0])).any()


def test_what_the_solver_does_not_take(monkeypatch) -> None:
    splines = space("disc")
    solver = PolarPoisson(splines)
    with pytest.raises(ValueError, match="either"):
        solver.solve()
    with pytest.raises(ValueError, match="either"):
        solver.solve(1.0, charge=np.zeros(splines.num_dofs[0]))
    with pytest.raises(ValueError, match="0-forms"):
        solver.solve(charge=np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        solver.solve(np.nan)
    with pytest.raises(NotImplementedError, match="natural"):
        PolarPoisson(splines, wall=Neumann(1.0))
    with pytest.raises(TypeError, match="Dirichlet or Neumann"):
        PolarPoisson(splines, wall=0.0)
    for value in (np.nan, lambda x, y: x / 0.0 * np.inf):
        with np.errstate(all="ignore"), pytest.raises(ValueError, match="finite"):
            PolarPoisson(splines, wall=Dirichlet(value)).solve(1.0)
    monkeypatch.setattr(type(splines.map), "axisymmetric", False)
    with pytest.raises(NotImplementedError, match="vary"):
        PolarPoisson(splines)


# Particles --------------------------------------------------------------------------#
def test_one_cycle_gives_the_field_of_a_charge_density() -> None:
    r"""Markers of $\rho = 8 - 16 r^2$ on the unit disc: $\phi = (1 - r^2)^2$, $E = -\nabla\phi$."""
    # a low-discrepancy set, uniform over the disc: its noise is below the mesh's error
    count = 20_000
    index = np.arange(count) + 0.5
    radius, angle = np.sqrt(index / count), TURN * np.mod(index * 0.6180339887498949, 1)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    charges = np.pi / count * (8.0 - 16.0 * radius**2)
    exact = 4.0 * (1.0 - radius**2) * np.stack([x, y])
    errors = []
    for cells in ((4, 12), (8, 24)):
        splines = PolarSplines(cells)
        kept = splines.logical_points(x, y)[0] <= 1.0
        load = splines.deposit(x, y, charges=charges)
        assert load.sum() == pytest.approx(charges[kept].sum(), abs=1e-12)
        potential = PolarPoisson(splines).solve(charge=load)
        field = -splines.gather_gradient(potential, x, y)
        errors.append(np.sqrt(np.mean((field - exact)[:, kept] ** 2)))
    assert errors[1] < 3e-4
    assert np.log2(errors[0] / errors[1]) > 2.7


def test_the_particles_energy_is_the_fields() -> None:
    """sum q phi = the integral of |E|^2, exactly in the discrete spaces."""
    splines = space("torus")
    solver = PolarPoisson(splines)
    markers = inside(splines)
    charges = np.random.default_rng(1).normal(size=1000)
    phi = solver.solve(charge=splines.deposit(*markers, charges=charges, logical=True))
    edges = splines.gradient_values(phi)
    energy = edges @ solver.integrals.mass(1) @ edges
    particles = charges @ splines.evaluate(phi, *markers, logical=True)
    assert particles == pytest.approx(energy, rel=1e-11)


def test_without_a_compiler_the_cycle_is_the_same() -> None:
    splines = space("torus")
    solver = PolarPoisson(splines)
    markers = inside(splines)

    def cycle():
        load = splines.deposit(*markers, charges=1e-3, logical=True)
        return splines.gather_gradient(
            solver.solve(charge=load), *markers, logical=True
        )

    compiled = cycle()
    with xp.kernels.use_host_kernel_implementation("numpy"):
        np.testing.assert_allclose(cycle(), compiled, atol=1e-12)


@pytest.mark.parametrize("ranks", [1, 2, 4])
def test_the_cycle_on_ranks_gives_that_of_one(ranks) -> None:
    pytest.importorskip("mpi4py")
    if shutil.which("mpirun") is None:
        pytest.skip("needs mpirun")
    job = Path(__file__).with_name("_mpi_polar_poisson_job.py")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    done = subprocess.run(
        ["mpirun", "--oversubscribe", "-n", str(ranks), sys.executable, str(job)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert "MPI_JOB_OK" in done.stdout, done.stdout[-2000:] + done.stderr[-3000:]
