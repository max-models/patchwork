r"""The field equation of a poloidal plane with the average over the flux surfaces."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import sympy
from scipy.special import iv, kv

from patchwork import AMRHierarchy, AnnulusMap, Dirichlet, FluxSurfacePoisson, Neumann
from patchwork.maps.flux_surface_map import FluxSurfaceMap

TURN = 2.0 * np.pi
MAJOR, KAPPA = 3.0, 1.7
EDGE = 0.5 * KAPPA * ((MAJOR + 1.0) ** 2 - MAJOR**2)


def solovev() -> FluxSurfaceMap:
    """Solov'ev's surfaces: the label squared is `flux`, a polynomial of R and Z."""
    s = np.linspace(0.2, 1.0, 65)
    angle = TURN * np.arange(128) / 128
    c = EDGE * s[:, None]
    radius = np.sqrt(MAJOR**2 + 2.0 * c * np.cos(angle) / KAPPA)
    return FluxSurfaceMap(s, radius, c * np.sin(angle) / radius)


def mesh_of(mapping, shape) -> AMRHierarchy:
    return AMRHierarchy(shape, mapping.bounds, periodic=mapping.periodic, map=mapping)


def slab(shape, length: float = 1.0) -> AMRHierarchy:
    bounds = ((0.0, length), (0.0, 2.0))
    return AMRHierarchy(shape, bounds, periodic=(False, True))


def problem() -> dict:
    """A potential with n0 and T_e of the flux, B = 1/R: phi, epsilon, kappa and the divergence."""
    r, z = sympy.symbols("R Z", positive=True)
    flux = ((r * z) ** 2 + (KAPPA * (r**2 - MAJOR**2) / 2) ** 2) / EDGE**2
    density, temperature = 2 - flux, sympy.Rational(3, 2) - flux
    phi = sympy.sin(2 * r + z) + z * r / 3 + flux**2
    polarization = density * r**2 / 5
    flow = [r * polarization * sympy.diff(phi, x) for x in (r, z)]
    divergence = (sympy.diff(flow[0], r) + sympy.diff(flow[1], z)) / r
    parts = {
        "phi": phi,
        "polarization": polarization,
        "electrons": 40 * density / temperature,
        "divergence": divergence,
    }
    return {name: sympy.lambdify((r, z), part) for name, part in parts.items()}


def exact_average(mapping, function, labels) -> np.ndarray:
    """The average over the volume between two surfaces, by a periodic sum of 512 points."""
    angle = TURN * np.arange(512) / 512
    s = np.asarray(labels)[:, None]
    radius, height = mapping.physical((s, angle))
    weight = mapping.det((s, angle)) * radius
    return (function(radius, height) * weight).sum(axis=1) / weight.sum(axis=1)


def _outward(mapping, solver) -> np.ndarray:
    """The unit normal out of the domain at the nodes of the first surface."""
    angle = solver.nodes.lattice[solver.surface == 0, 1] * TURN
    angle = angle / solver.nodes.hierarchy.base_shape[1]
    along = mapping.jacobian((np.full_like(angle, 0.2), angle))[:, 1]
    normal = np.stack([-along[1], along[0]])  # counterclockwise: to the inside
    return normal / np.hypot(*normal)


@pytest.mark.parametrize("inner", ["dirichlet", "neumann"])
def test_manufactured_solution_is_second_order(inner) -> None:
    mapping, given = solovev(), problem()
    errors = []
    for n in (16, 32, 64):
        mesh = mesh_of(mapping, (n, 4 * n))
        exact = Dirichlet(given["phi"])
        solver = FluxSurfacePoisson(
            mesh,
            coefficient=given["polarization"],
            reaction=given["electrons"],
            faces={"x_lower": exact, "x_upper": exact},
        )
        points = solver.nodes.coordinates.T
        phi = given["phi"](*points)
        average = exact_average(mapping, given["phi"], np.linspace(0.2, 1.0, n + 1))
        source = -given["divergence"](*points)
        source += given["electrons"](*points) * (phi - average[solver.surface])
        if inner == "neumann":
            # the exact flux through the first surface, taken as a charge on its nodes
            step = 1e-5
            low, up = points[:, solver.surface == 0], points[:, solver.surface == 0]
            normal = _outward(mapping, solver)
            ahead = given["phi"](*(up + step * normal))
            slope = (ahead - given["phi"](*(low - step * normal))) / (2.0 * step)
            length = solver.nodes.face_measure("x_lower")[solver.surface == 0]
            charge = source * solver.volumes
            flow = given["polarization"](*low) * slope * length * TURN * low[0]
            charge[solver.surface == 0] += flow
            solver = FluxSurfacePoisson(
                mesh,
                coefficient=given["polarization"],
                reaction=given["electrons"],
                faces={"x_lower": Neumann(), "x_upper": exact},
            )
            found = solver.solve(charge=charge)
        else:
            found = solver.solve(source)
        errors.append(np.sqrt(np.average((found - phi) ** 2, weights=solver.volumes)))
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert orders.min() > 1.9, (errors, orders)
    assert errors[-1] < 1e-3


def test_a_large_aspect_ratio_gives_the_column() -> None:
    """R0 = 1e5 against the straight column, and both against its Bessel functions."""
    kappa, mode, major = 9.0, 3, 1e5
    s = np.linspace(0.5, 1.5, 33)
    angle = TURN * np.arange(64) / 64
    circles = FluxSurfaceMap(
        s, major + s[:, None] * np.cos(angle), s[:, None] * np.sin(angle)
    )
    column = AnnulusMap(2)
    straight = AMRHierarchy(
        (32, 128), ((0.5, 1.5), (0.0, TURN)), periodic=(False, True), map=column
    )
    wall = Dirichlet(lambda x, y: np.cos(mode * np.arctan2(y, x)) * (x**2 + y**2 > 1))
    torus_wall = Dirichlet(lambda x, y: wall.value(x - major, y))
    found = [
        FluxSurfacePoisson(
            mesh,
            coefficient=1.0,
            reaction=kappa,
            faces={"x_upper": condition},
            toroidal=toroidal,
        )
        for mesh, condition, toroidal in (
            (mesh_of(circles, (32, 128)), torus_wall, True),
            (straight, wall, False),
        )
    ]
    torus, plain = (solver.solve(np.zeros(33 * 128)) for solver in found)
    np.testing.assert_allclose(torus, plain, atol=1e-4)
    radius = np.hypot(*found[1].nodes.coordinates.T)
    k = np.sqrt(kappa)
    ratio = iv(mode, 0.5 * k) / kv(mode, 0.5 * k)
    radial = [iv(mode, k * r) - ratio * kv(mode, k * r) for r in (radius, 1.5)]
    turn = np.arctan2(*found[1].nodes.coordinates.T[::-1])
    exact = radial[0] / radial[1] * np.cos(mode * turn)
    assert np.abs(plain - exact).max() < 1.5e-3


def slab_solver(shape, density, temperature, mode: int, charge) -> np.ndarray:
    """One mode of the slab as picnic's `AdiabaticFieldSolver` has it: 1D, second order in x."""
    nx = shape[0]
    h, hy = 1.0 / nx, 2.0 / shape[1]
    x = np.linspace(0.0, 1.0, nx + 1)
    k2 = (2.0 / hy * np.sin(np.pi * mode / shape[1])) ** 2
    between = density(0.5 * (x[1:] + x[:-1])) / h**2
    diagonal = between[:-1] + between[1:] + density(x[1:-1]) * k2
    if mode:  # the electrons do not answer the average over y
        diagonal = diagonal + 50.0 * density(x[1:-1]) / temperature(x[1:-1])
    matrix = np.diag(diagonal) - np.diag(between[1:-1], 1) - np.diag(between[1:-1], -1)
    return np.concatenate([[0.0], np.linalg.solve(matrix, charge(x[1:-1])), [0.0]])


@pytest.mark.parametrize("mode", [0, 2])
def test_the_slab_agrees_with_the_mode_solver(mode) -> None:
    """The same equation without curvature: the difference is that of two second-order schemes."""

    def density(x):
        return 1.0 + 0.3 * np.cos(np.pi * x)

    def temperature(x):
        return 1.0 + 0.5 * x

    def charge(x):
        return np.sin(np.pi * x) + x * (1.0 - x)

    gaps = []
    for n in (16, 32):
        solver = FluxSurfacePoisson(
            slab((n, 2 * n)),
            coefficient=lambda x, y: density(x),
            reaction=lambda x, y: 50.0 * density(x) / temperature(x),
            toroidal=False,
        )
        x, y = solver.nodes.coordinates.T
        wave = np.cos(np.pi * mode * y)
        found = solver.solve(charge(x) * wave)
        radial = slab_solver((n, 2 * n), density, temperature, mode, charge)
        gaps.append(np.abs(found - radial[solver.surface] * wave).max())
        size = np.abs(radial).max()
    assert gaps[1] < 2e-3 * size
    if mode:
        assert gaps[0] / gaps[1] > 3.5
    else:  # the same differences up to the coefficient between the nodes
        assert gaps[1] < 1e-3 * size


def test_a_charge_constant_on_the_surfaces_gets_no_response() -> None:
    column = AnnulusMap(2)
    mesh = AMRHierarchy(
        (24, 48), ((0.5, 1.5), (0.0, TURN)), periodic=(False, True), map=column
    )
    found = []
    for kappa in (1e-3, 1e4):
        solver = FluxSurfacePoisson(
            mesh, coefficient=1.0, reaction=kappa, toroidal=False
        )
        source = np.sin(np.pi * (solver.surface / 24.0))
        found.append(solver.solve(source))
        assert np.abs(solver.response(found[-1])).max() < 1e-11 * kappa
    np.testing.assert_allclose(*found, rtol=1e-11, atol=1e-14)


def test_a_refined_slab_solves_and_keeps_the_surface_averages_exact() -> None:
    """A patch across part of the periodic axis, refined in both directions."""
    mesh = slab((4, 8))
    mesh.add_patch(level=1, box=((0, 8), (2, 6)))  # full x, partial y
    solver = FluxSurfacePoisson(
        mesh,
        coefficient=lambda x, y: 1.0 + 0.2 * x,
        reaction=lambda x, y: 2.0 + y,
        toroidal=False,
    )
    count = solver.nodes.num_nodes
    rng = np.random.default_rng(3)
    potential = rng.random(count)
    x = solver.nodes.coordinates[:, 0]
    # x is constant on a surface, so its average there is x itself
    average_x = solver.surface_average(x)
    np.testing.assert_allclose(average_x[solver.surface], x, atol=1e-14)
    # a linear potential satisfies the reaction-free part and has no average response
    linear = FluxSurfacePoisson(
        mesh,
        coefficient=1.0,
        reaction=5.0,
        toroidal=False,
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)},
    )
    found = linear.solve(np.zeros(count))
    np.testing.assert_allclose(found, x, atol=1e-12)
    # the weighted mean of the response vanishes on every surface
    response = solver.response(potential)
    weighted = np.bincount(solver.surface, weights=solver.volumes * response)
    np.testing.assert_allclose(weighted, 0.0, atol=1e-11 * solver.volumes.sum())
    # several planes at once and the unaveraged reaction agree with the one-plane solve
    single = solver.solve(potential)
    planes = solver.solve(np.stack([potential, -2.0 * potential]))
    np.testing.assert_allclose(planes[0], single, atol=1e-12)
    np.testing.assert_allclose(planes[1], -2.0 * single, atol=1e-12)
    plain = FluxSurfacePoisson(
        mesh,
        coefficient=lambda x, y: 1.0 + 0.2 * x,
        reaction=lambda x, y: 2.0 + y,
        toroidal=False,
        averaged=False,
    )
    plain_found = plain.solve(potential)
    assert np.isfinite(plain_found).all()
    np.testing.assert_allclose(
        plain.solve(2.0 * potential), 2.0 * plain_found, atol=1e-12
    )


@pytest.mark.parametrize("ratio", [2, (3, 2)], ids=["isotropic", "per-axis"])
def test_a_refined_flux_surface_solve_is_second_order(ratio) -> None:
    mapping, given = solovev(), problem()
    errors = []
    sizes = (12, 24) if ratio == (3, 2) else (16, 32)
    for n in sizes:
        mesh = AMRHierarchy(
            (n, 4 * n),
            mapping.bounds,
            periodic=mapping.periodic,
            map=mapping,
            refinement_ratio=ratio,
        )
        rs, rt = ratio if isinstance(ratio, tuple) else (ratio, ratio)
        # a patch over the middle half of the surfaces and the whole angle
        quarter = rs * (n // 4)
        mesh.add_patch(level=1, box=((quarter, 3 * quarter), (0, 4 * rt * n)))
        exact = Dirichlet(given["phi"])
        solver = FluxSurfacePoisson(
            mesh,
            coefficient=given["polarization"],
            reaction=given["electrons"],
            faces={"x_lower": exact, "x_upper": exact},
        )
        points = solver.nodes.coordinates.T
        phi = given["phi"](*points)
        low, high = mapping.bounds[0]
        finest = int(mesh.level_shape(mesh.max_level)[0])
        labels = low + solver.surface_lattice * (high - low) / finest
        average = exact_average(mapping, given["phi"], labels)
        source = -given["divergence"](*points)
        source += given["electrons"](*points) * (phi - average[solver.surface])
        found = solver.solve(source)
        weights = solver.volumes
        errors.append(np.sqrt(np.average((found - phi) ** 2, weights=weights)))
    assert errors[0] / errors[1] > 3.5, errors


def test_the_response_has_no_net_charge_on_any_surface() -> None:
    """In the torus, with a reaction that varies along the surfaces, for any potential."""
    solver = FluxSurfacePoisson(
        mesh_of(solovev(), (12, 40)),
        coefficient=1.0,
        reaction=lambda radius, height: 3.0 + np.sin(4.0 * radius) + height**2,
    )
    rng = np.random.default_rng(3)
    potential = rng.normal(size=solver.nodes.num_nodes)
    charge = solver.response(potential) * solver.volumes
    net = np.bincount(solver.surface, charge)
    assert np.abs(net).max() < 1e-13 * np.abs(charge).sum()
    zonal = rng.normal(size=13)[solver.surface]
    assert np.abs(solver.response(zonal)).max() < 1e-13
    # the solved equation, row by row: the stiffness and the response give the charge back
    free = solver.poisson.rows
    given = rng.normal(size=solver.nodes.num_nodes)
    phi = solver.solve(given)
    left = solver.poisson.stiffness @ phi[free]
    left += (solver.response(phi) * solver.volumes)[free]
    np.testing.assert_allclose(left, (given * solver.volumes)[free], atol=1e-10)


@pytest.mark.parametrize("mode", [0, 3])
def test_the_saturated_polarization_is_the_pade_form(mode) -> None:
    """A wave of the slab against lambda b / (1 + b), of second order; mode 0 has no reaction."""
    epsilon, kappa, limit = 0.05, 3.0, 2.0
    k2 = (2.0 * np.pi) ** 2 + (np.pi * mode) ** 2
    b = epsilon * k2 / limit
    answer = limit * b / (1.0 + b) + (kappa if mode else 0.0)
    errors = []
    for n in (32, 64):
        solver = FluxSurfacePoisson(
            slab((n, 2 * n)),
            coefficient=epsilon,
            reaction=kappa,
            saturation=limit,
            toroidal=False,
        )
        x, y = solver.nodes.coordinates.T
        wave = np.sin(2.0 * np.pi * x) * np.cos(np.pi * mode * y)
        errors.append(np.abs(solver.solve(wave) * answer - wave).max())
    assert errors[1] < 4e-3
    assert errors[0] / errors[1] > 3.7


def test_the_saturated_operator_is_symmetric_and_has_its_limit() -> None:
    """In the torus with coefficients of the point: reciprocity, and long waves for a large limit."""
    mesh, given = mesh_of(solovev(), (12, 40)), problem()
    common = {
        "coefficient": given["polarization"],
        "reaction": given["electrons"],
        "faces": {"x_lower": Neumann()},
    }
    solver = FluxSurfacePoisson(
        mesh, saturation=lambda r, z: 5.0 + np.sin(3.0 * r) + z, **common
    )
    one, two = np.random.default_rng(4).normal(size=(2, solver.nodes.num_nodes))
    fixed = solver.surface == 12
    one[fixed] = two[fixed] = 0.0
    found = solver.solve(charge=one), solver.solve(charge=two)
    assert two @ found[0] == pytest.approx(one @ found[1], rel=1e-10)
    assert one @ found[0] > 0.0
    # the ions answer less than those of long waves: the potential has more energy
    plain = FluxSurfacePoisson(mesh, **common)
    assert one @ found[0] > one @ plain.solve(charge=one)
    large = FluxSurfacePoisson(mesh, saturation=1e12, **common)
    np.testing.assert_allclose(large.solve(one), plain.solve(one), rtol=1e-6)


@pytest.mark.parametrize("ratio", [2, (3, 2)], ids=["isotropic", "per-axis"])
def test_a_refined_saturated_solve_is_second_order(ratio) -> None:
    """A wave on a refined slab against the Padé form, average and without it."""
    epsilon, kappa, limit, mode = 0.05, 3.0, 2.0, 1
    k2 = (2.0 * np.pi) ** 2 + (np.pi * mode) ** 2
    b = epsilon * k2 / limit
    answer = limit * b / (1.0 + b) + kappa
    errors = {True: [], False: []}
    sizes = (12, 24) if ratio == (3, 2) else (16, 32)
    rs, rt = ratio if isinstance(ratio, tuple) else (ratio, ratio)
    for n in sizes:
        mesh = AMRHierarchy(
            (n, 2 * n),
            ((0.0, 1.0), (0.0, 2.0)),
            periodic=(False, True),
            refinement_ratio=ratio,
        )
        mesh.add_patch(
            level=1, box=((rs * (n // 4), rs * (3 * n // 4)), (0, 2 * rt * n))
        )
        for averaged in (True, False):
            solver = FluxSurfacePoisson(
                mesh,
                coefficient=epsilon,
                reaction=kappa,
                saturation=limit,
                toroidal=False,
                averaged=averaged,
            )
            x, y = solver.nodes.coordinates.T
            wave = np.sin(2.0 * np.pi * x) * np.cos(np.pi * mode * y)
            found = solver.solve(wave)
            errors[averaged].append(np.abs(found * answer - wave).max())
    for averaged in (True, False):
        coarse, fine = errors[averaged]
        assert fine < 4e-3
        assert coarse / fine > 3.7


def test_a_refined_saturated_operator_is_symmetric_and_has_its_limit() -> None:
    """Reciprocity and the long-wave limit on refined patches, isotropic and per-axis."""
    rng = np.random.default_rng(4)
    for ratio, box in ((2, ((6, 18), (0, 80))), ((3, 2), ((6, 18), (0, 32)))):
        mesh = AMRHierarchy(
            (12, 40) if ratio == 2 else (8, 16),
            solovev().bounds if ratio == 2 else ((0.0, 1.0), (0.0, 2.0)),
            periodic=(False, True),
            map=solovev() if ratio == 2 else None,
            refinement_ratio=ratio,
        )
        if ratio == 2:
            given = problem()
            common = {
                "coefficient": given["polarization"],
                "reaction": given["electrons"],
            }
        else:
            common = {
                "coefficient": lambda x, y: 1.0 + 0.2 * x,
                "reaction": lambda x, y: 2.0 + y,
                "toroidal": False,
            }
        mesh.add_patch(level=1, box=box)

        def saturation(r, z):
            return 5.0 + np.sin(3.0 * r) + z

        solver = FluxSurfacePoisson(mesh, saturation=saturation, **common)
        one, two = rng.normal(size=(2, solver.nodes.num_nodes))
        found = solver.solve(charge=one), solver.solve(charge=two)
        assert two @ found[0] == pytest.approx(one @ found[1], rel=1e-10)
        plain = FluxSurfacePoisson(mesh, **common)
        assert one @ found[0] > one @ plain.solve(charge=one)
        large = FluxSurfacePoisson(mesh, saturation=1e12, **common)
        np.testing.assert_allclose(large.solve(one), plain.solve(one), rtol=1e-6)


@pytest.mark.parametrize("limit", [None, 30.0])
def test_without_the_average_the_reaction_acts_on_every_wave(limit) -> None:
    """In a slab: k^2 and the reaction for m = 0 as for m = 2, with either polarization."""
    mesh = slab((64, 64))
    settings = {
        "coefficient": 2.0,
        "reaction": 5.0,
        "saturation": limit,
        "toroidal": False,
    }
    solver = FluxSurfacePoisson(mesh, averaged=False, **settings)
    zonal = FluxSurfacePoisson(mesh, **settings)
    x, y = solver.nodes.coordinates.T
    for mode in (0, 2):
        wave = np.sin(np.pi * x) * np.cos(np.pi * mode * y)
        ions = 2.0 * np.pi**2 * (1 + mode**2)
        if limit is not None:
            ions /= 1.0 + ions / limit
        found = solver.solve(wave)
        np.testing.assert_allclose(found, wave / (ions + 5.0), atol=2e-4)
        np.testing.assert_allclose(solver.response(found), 5.0 * found)
        if mode:
            np.testing.assert_allclose(zonal.solve(wave), found, atol=1e-12)
        else:  # the electrons do not answer it there
            np.testing.assert_allclose(zonal.solve(wave), wave / ions, atol=2e-4)


def test_the_volumes_are_those_of_the_torus() -> None:
    solver = FluxSurfacePoisson(
        mesh_of(solovev(), (32, 128)), coefficient=1.0, reaction=1.0
    )
    # dV = 2 pi c / kappa dc dtheta / R, with R from the surface
    c = np.linspace(0.2, 1.0, 2001)[:, None] * EDGE
    angle = TURN * np.arange(256) / 256
    radius = np.sqrt(MAJOR**2 + 2.0 * c * np.cos(angle) / KAPPA)
    ring = (TURN * c / KAPPA / radius).mean(axis=1) * TURN
    assert solver.volumes.sum() == pytest.approx(np.trapezoid(ring, c[:, 0]), rel=2e-3)


def test_source_charge_field_and_arrays_agree() -> None:
    mesh = slab((8, 12))
    solver = FluxSurfacePoisson(mesh, coefficient=2.0, reaction=3.0, toroidal=False)
    count = solver.nodes.num_nodes
    source = np.random.default_rng(0).normal(size=count)
    found = solver.solve(source, potential="phi")
    np.testing.assert_allclose(solver.solve(charge=source * solver.volumes), found)
    np.testing.assert_array_equal(solver.nodes.from_patches("phi"), found)
    solver.nodes.to_patches(source, "phi")
    np.testing.assert_allclose(solver.solve("phi"), found)
    same = FluxSurfacePoisson(
        mesh,
        coefficient=np.full(count, 2.0),
        reaction=lambda x, y: 3.0,
        toroidal=False,
    )
    np.testing.assert_allclose(same.solve(source), found)
    assert "FluxSurfacePoisson" in repr(solver)
    with pytest.raises(ValueError, match="either a source or a charge"):
        solver.solve()
    with pytest.raises(ValueError, match="expected a source on the"):
        solver.solve(source[1:])
    with pytest.raises(ValueError, match="expected values on the"):
        solver.surface_average(source[1:])


@pytest.mark.parametrize("name", ["coefficient", "reaction", "saturation"])
@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
def test_a_bad_coefficient_is_named(name, bad) -> None:
    given = {"coefficient": 1.0, "reaction": 1.0}
    mesh = slab((4, 4))
    with pytest.raises(ValueError, match=f"the {name} must be positive and finite"):
        FluxSurfacePoisson(mesh, toroidal=False, **{**given, name: bad})
    one = np.ones(5 * 4)
    one[7] = bad
    with pytest.raises(ValueError, match=f"the {name} must be positive and finite"):
        FluxSurfacePoisson(mesh, toroidal=False, **{**given, name: one})
    with pytest.raises(ValueError, match=f"the {name} is a number"):
        FluxSurfacePoisson(mesh, toroidal=False, **{**given, name: one[1:]})


def test_what_the_solver_refuses() -> None:
    given = {"coefficient": 1.0, "reaction": 1.0, "toroidal": False}
    with pytest.raises(ValueError, match="known up to a constant"):
        FluxSurfacePoisson(
            slab((4, 4)), faces={"x_lower": Neumann(), "x_upper": Neumann()}, **given
        )
    with pytest.raises(NotImplementedError, match="x_upper takes a potential"):
        FluxSurfacePoisson(slab((4, 4)), faces={"x_upper": Neumann(1.0)}, **given)
    with pytest.raises(ValueError, match="unknown faces"):
        FluxSurfacePoisson(slab((4, 4)), faces={"y_lower": Neumann()}, **given)
    with pytest.raises(NotImplementedError, match="x_lower: with a saturation"):
        FluxSurfacePoisson(
            slab((4, 4)), faces={"x_lower": Dirichlet(1.0)}, saturation=1.0, **given
        )
    with pytest.raises(ValueError, match="second, periodic axis"):
        FluxSurfacePoisson(AMRHierarchy((4, 4)), **given)
    with pytest.raises(ValueError, match="needs R > 0"):
        FluxSurfacePoisson(slab((4, 4)), coefficient=1.0, reaction=1.0)


DEVICE = """
import cunumpy as xp, numpy as np
from patchwork import AMRHierarchy, FluxSurfacePoisson, Dirichlet, Neumann
from patchwork.tests.unit.test_flux_surface_poisson import mesh_of, slab, solovev
torus = mesh_of(solovev(), (12, 40))
varied = lambda r, z: 3.0 + np.sin(4.0 * r) + z**2
wall = {"x_upper": Dirichlet(lambda r, z: r * z)}
for mesh, settings in (
    (slab((6, 8)), {"reaction": 2.0, "toroidal": False}),
    (torus, {"reaction": varied, "faces": wall}),
    (torus, {"reaction": varied, "averaged": False, "faces": {"x_lower": Neumann()}}),
    (torus, {"reaction": varied, "saturation": varied}),
    (torus, {"reaction": varied, "saturation": varied, "averaged": False}),
):
    solver = FluxSurfacePoisson(mesh, coefficient=lambda r, z: 1.0 + 0.2 * r, **settings)
    source = np.random.default_rng(0).normal(size=(3, solver.nodes.num_nodes))
    host = np.stack([solver.solve(plane) for plane in source])
    np.testing.assert_allclose(solver.solve(source), host, rtol=1e-12)
    size = np.abs(host).max()
    for first in (source, source[0]):  # copies the factors
        solver.solve(xp.to_cupy(first))
    given = xp.to_cupy(source), xp.to_cupy(source * solver.volumes)
    with xp.profiling.assert_no_transfers():
        found = [
            solver.solve(given[0]), solver.solve(charge=given[1]), solver.solve(given[0][1])
        ]
    assert all(xp.is_gpu(phi) for phi in found)
    for phi, exact in zip(found, (host, host, host[1])):
        np.testing.assert_allclose(xp.to_numpy(phi), exact, rtol=0, atol=1e-11 * size)
refined = AMRHierarchy((4, 8), periodic=(False, True))
refined.add_patch(1, ((0, 8), (2, 6)))
solver = FluxSurfacePoisson(
    refined, coefficient=1.0, reaction=2.0, toroidal=False
)
source = np.random.default_rng(1).normal(size=solver.nodes.num_nodes)
host = solver.solve(source)
size = np.abs(host).max()
found = solver.solve(xp.to_cupy(source))
assert xp.is_gpu(found)
np.testing.assert_allclose(xp.to_numpy(found), host, rtol=0, atol=1e-11 * size)
planes = solver.solve(xp.to_cupy(np.stack([source, 2.0 * source])))
assert xp.is_gpu(planes)
np.testing.assert_allclose(
    xp.to_numpy(planes), np.stack([host, 2.0 * host]), rtol=0, atol=1e-11 * size
)
saturated = FluxSurfacePoisson(
    refined,
    coefficient=lambda x, y: 1.0 + 0.2 * x,
    reaction=lambda x, y: 2.0 + y,
    saturation=lambda x, y: 2.0 + x,
    toroidal=False,
)
host = saturated.solve(source)
size = np.abs(host).max()
found = saturated.solve(xp.to_cupy(source))
assert xp.is_gpu(found)
np.testing.assert_allclose(xp.to_numpy(found), host, rtol=0, atol=1e-11 * size)
print("DEVICE_OK")
"""


def test_a_device_solves_every_plane_without_the_host() -> None:
    """On the emulated CuPy: the potentials of the host, with every form of the operator."""
    environment = {**os.environ, "CUNUMPY_FAKE_CUPY": "1", "CUNUMPY_BACKEND": "cupy"}
    done = subprocess.run(
        [sys.executable, "-c", DEVICE],
        capture_output=True,
        text=True,
        env=environment,
        timeout=120,
        check=False,
    )
    assert "DEVICE_OK" in done.stdout, done.stderr[-3000:]


def test_planes_are_checked() -> None:
    solver = FluxSurfacePoisson(
        slab((4, 6)), coefficient=1.0, reaction=2.0, toroidal=False
    )
    count = solver.nodes.num_nodes
    assert solver.solve(charge=np.zeros((0, count))).shape == (0, count)
    with pytest.raises(ValueError, match="expected charges on the"):
        solver.solve(charge=np.zeros((2, count - 1)))
    with pytest.raises(ValueError, match="potential of one plane"):
        solver.solve(np.zeros((2, count)), potential="phi")
