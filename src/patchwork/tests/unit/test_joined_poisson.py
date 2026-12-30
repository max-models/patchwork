"""Hierarchies joined at faces: one problem, second order, nothing lost at the join."""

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
    CompositeNodes,
    Dirichlet,
    EmbeddedDirichlet,
    JoinedPoisson,
    Neumann,
    NodalPoisson,
    SquareRingMap,
)

SQUARE = ("x_lower", "x_upper", "y_lower", "y_upper")
INNER, OUTER = 0.125, 0.25


def exact(x, y):
    """A smooth potential, not zero on the walls."""
    return np.sin(3.0 * x + y + 1.0) * np.cos(2.0 * y - x)


def minus_laplacian(x, y):
    """Its source."""
    return 15.0 * exact(x, y) - 2.0 * np.cos(3.0 * x + y + 1.0) * np.sin(2.0 * y - x)


def walls():
    """The prescribed values of the outer block."""
    return {face: Dirichlet(exact) for face in SQUARE}


def device(n, refine=None):
    """A Cartesian mesh with a square hole, the ring in the hole, a Cartesian core."""
    lo, hi = n // 4, 3 * n // 4
    edge = AMRHierarchy(
        (n, n),
        ((-0.5, 0.5),) * 2,
        base_boxes=[
            ((0, n), (0, lo)),
            ((0, n), (hi, n)),
            ((0, lo), (lo, hi)),
            ((hi, n), (lo, hi)),
        ],
    )
    ring = AMRHierarchy(
        (n // 8, 2 * n),
        ((0.0, 2.0), (0.0, 4.0)),
        periodic=(False, True),
        map=SquareRingMap(inner=INNER, radius=0.2, outer=OUTER),
    )
    core = AMRHierarchy((n // 2, n // 2), ((-INNER, INNER),) * 2)
    if refine in ("edge", "edge4", "both"):
        # one patch on the outer side of the join, over half of the right side
        edge.add_patch(level=1, box=((2 * hi, 2 * hi + n // 4), (n // 2, n)))
    if refine == "edge4":
        edge.add_patch(
            level=2, box=((4 * hi, 4 * hi + n // 4), (5 * n // 4, 7 * n // 4))
        )
    if refine in ("ring", "ring4", "both"):
        ring.add_patch(level=1, box=((0, n // 4), (0, 4 * n)))
    if refine == "ring4":
        ring.add_patch(level=2, box=((0, n // 2), (0, 8 * n)))
    if refine == "core":
        core.add_patch(level=1, box=((0, n // 2), (0, n)))
    return [edge, ring, core]


JOINS = [((0, "inner"), (1, "x_upper")), ((1, "x_lower"), (2, SQUARE))]


def solved(n, refine=None, **options):
    """The solver, its sources and its potentials for the smooth problem."""
    solver = JoinedPoisson(
        device(n, refine), JOINS, faces=[walls(), None, None], **options
    )
    points = [block.nodes.coordinates.T for block in solver.blocks]
    sources = [minus_laplacian(*xy) for xy in points]
    return solver, sources, solver.solve(sources)


def error(solver, potentials):
    """The root mean square error over all blocks (their volumes add up to 1)."""
    return np.sqrt(
        sum(
            (block.volumes * (u - exact(*block.nodes.coordinates.T)) ** 2).sum()
            for block, u in zip(solver.blocks, potentials, strict=True)
        )
    )


@pytest.mark.parametrize("mass", ["consistent", "lumped", "centered"])
@pytest.mark.parametrize(
    "refine", [None, "edge", "edge4", "ring", "ring4", "core", "both"]
)
def test_second_order(mass, refine):
    """The error falls fourfold per halving, also with one side of a join refined."""
    errors = [error(*solved(n, refine, mass=mass)[::2]) for n in (32, 64)]
    assert errors[1] < 3.0e-4
    assert np.log2(errors[0] / errors[1]) > 1.9


@pytest.mark.parametrize("refine", [None, "edge4", "ring4", "core"])
def test_flux_is_conserved(refine):
    """What leaves one block enters the other, and it is the source inside."""
    solver, sources, potentials = solved(32, refine)
    for join in (0, 1):
        first, second = solver.flux(join, potentials, sources)
        assert abs(first + second) < 1.0e-11 * abs(first)
    inside = sum(
        (block.load @ source).sum()
        for block, source in zip(solver.blocks[1:], sources[1:], strict=True)
    )
    assert -solver.flux(0, potentials, sources)[1] == pytest.approx(inside, rel=1e-10)


@pytest.mark.parametrize("cells", [1, 2])
def test_a_core_of_a_few_cells(cells):
    """A core of one cell or four, in a ring of two cells across: conservative, no error."""
    core = AMRHierarchy((cells, cells), ((-INNER, INNER),) * 2)
    ring = AMRHierarchy(
        (2, 4 * cells),
        ((0.0, 2.0), (0.0, 4.0)),
        periodic=(False, True),
        map=SquareRingMap(inner=INNER, radius=0.2, outer=OUTER),
    )
    solver = JoinedPoisson([core, ring], [((0, SQUARE), (1, "x_lower"))])
    sources = [np.ones(block.nodes.num_nodes) for block in solver.blocks]
    potentials = solver.solve(sources)
    # the potential in the middle of a square of side 1/2 is 0.0737 / 4
    assert potentials[0].max() == pytest.approx(0.0184, rel=0.5)
    first, second = solver.flux(0, potentials, sources)
    assert -first == pytest.approx((2.0 * INNER) ** 2, rel=1.0e-12)
    assert first + second == pytest.approx(0.0, abs=1.0e-15)


def test_little_heat_leaks_across_the_field_at_the_joins():
    """Flux surfaces with an X-point that cross both joins, at 1e6 times the conductivity.

    The leak is the excess of the source's power on the exact temperature over
    that on the computed one, in units of the conductivity across the field.
    """

    def temperature(x, y):
        return np.cos(2.0 * np.pi * (x + 0.07)) * np.cos(2.0 * np.pi * (y - 0.03))

    def tensor(x, y):
        x, y = x + 0.07, y - 0.03
        slope = (
            2.0
            * np.pi
            * np.array(
                [
                    -np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y),
                    -np.cos(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y),
                ]
            )
        )
        along = np.array([slope[1], -slope[0]]) / np.maximum(np.hypot(*slope), 1.0e-30)
        cells = 1.0e6 * np.einsum("in,jn->nij", along, along)
        return cells + np.eye(2)

    def leak(n):
        blocks = device(n)
        fixed = {face: Dirichlet(temperature) for face in SQUARE}
        solver = JoinedPoisson(
            blocks,
            JOINS,
            faces=[fixed, None, None],
            coefficient=[tensor(*CompositeNodes(h).cell_centers.T) for h in blocks],
            mass="centered",
        )
        given = [temperature(*b.nodes.coordinates.T) for b in solver.blocks]
        sources = [8.0 * np.pi**2 * value for value in given]
        found = solver.solve(sources)
        power = [b.volumes * s for b, s in zip(solver.blocks, sources, strict=True)]
        exactly = sum((p * u).sum() for p, u in zip(power, given, strict=True))
        return (
            exactly / sum((p * u).sum() for p, u in zip(power, found, strict=True))
            - 1.0
        )

    leaks = [leak(n) for n in (64, 128)]
    assert abs(leaks[0]) < 0.05
    assert abs(leaks[1]) < 0.005


# Two halves of a rectangle: the same problem as on one mesh --------------------#
def halves(n=12, cut=0.5, right=None):
    """The unit square cut at ``x = cut``, ``n`` cells per unit length."""
    m = round(cut * n)
    return [
        AMRHierarchy((m, n), ((0.0, cut), (0.0, 1.0))),
        AMRHierarchy(right or (n - m, n), ((cut, 1.0), (0.0, 1.0))),
    ]


HALVES = [((0, "x_upper"), (1, "x_lower"))]


@pytest.mark.parametrize("mass", ["consistent", "lumped", "centered"])
@pytest.mark.parametrize("sides", [Dirichlet(exact), Neumann(0.3)])
def test_two_halves_are_one_mesh(mass, sides):
    """Joined halves give the potential of the uncut mesh, with an anisotropic coefficient."""
    if mass == "centered":

        def tensor(x, y):
            entries = np.array([[3.0 + x, 1.0 + 0.0 * x], [1.0 + 0.0 * x, 2.0 + y]])
            return entries

    else:

        def tensor(x, y):
            return 2.0 + x * y

    whole = AMRHierarchy((12, 12), ((0.0, 1.0),) * 2)
    faces = {"y_lower": sides, "y_upper": sides}
    ends = {"x_lower": Dirichlet(exact), "x_upper": Neumann(1.0)}

    def cellwise(solver_nodes):
        return tensor(*solver_nodes.cell_centers.T)

    def coefficient(mesh):
        values = cellwise(CompositeNodes(mesh))
        return np.moveaxis(values, -1, 0) if values.ndim == 3 else values

    single = NodalPoisson(
        whole, faces=faces | ends, coefficient=coefficient(whole), mass=mass
    )
    source = np.cos(5.0 * single.nodes.coordinates.sum(axis=1))
    expected = single.solve(source)
    meshes = halves()
    joined = JoinedPoisson(
        meshes,
        HALVES,
        faces=[
            faces | {"x_lower": ends["x_lower"]},
            faces | {"x_upper": ends["x_upper"]},
        ],
        coefficient=[coefficient(mesh) for mesh in meshes],
        mass=mass,
    )
    assert joined.num_unknowns == single.free.size
    found = joined.solve(
        [np.cos(5.0 * block.nodes.coordinates.sum(axis=1)) for block in joined.blocks]
    )
    table = {
        tuple(np.round(point, 9)): value
        for point, value in zip(single.nodes.coordinates, expected, strict=True)
    }
    for block, potential in zip(joined.blocks, found, strict=True):
        there = [table[tuple(np.round(point, 9))] for point in block.nodes.coordinates]
        np.testing.assert_allclose(potential, there, atol=1.0e-12)
    # a new coefficient factorizes again: twice the coefficient, half the response
    joined.set_coefficient([2.0 * coefficient(mesh) for mesh in meshes])
    zero = [np.zeros_like(u) for u in found]
    assert not np.allclose(joined.solve(zero)[0], found[0])


def test_the_potential_is_continuous():
    """A node of one side only has the interpolant of the shared ones, also at the wall."""
    solver = JoinedPoisson(
        halves(8, right=(8, 32)),
        HALVES,
        faces=[
            {face: Dirichlet(exact) for face in SQUARE if face != side}
            for side in ("x_upper", "x_lower")
        ],
    )
    sources = [np.ones(block.nodes.num_nodes) for block in solver.blocks]
    left, right = solver.solve(sources)
    lines = []
    for block, values, face in ((0, left, "x_upper"), (1, right, "x_lower")):
        nodes = solver.blocks[block].nodes
        on = nodes.face_nodes(face)
        on = on[np.argsort(nodes.coordinates[on, 1])]
        lines.append((nodes.coordinates[on, 1], values[on]))
    (y, coarse), (fine_y, fine) = lines
    inside = (fine_y > 0.0) & (fine_y < 1.0)
    np.testing.assert_allclose(
        fine[inside], np.interp(fine_y, y, coarse)[inside], atol=1.0e-13
    )


def test_a_linear_potential_is_exact():
    """Also where nodes of the finer side hang from a node with a prescribed value."""

    def linear(x, y):
        return 1.0 + 2.0 * x - 3.0 * y

    solver = JoinedPoisson(
        halves(8, right=(8, 32)),
        HALVES,
        faces=[
            {face: Dirichlet(linear) for face in SQUARE if face != side}
            for side in ("x_upper", "x_lower")
        ],
    )
    found = solver.solve([np.zeros(b.nodes.num_nodes) for b in solver.blocks])
    for block, potential in zip(solver.blocks, found, strict=True):
        expected = linear(*block.nodes.coordinates.T)
        np.testing.assert_allclose(potential, expected, atol=1.0e-12)


@pytest.mark.parametrize("cells", [1, 2, 8])
@pytest.mark.parametrize("ratio", [1, 2, 4])
@pytest.mark.parametrize("finer", [0, 1])
def test_a_join_along_a_periodic_axis(cells, ratio, finer):
    """One side may be finer up to the seam; a potential of x alone is exact."""
    counts = [cells, cells]
    counts[finer] *= ratio
    blocks = [
        AMRHierarchy(
            (4, n), ((0.5 * i, 0.5 * i + 0.5), (0.0, 1.0)), periodic=(False, True)
        )
        for i, n in enumerate(counts)
    ]
    solver = JoinedPoisson(blocks, HALVES)
    found = solver.solve([np.ones(block.nodes.num_nodes) for block in solver.blocks])
    for block, potential in zip(solver.blocks, found, strict=True):
        x = block.nodes.coordinates[:, 0]
        np.testing.assert_allclose(potential, 0.5 * x * (1.0 - x), atol=1.0e-13)


@pytest.mark.parametrize("ratio", [2, 4])
@pytest.mark.parametrize("finer", [0, 1])
def test_second_order_across_a_periodic_seam(ratio, finer):
    """A potential that varies along the join, with one side finer up to the seam."""

    def wave(x, y):
        return np.sin(np.pi * x) * np.cos(2.0 * np.pi * y + 0.4)

    errors = []
    for n in (16, 32):
        counts = [n, n]
        counts[finer] *= ratio
        blocks = [
            AMRHierarchy(
                (n // 2, m),
                ((0.5 * i, 0.5 * i + 0.5), (0.0, 1.0)),
                periodic=(False, True),
            )
            for i, m in enumerate(counts)
        ]
        solver = JoinedPoisson(blocks, HALVES)
        points = [block.nodes.coordinates.T for block in solver.blocks]
        found = solver.solve([5.0 * np.pi**2 * wave(*xy) for xy in points])
        errors.append(
            max(
                np.abs(u - wave(*xy)).max() for u, xy in zip(found, points, strict=True)
            )
        )
    assert errors[1] < 6.0e-3
    assert np.log2(errors[0] / errors[1]) > 1.85


def test_prescribed_values_that_vanish_at_the_ends_of_a_join():
    """Zero to round-off, and not the same round-off in both blocks."""

    def linear(x, y):
        return y * (1.0 - y) + 1.0e-17 * np.cos(1.0e3 * x)

    ends = [Dirichlet(linear), Dirichlet(lambda x, y: -linear(x, y) * 0.0 - 3.0e-17)]
    solver = JoinedPoisson(
        halves(8),
        HALVES,
        faces=[
            {"x_lower": ends[0], "y_lower": ends[0], "y_upper": ends[0]},
            {"x_upper": ends[0], "y_lower": ends[1], "y_upper": ends[1]},
        ],
    )
    for block, potential in zip(
        solver.blocks,
        solver.solve([np.full(b.nodes.num_nodes, 2.0) for b in solver.blocks]),
        strict=True,
    ):
        expected = linear(*block.nodes.coordinates.T)
        np.testing.assert_allclose(potential, expected, atol=1.0e-13)


def test_four_blocks_meet_at_a_node():
    """The corner of four blocks is one unknown."""
    quarters = [
        AMRHierarchy((4, 4), ((0.5 * i, 0.5 * i + 0.5), (0.5 * j, 0.5 * j + 0.5)))
        for j in (0, 1)
        for i in (0, 1)
    ]
    joins = [
        ((0, "x_upper"), (1, "x_lower")),
        ((2, "x_upper"), (3, "x_lower")),
        ((0, "y_upper"), (2, "y_lower")),
        ((1, "y_upper"), (3, "y_lower")),
    ]
    solver = JoinedPoisson(quarters, joins)
    assert solver.num_unknowns == 7 * 7
    found = solver.solve([np.ones(25)] * 4)
    single = NodalPoisson(AMRHierarchy((8, 8), ((0.0, 1.0),) * 2), mass="consistent")
    assert max(u.max() for u in found) == pytest.approx(single.solve(np.ones(81)).max())


@pytest.mark.parametrize(
    ("center", "radius", "tolerance"),
    [((0.25, 0.45), 0.15, 1.0e-12), ((0.5, 0.45), 0.2, 5.0e-3)],
)
def test_a_body(center, radius, tolerance):
    """A body gives the potential of the uncut mesh; across the join, nearly.

    The nodes on the join next to its surface have the two-point flux of a
    boundary node instead of the Shortley-Weller stencil.
    """

    def inside(points):
        return np.hypot(points[0] - center[0], points[1] - center[1]) < radius

    body = [EmbeddedDirichlet(inside, 1.0)]
    single = NodalPoisson(
        AMRHierarchy((16, 16), ((0.0, 1.0),) * 2), embedded=body, mass="lumped"
    )
    solver = JoinedPoisson(halves(16), HALVES, embedded=[body, body], mass="lumped")
    found = solver.solve([np.zeros(block.nodes.num_nodes) for block in solver.blocks])
    expected = single.solve(np.zeros(single.nodes.num_nodes))
    assert found[0].max() == 1.0
    for block, potential in zip(solver.blocks, found, strict=True):
        points = np.rint(16.0 * block.nodes.coordinates).astype(int)
        index = {
            tuple(point): node
            for node, point in enumerate(
                np.rint(16.0 * single.nodes.coordinates).astype(int)
            )
        }
        there = expected[[index[tuple(point)] for point in points]]
        np.testing.assert_allclose(potential, there, atol=tolerance)


@pytest.mark.parametrize("mass", ["lumped", "centered"])
def test_a_body_across_a_mapped_and_a_cartesian_block(mass):
    """Its surface crosses the join of the ring with the outer mesh: second order."""
    center, radius = (0.24, 0.05), 0.08

    def inside(points):
        return np.hypot(points[0] - center[0], points[1] - center[1]) < radius

    body = [EmbeddedDirichlet(inside, 1.0)]

    def shape(x, y):
        return 1.0 + (x - center[0]) ** 2 + (y - center[1]) ** 2 - radius**2

    errors = []
    for n in (32, 128):
        solver = JoinedPoisson(
            device(n),
            JOINS,
            faces=[{face: Dirichlet(shape) for face in SQUARE}, None, None],
            embedded=[body, body, body],
            mass=mass,
        )
        total = 0.0
        blocks = solver.blocks
        found = solver.solve([np.full(b.nodes.num_nodes, -4.0) for b in blocks])
        for block, potential in zip(blocks, found, strict=True):
            points = block.nodes.coordinates.T
            difference = np.where(inside(points), 0.0, potential - shape(*points))
            total += (block.volumes * difference**2).sum()
        errors.append(np.sqrt(total))
    assert np.log2(errors[0] / errors[1]) / 2.0 > 1.7


# Cylindrical (r, z) blocks -----------------------------------------------------#
RZ_JOINS = {"r": HALVES, "z": [((0, "y_upper"), (1, "y_lower"))]}


def rz_exact(r, z):
    """Even in the radius, not a parabola, and not zero on the walls."""
    return np.cos(2.0 * r * r) * np.exp(z)


def rz_conductivity(r, z):
    """A coefficient that varies along and across the joins."""
    return 1.0 + r * r + z


def rz_source(r, z):
    """Minus the divergence of ``rz_conductivity`` times the gradient of ``rz_exact``."""
    sine, cosine = np.sin(2.0 * r * r), np.cos(2.0 * r * r)
    laplacian = -8.0 * sine - 16.0 * r * r * cosine + cosine
    across = 2.0 * r * (-4.0 * r * sine) + cosine
    return -(rz_conductivity(r, z) * laplacian + across) * np.exp(z)


def rz_halves(cut, n, refine=None):
    """The cylinder r < 1, 0 < z < 1 cut at r = 1/2 or z = 1/2, ``n`` cells per length."""
    shape = (n // 2, n) if cut == "r" else (n, n // 2)
    bounds = {
        "r": (((0.0, 0.5), (0.0, 1.0)), ((0.5, 1.0), (0.0, 1.0))),
        "z": (((0.0, 1.0), (0.0, 0.5)), ((0.0, 1.0), (0.5, 1.0))),
    }[cut]
    finer = 2 if refine == "finer" else 1
    first = AMRHierarchy(shape, bounds[0], geometry="cylindrical")
    second = AMRHierarchy(
        tuple(finer * cells for cells in shape), bounds[1], geometry="cylindrical"
    )
    if refine == "patch":  # on the join, over the middle half of it
        along = (n // 2, 3 * n // 2)
        box = ((0, n // 2), along) if cut == "r" else (along, (0, n // 2))
        second.add_patch(level=1, box=box)
    return [first, second]


def rz_faces(cut, value):
    """The outer faces of both halves with one condition."""
    if cut == "r":
        ends = {"y_lower": value, "y_upper": value}
        return [ends, ends | {"x_upper": value}]
    return [
        {"x_upper": value, "y_lower": value},
        {"x_upper": value, "y_upper": value},
    ]


def rz_error(solver, potentials, solution):
    """The root of the volume integral of the squared error."""
    return np.sqrt(
        sum(
            (block.volumes * (u - solution(*block.nodes.coordinates.T)) ** 2).sum()
            for block, u in zip(solver.blocks, potentials, strict=True)
        )
    )


def values_at(nodes, potential):
    """The potential by the rounded position of its node."""
    return {
        tuple(np.round(point, 9)): value
        for point, value in zip(nodes.coordinates, potential, strict=True)
    }


@pytest.mark.parametrize("refine", [None, "finer", "patch"])
@pytest.mark.parametrize("cut", ["r", "z"])
def test_cylindrical_second_order(cut, refine):
    """A manufactured solve with a varying coefficient; a cut in z ends on the axis."""
    errors, fluxes = [], []
    for n in (16, 32, 64):
        meshes = rz_halves(cut, n, refine)
        solver = JoinedPoisson(
            meshes,
            RZ_JOINS[cut],
            faces=rz_faces(cut, Dirichlet(rz_exact)),
            coefficient=[
                rz_conductivity(*CompositeNodes(mesh).cell_centers.T) for mesh in meshes
            ],
            mass="lumped",
        )
        sources = [rz_source(*block.nodes.coordinates.T) for block in solver.blocks]
        found = solver.solve(sources)
        errors.append(rz_error(solver, found, rz_exact))
        fluxes.append(solver.flux(0, found, sources)[0])
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert errors[-1] < 3.0e-4
    assert (orders > 1.95).all()
    # the integral of K dphi/dn 2 pi r over the cut, first order as its ends are left out
    s, weight = np.polynomial.legendre.leggauss(20)
    s, weight = 0.5 * (s + 1.0), 0.5 * weight
    if cut == "r":
        slope = -2.0 * np.sin(0.5) * np.exp(s)
        through = (weight * np.pi * rz_conductivity(0.5, s) * slope).sum()
    else:
        slope = rz_exact(s, 0.5)
        through = (weight * 2.0 * np.pi * s * rz_conductivity(s, 0.5) * slope).sum()
    misses = np.abs(np.array(fluxes) - through)
    assert misses[-1] < 0.05 * abs(through)
    assert (misses[1:] < 0.6 * misses[:-1]).all()


@pytest.mark.parametrize("refine", [None, "finer", "patch"])
@pytest.mark.parametrize("cut", ["r", "z"])
def test_cylindrical_halves_are_one_mesh(cut, refine):
    """The joined halves give the potential of one hierarchy with the same leaf cells."""
    n = 16
    whole = AMRHierarchy((n, n), ((0.0, 1.0),) * 2, geometry="cylindrical")
    if refine is not None:
        along = (0, 2 * n) if refine == "finer" else (n // 2, 3 * n // 2)
        across = (n, 2 * n) if refine == "finer" else (n, 3 * n // 2)
        whole.add_patch(level=1, box=(across, along) if cut == "r" else (along, across))
    walls = {face: Dirichlet(0.0) for face in ("x_upper", "y_lower", "y_upper")}
    single = NodalPoisson(whole, metric="cylindrical", faces=walls, mass="lumped")
    joined = JoinedPoisson(
        rz_halves(cut, n, refine),
        RZ_JOINS[cut],
        faces=rz_faces(cut, Dirichlet(0.0)),
        mass="lumped",
    )
    assert joined.num_unknowns == single.free.size
    table = values_at(single.nodes, single.solve(np.ones(single.nodes.num_nodes)))
    ones = [np.ones(block.nodes.num_nodes) for block in joined.blocks]
    found = joined.solve(ones)
    for block, potential in zip(joined.blocks, found, strict=True):
        there = [table[tuple(np.round(point, 9))] for point in block.nodes.coordinates]
        np.testing.assert_allclose(potential, there, atol=1.0e-12)
    # twice the coefficient, half the potential
    joined.set_coefficient([2.0, 2.0])
    np.testing.assert_allclose(joined.solve(ones)[0], 0.5 * found[0], atol=1.0e-13)


@pytest.mark.parametrize("cut", ["r", "z"])
def test_cylindrical_flux_is_conserved(cut):
    """Without flux through the walls it is the source on one side, also on a finer one."""
    faces = rz_faces(cut, Neumann(0.0))
    faces[1]["x_upper" if cut == "r" else "y_upper"] = Dirichlet(0.0)
    solver = JoinedPoisson(
        rz_halves(cut, 16, "finer"), RZ_JOINS[cut], faces=faces, mass="lumped"
    )
    sources = [np.ones(block.nodes.num_nodes) for block in solver.blocks]
    first, second = solver.flux(0, solver.solve(sources), sources)
    volume = np.pi * (0.25 if cut == "r" else 0.5)
    assert first == pytest.approx(-volume, rel=1.0e-11)
    assert second == pytest.approx(volume, rel=1.0e-11)


@pytest.mark.parametrize(("cut", "refine"), [("r", None), ("r", "finer"), ("z", None)])
def test_a_sphere_across_a_cylindrical_join(cut, refine):
    """The potential a / R of a sphere on the axis whose surface crosses the join."""
    center, radius = 0.45, 0.3 if cut == "z" else 0.52

    def inside(points):
        return np.hypot(points[0], points[1] - center) < radius

    def outside(r, z):
        return radius / np.maximum(np.hypot(r, z - center), radius)

    body = [EmbeddedDirichlet(inside, 1.0)]
    errors = []
    for n in (32, 64, 128):
        solver = JoinedPoisson(
            rz_halves(cut, n, refine),
            RZ_JOINS[cut],
            faces=rz_faces(cut, Dirichlet(outside)),
            embedded=[body, body],
            mass="lumped",
        )
        found = solver.solve([np.zeros(b.nodes.num_nodes) for b in solver.blocks])
        errors.append(rz_error(solver, found, outside))
    assert errors[-1] < 5.0e-5
    assert np.log2(errors[0] / errors[-1]) / 2.0 > 1.7


@pytest.mark.parametrize("finer", [False, True])
def test_a_cylindrical_join_along_a_periodic_axis(finer):
    """A closed join: phi = cos(2 r^2) sin(2 pi z) at second order."""

    def wave(r, z):
        return np.cos(2.0 * r * r) * np.sin(2.0 * np.pi * z)

    def source(r, z):
        square = r * r
        radial = -8.0 * np.sin(2.0 * square) - 16.0 * square * np.cos(2.0 * square)
        return -radial * np.sin(2.0 * np.pi * z) + 4.0 * np.pi**2 * wave(r, z)

    errors = []
    for n in (16, 32, 64):
        meshes = [
            AMRHierarchy(
                (factor * n // 2, factor * n),
                (radii, (0.0, 1.0)),
                periodic=(False, True),
                geometry="cylindrical",
            )
            for radii, factor in (((0.0, 0.5), 1), ((0.5, 1.0), 2 if finer else 1))
        ]
        faces = [None, {"x_upper": Dirichlet(wave)}]
        solver = JoinedPoisson(meshes, HALVES, faces=faces, mass="lumped")
        sources = [source(*block.nodes.coordinates.T) for block in solver.blocks]
        found = solver.solve(sources)
        first, second = solver.flux(0, found, sources)
        assert abs(first + second) < 1.0e-11
        errors.append(rz_error(solver, found, wave))
    assert (np.log2(np.array(errors[:-1]) / errors[1:]) > 1.95).all()


def test_four_cylindrical_blocks_meet_at_a_node():
    """Both cuts at once give the potential of the uncut mesh."""
    quarters = [
        AMRHierarchy((4, 4), (radii, heights), geometry="cylindrical")
        for heights in ((0.0, 0.5), (0.5, 1.0))
        for radii in ((0.0, 0.5), (0.5, 1.0))
    ]
    joins = [
        ((0, "x_upper"), (1, "x_lower")),
        ((2, "x_upper"), (3, "x_lower")),
        ((0, "y_upper"), (2, "y_lower")),
        ((1, "y_upper"), (3, "y_lower")),
    ]
    solver = JoinedPoisson(quarters, joins, mass="lumped")
    whole = AMRHierarchy((8, 8), ((0.0, 1.0),) * 2, geometry="cylindrical")
    single = NodalPoisson(whole, metric="cylindrical", mass="lumped")
    table = values_at(single.nodes, single.solve(np.ones(81)))
    for block, u in zip(solver.blocks, solver.solve([np.ones(25)] * 4), strict=True):
        there = [table[tuple(np.round(point, 9))] for point in block.nodes.coordinates]
        np.testing.assert_allclose(u, there, atol=1.0e-13)


def test_a_cylindrical_block_fills_a_hole():
    """A block in a rectangular hole of another one gives the uncut mesh."""
    n = 16
    walls = [
        ((0, n), (0, 4)),
        ((0, n), (12, n)),
        ((0, 4), (4, 12)),
        ((12, n), (4, 12)),
    ]
    square = ((0.0, 1.0),) * 2
    outer = AMRHierarchy((n, n), square, base_boxes=walls, geometry="cylindrical")
    inner = AMRHierarchy((8, 8), ((0.25, 0.75),) * 2, geometry="cylindrical")
    solver = JoinedPoisson([outer, inner], [((0, "inner"), (1, SQUARE))], mass="lumped")
    whole = AMRHierarchy((n, n), square, geometry="cylindrical")
    single = NodalPoisson(whole, metric="cylindrical", mass="lumped")
    table = values_at(single.nodes, single.solve(np.ones(single.nodes.num_nodes)))
    ones = [np.ones(block.nodes.num_nodes) for block in solver.blocks]
    for block, u in zip(solver.blocks, solver.solve(ones), strict=True):
        there = [table[tuple(np.round(point, 9))] for point in block.nodes.coordinates]
        np.testing.assert_allclose(u, there, atol=1.0e-13)


def test_cylindrical_joins_are_checked():
    """Cylindrical blocks are not mixed; the axis is no join; the mass is lumped."""
    meshes = rz_halves("r", 8)
    cartesian = AMRHierarchy((4, 8), ((0.5, 1.0), (0.0, 1.0)))
    for blocks in ([meshes[0], cartesian], [cartesian, meshes[1]]):
        with pytest.raises(NotImplementedError, match="all cylindrical"):
            JoinedPoisson(blocks, HALVES, mass="lumped")
    with pytest.raises(ValueError, match="axis"):
        JoinedPoisson(meshes, [((0, "x_lower"), (1, "x_upper"))], mass="lumped")
    with pytest.raises(ValueError, match="lumped"):
        JoinedPoisson(meshes, HALVES)


# What is refused ----------------------------------------------------------------#
def test_what_does_not_fit_is_refused():
    """Every mistake in the blocks or the joins names itself."""
    good = halves()
    with pytest.raises(ValueError, match="at least one"):
        JoinedPoisson([], [])
    with pytest.raises(NotImplementedError, match="2D"):
        JoinedPoisson([AMRHierarchy((4, 4, 4), ((0.0, 1.0),) * 3)], [])
    with pytest.raises(ValueError, match="one entry per block"):
        JoinedPoisson(good, HALVES, faces=[None])
    with pytest.raises(ValueError, match="no block 2"):
        JoinedPoisson(good, [((0, "x_upper"), (2, "x_lower"))])
    with pytest.raises(ValueError, match="is joined"):
        JoinedPoisson(good, HALVES, faces=[{"x_upper": Dirichlet(0.0)}, None])
    with pytest.raises(ValueError, match="no other join"):
        JoinedPoisson(good, HALVES * 2)
    with pytest.raises(ValueError, match="no part of its boundary"):
        JoinedPoisson(good, [((0, "inner"), (1, "x_lower"))])
    # 12 cells against 9: only every third node of the finer side is shared
    with pytest.raises(ValueError, match="do not fit"):
        JoinedPoisson(halves(right=(6, 9)), HALVES)
    with pytest.raises(ValueError, match="do not fit"):  # the wrong side
        JoinedPoisson(good, [((0, "x_upper"), (1, "x_upper"))])
    _, ring, core = device(16)
    with pytest.raises(ValueError, match="do not fit"):  # one side of the four
        JoinedPoisson([ring, core], [((0, "x_lower"), (1, "x_lower"))])
    # three of the four: the fourth would hang from its two corners
    with pytest.raises(ValueError, match="where the other ends"):
        JoinedPoisson(
            [ring, core],
            [((0, "x_lower"), (1, SQUARE[:3]))],
            faces=[None, {"y_upper": Neumann(0.0)}],
        )
    with pytest.raises(ValueError, match="one block only"):
        JoinedPoisson(good, HALVES, faces=[{"y_lower": Neumann(0.0)}, None])
    insulated = [
        {face: Neumann(0.0) for face in SQUARE if face != side}
        for side in ("x_upper", "x_lower")
    ]
    with pytest.raises(ValueError, match="nothing fixes"):
        JoinedPoisson(good, HALVES, faces=insulated)
    free = {face: Neumann(0.0) for face in SQUARE}
    with pytest.raises(ValueError, match="joined to no other"):
        JoinedPoisson(good, [], faces=[free, None])
    solver = JoinedPoisson(good, HALVES)
    with pytest.raises(ValueError, match="one source per block"):
        solver.solve([np.zeros(3)])
    with pytest.raises(ValueError, match="nodes of block 1"):
        solver.solve([np.zeros(solver.blocks[0].nodes.num_nodes), np.zeros(3)])
    with pytest.raises(TypeError, match="block 1 is complex"):
        solver.solve(
            [
                np.zeros(b.nodes.num_nodes, t)
                for b, t in zip(solver.blocks, (float, complex), strict=True)
            ]
        )
    with pytest.raises(ValueError, match="one entry per block"):
        solver.set_coefficient([1.0])
    good[0].add_patch(level=1, box=((2, 6), (2, 6)))  # the mesh changed since
    with pytest.raises((ValueError, RuntimeError), match="hierarchy"):
        solver.solve([np.zeros(block.nodes.num_nodes) for block in solver.blocks])


def test_one_block_and_other_units():
    """Without joins it is `NodalPoisson`; lengths of any size and an offset match."""
    mesh = AMRHierarchy((8, 8), ((0.0, 1.0),) * 2)
    single = NodalPoisson(mesh, mass="consistent")
    source = np.arange(81.0)
    found = JoinedPoisson([mesh], []).solve([source])[0]
    np.testing.assert_allclose(found, single.solve(source), atol=1.0e-13)
    for size, offset in ((1.0e-7, 0.0), (1.0e6, 0.0), (1.0, 1.0e3)):
        half = [
            AMRHierarchy((4, 8), ((offset + a * size, offset + b * size), (0.0, size)))
            for a, b in ((0.0, 0.5), (0.5, 1.0))
        ]
        potentials = JoinedPoisson(half, HALVES).solve([np.ones(45), np.ones(45)])
        np.testing.assert_allclose(
            max(u.max() for u in potentials) / size**2,
            single.solve(np.ones(81)).max(),
            rtol=1.0e-9,
        )


@pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
def test_several_ranks_give_what_one_rank_gives():
    """The potential, the flux through the join and the matrix, on three ranks."""
    job = Path(__file__).with_name("_mpi_joined_poisson_job.py")
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    mpirun = ["timeout", "-k", "5", "100", "mpirun"]  # stops the ranks too
    command = [*mpirun, "-n", "3", "--oversubscribe", sys.executable, str(job)]
    result = subprocess.run(
        command, capture_output=True, text=True, check=False, env=env
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-3000:]
