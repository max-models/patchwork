"""Hierarchies joined at faces: one problem, second order, nothing lost at the join."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    Dirichlet,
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
    if refine in ("edge", "edge4"):
        # one patch on the outer side of the join, over half of the right side
        edge.add_patch(level=1, box=((2 * hi, 2 * hi + n // 4), (n // 2, n)))
    if refine == "edge4":
        edge.add_patch(level=2, box=((4 * hi, 4 * hi + n // 4), (5 * n // 4, 7 * n // 4)))
    if refine == "ring":
        ring.add_patch(level=1, box=((0, n // 4), (0, 4 * n)))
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
    """The largest error on the nodes of all blocks."""
    return max(
        np.abs(u - exact(*block.nodes.coordinates.T)).max()
        for block, u in zip(solver.blocks, potentials, strict=True)
    )


@pytest.mark.parametrize("mass", ["consistent", "lumped", "centered"])
@pytest.mark.parametrize("refine", [None, "edge", "edge4", "ring", "core"])
def test_second_order(mass, refine):
    """The error falls fourfold per halving, also with one side of a join refined."""
    errors = [error(*solved(n, refine, mass=mass)[::2]) for n in (32, 64)]
    assert errors[1] < 2.0e-3
    assert np.log2(errors[0] / errors[1]) > 1.7


@pytest.mark.parametrize("refine", [None, "edge4", "core"])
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
