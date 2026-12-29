"""The nodal and cell spaces, their solvers and the time stepper with a ratio per axis."""

from __future__ import annotations

import math

import numpy as np
import pytest
from simgeometry import Circle

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeCells,
    CompositeEdges,
    CompositeNodes,
    CutCellOperator,
    Dirichlet,
    EmbeddedDirichlet,
    NodalPoisson,
)
from patchwork.solvers.multigrid import MultigridBackend
from patchwork.solvers.stencil_multigrid import why_assembled
from patchwork.tests.unit.test_mapped_bodies import UNIT, Round, rms, solved
from patchwork.tests.unit.test_ratio_per_axis import (
    CASES,
    every_case,
    levels_of,
    linear,
    refined,
)
from patchwork.time import TimeStepper

ANISOTROPIC = [
    (shape, ratio)
    for shape, ratio in CASES
    if len(shape) > 1 and any(len(set(one)) > 1 for one in levels_of(ratio, len(shape)))
]
anisotropic = pytest.mark.parametrize(
    ("shape", "ratio"),
    ANISOTROPIC,
    ids=[f"{len(s)}d-{r}".replace(" ", "") for s, r in ANISOTROPIC],
)


def linear_faces(ndim: int, function=linear) -> dict[str, Dirichlet]:
    return {
        f"{name}_{side}": Dirichlet(lambda *x: function(x))
        for name in "xyz"[:ndim]
        for side in ("lower", "upper")
    }


# The spaces ------------------------------------------------------------------------------- #


@every_case
def test_the_leaf_cells_fill_the_domain_once(shape, ratio) -> None:
    mesh = refined(shape, ratio)
    cells, nodes = CompositeCells(mesh), CompositeNodes(mesh)
    count = sum(math.prod(patch.shape) for patch in mesh.patches)
    for level, one in enumerate(levels_of(ratio, len(shape)), start=1):
        fine = sum(math.prod(patch.shape) for patch in mesh.patches_at_level(level))
        count -= fine // math.prod(one)
    assert cells.num_cells == count == cells.span.shape[0] == nodes.cell_span.shape[0]
    assert cells.volumes.sum() == pytest.approx(1.0, rel=1e-13)
    assert nodes.volumes.sum() == pytest.approx(1.0, rel=1e-13)
    np.testing.assert_allclose(
        cells.sizes, [mesh.spacing(level) for level in cells.level], rtol=1e-13
    )
    # each point of the finest lattice has the leaf cell that covers it
    lattice = np.stack(np.unravel_index(np.arange(cells.owner.size), cells.owner.shape))
    lower = cells.lattice[cells.owner.ravel()].T
    span = cells.sizes[cells.owner.ravel()].T * np.array(
        mesh.level_shape(mesh.max_level)
    ).reshape(-1, 1)
    assert np.all(lower <= lattice) and np.all(lattice < lower + np.rint(span))
    # one span per cell where the axes are refined alike, as for one ratio
    assert cells.span.ndim == (1 if mesh.isotropic else 2)


@every_case
def test_the_nodal_space_is_continuous_and_keeps_linear_functions(shape, ratio) -> None:
    mesh = refined(shape, ratio)
    nodes = CompositeNodes(mesh)
    value = linear(nodes.coordinates.T)
    # the hanging nodes follow from the free ones
    free = np.where(nodes.hanging, 0.0, value)
    np.testing.assert_allclose(nodes.reduction @ free, value, rtol=1e-13)
    # continuity: a random function of the space has one value on both sides of a face
    rng = np.random.default_rng(3)
    random = nodes.reduction @ np.where(nodes.hanging, 0.0, rng.random(value.size))
    shape_fine = np.array(mesh.level_shape(mesh.max_level))
    for axis in range(mesh.ndim):
        points = rng.random((mesh.ndim, 400))
        points[axis] = rng.integers(1, shape_fine[axis], 400) / shape_fine[axis]
        shift = np.zeros((mesh.ndim, 1))
        shift[axis] = 1e-10
        below = nodes.evaluation(points - shift) @ random
        above = nodes.evaluation(points + shift) @ random
        np.testing.assert_allclose(below, above, atol=1e-6)
    # a level's lattice sees the same function
    for level in range(3):
        lattice = np.meshgrid(
            *(np.linspace(0, 1, n + 1) for n in mesh.level_shape(level)), indexing="ij"
        )
        found = nodes.to_level(level) @ value
        np.testing.assert_allclose(found, linear(lattice).ravel(), rtol=1e-12)
        arrays = [value[nodes.patch_nodes(patch)] for patch in mesh.patches]
        arrays = [
            a.reshape([n + 1 for n in patch.shape])
            for a, patch in zip(arrays, mesh.patches, strict=True)
        ]
        found = nodes.sample_patches(arrays, level)
        np.testing.assert_allclose(found, linear(lattice), rtol=1e-12)
        found = nodes.from_level(level) @ linear(lattice).ravel()
        np.testing.assert_allclose(found, value, rtol=1e-12)


@every_case
def test_markers_deposit_as_they_gather(shape, ratio) -> None:
    mesh = refined(shape, ratio)
    nodes = CompositeNodes(mesh)
    rng = np.random.default_rng(4)
    points = rng.random((mesh.ndim, 3000))
    points[:, :2] = [[0.0, 1.0]] * mesh.ndim  # on the walls
    points[0, 2] = 1.5  # outside: no charge
    charge = rng.random(3000)
    inside = np.full(3000, -2, dtype=np.int64)
    found = nodes.deposit(points, charge, patches=inside)
    assert inside[2] == -1
    np.testing.assert_array_equal(inside[3:], mesh.locate(*points[:, 3:]))
    assert found.sum() == pytest.approx(np.delete(charge, 2).sum(), rel=1e-13)
    np.testing.assert_allclose(
        found @ nodes.coordinates, np.delete(points * charge, 2, axis=1).sum(axis=1)
    )
    np.testing.assert_allclose(
        nodes.evaluation(points[:, 3:]).T @ charge[3:],
        nodes.deposit(points[:, 3:], charge[3:]),
        atol=1e-12,
    )
    # more points than charges: the others are not read
    np.testing.assert_array_equal(found, nodes.deposit(np.c_[points, points], charge))


def test_a_deposit_refuses_wrong_arguments() -> None:
    nodes = CompositeNodes(refined((16, 12), (2, 1)))
    with pytest.raises(ValueError, match="points but"):
        nodes.deposit(np.zeros((2, 3)), np.ones(4))
    with pytest.raises(ValueError, match="int64 array"):
        nodes.deposit(np.zeros((2, 3)), np.ones(3), patches=np.zeros(3))


# The solvers ------------------------------------------------------------------------------ #


@pytest.mark.parametrize("mass", ["lumped", "consistent"])
@every_case
def test_the_nodal_solver_is_exact_for_a_linear_potential(shape, ratio, mass) -> None:
    mesh = refined(shape, ratio)
    solver = NodalPoisson(mesh, faces=linear_faces(mesh.ndim), mass=mass)
    found = solver.solve(np.zeros(solver.nodes.num_nodes))
    np.testing.assert_allclose(found, linear(solver.nodes.coordinates.T), rtol=1e-9)


@anisotropic
def test_the_nodal_backends_agree(shape, ratio) -> None:
    mesh = refined(shape, ratio)
    rng = np.random.default_rng(5)
    points, charge = rng.random((mesh.ndim, 500)), rng.random(500)
    found = {}
    for backend in ("lu", "amg", "multigrid", "auto"):
        solver = NodalPoisson(mesh, backend=backend)
        found[backend] = solver.solve(charge=solver.nodes.deposit(points, charge))
        np.testing.assert_allclose(
            found[backend], found["lu"], atol=1e-8 * np.abs(found["lu"]).max()
        )
    with pytest.raises(ValueError, match="one refinement ratio"):
        NodalPoisson(mesh, backend="distributed-multigrid")
    # the matrix-free multigrid is for levels refined by two along every axis
    solver = NodalPoisson(mesh, backend=MultigridBackend(matrix_free=True))
    assert why_assembled(solver) == "the levels are not refined by two"


@pytest.mark.parametrize("coarse_fine", ["conservative", "symmetric"])
@anisotropic
def test_the_cell_backends_agree(shape, ratio, coarse_fine) -> None:
    mesh = refined(shape, ratio)
    found = {}
    for backend in ("lu", "amg", "multigrid", "auto"):
        solver = CellOperator(mesh, backend=backend, coarse_fine=coarse_fine)
        found[backend] = solver.solve(1.0)
        np.testing.assert_allclose(
            found[backend], found["lu"], atol=1e-7 * np.abs(found["lu"]).max()
        )


def sine(points) -> np.ndarray:
    return np.prod([np.sin(np.pi * x) for x in points], axis=0)


@anisotropic
def test_the_solvers_converge_at_second_order(shape, ratio) -> None:
    errors = []
    for factor in (1, 2):
        mesh = AMRHierarchy(tuple(factor * n for n in shape), refinement_ratio=ratio)
        lower = np.array([0.25] * mesh.ndim)
        for level, width in ((1, 0.5), (2, 0.25)):
            box = [
                (round(a * n), round((a + width) * n))
                for a, n in zip(lower, mesh.level_shape(level), strict=True)
            ]
            mesh.add_patch(level, box)
        nodal, cell = NodalPoisson(mesh), CellOperator(mesh)
        scale = mesh.ndim * np.pi**2
        at, centers = nodal.nodes.coordinates.T, cell.cells.centers.T
        errors.append(
            (
                np.abs(nodal.solve(scale * sine(at)) - sine(at)).max(),
                np.abs(cell.solve(scale * sine(centers)) - sine(centers)).max(),
            )
        )
    order = np.log2(np.array(errors[0]) / np.array(errors[1]))
    assert np.all(order > 1.6), order


LAYER = 0.04


def layer(x, y) -> np.ndarray:
    """A layer at the wall ``x = 0`` that varies slowly along it, as a sheath does."""
    return np.exp(-x / LAYER) * (1.0 + 0.2 * np.cos(np.pi * y))


def layer_source(x, y) -> np.ndarray:
    wave = 0.2 * np.pi**2 * np.cos(np.pi * y)
    return np.exp(-x / LAYER) * wave - layer(x, y) / LAYER**2


def layer_solve(n: int, ratio) -> dict[str, tuple[float, int]]:
    """Largest errors and unknowns of both solvers, two levels at the wall."""
    mesh = AMRHierarchy((n, n), refinement_ratio=ratio)
    for level, width in ((1, 0.5), (2, 0.25)):
        along, across = mesh.level_shape(level)
        mesh.add_patch(level, ((0, round(width * along)), (0, across)))
    faces = linear_faces(2, lambda x: layer(*x))
    nodal, cell = NodalPoisson(mesh, faces=faces), CellOperator(mesh, faces=faces)
    x, y = nodal.nodes.coordinates.T
    a, b = cell.cells.centers.T
    return {
        "nodes": (
            np.abs(nodal.solve(layer_source(x, y)) - layer(x, y)).max(),
            nodal.nodes.num_nodes,
        ),
        "cells": (
            np.abs(cell.solve(layer_source(a, b)) - layer(a, b)).max(),
            cell.cells.num_cells,
        ),
    }


@pytest.mark.parametrize("space", ["nodes", "cells"])
def test_a_wall_layer_refined_across_it_only(space) -> None:
    """The error of isotropic refinement, at its order, with a third of the unknowns."""
    across = [layer_solve(n, (2, 1))[space] for n in (32, 64)]
    both = [layer_solve(n, 2)[space] for n in (32, 64)]
    for (error, count), (reference, reference_count) in zip(across, both, strict=True):
        assert error < 1.1 * reference
        assert count < 0.4 * reference_count
    assert across[0][0] / across[1][0] > 3.4


def disc(points) -> np.ndarray:
    return np.hypot(points[0] - 0.5, points[1] - 0.5) < 0.11


@pytest.mark.parametrize("ratio", [(2, 1), (1, 2), [(2, 1), (1, 2)], (4, 2)], ids=str)
def test_a_body_inside_the_finest_patch(ratio) -> None:
    """Second order, as with one ratio, with the body's surface between the nodes."""

    def exact(x, y):
        return 1.0 + 0.5 * np.log(np.maximum(np.hypot(x - 0.5, y - 0.5), 0.11) / 0.11)

    errors = []
    for n in (24, 48):
        mesh = AMRHierarchy((n, n), refinement_ratio=ratio)
        for level, width in ((1, 1 / 2), (2, 1 / 3)):
            mesh.add_patch(
                level,
                [
                    (round((0.5 - width / 2) * k), round((0.5 + width / 2) * k))
                    for k in mesh.level_shape(level)
                ],
            )
        solver = NodalPoisson(
            mesh,
            faces=linear_faces(2, lambda x: exact(*x)),
            embedded=[EmbeddedDirichlet(disc, 1.0)],
        )
        x, y = solver.nodes.coordinates.T
        found = solver.solve(np.zeros(x.size))
        errors.append(np.abs(found - exact(x, y)).max())
    assert errors[0] > 3.5 * errors[1]


def in_the_middle(n: int, ratio, **options) -> AMRHierarchy:
    """``n x n`` cells with the middle half refined once."""
    mesh = AMRHierarchy((n, n), refinement_ratio=ratio, **options)
    mesh.add_patch(1, [(k // 4, 3 * k // 4) for k in mesh.level_shape(1)])
    return mesh


@pytest.mark.parametrize("mass", ["lumped", "centered"])
@pytest.mark.parametrize("ratio", [(2, 1), (1, 2), (4, 2)], ids=str)
def test_a_body_in_a_tokamak(ratio, mass) -> None:
    """Mapped cells, and the ghost values inside a body, at second order."""
    errors = []
    for n in (24, 48):
        mesh = in_the_middle(n, ratio, bounds=UNIT, map="tokamak")
        solver, _, difference = solved(Round(), mesh, mass)
        errors.append(rms(solver, difference))
    assert np.log2(errors[0] / errors[1]) > 1.8


@pytest.mark.parametrize("ratio", [(2, 1), (1, 2), (4, 2)], ids=str)
def test_cut_cells_converge_and_conserve(ratio) -> None:
    def source(x, y):
        return 2.0 * np.pi**2 * sine((x, y))

    errors = []
    for n in (16, 32):
        operator = CutCellOperator(
            in_the_middle(n, ratio),
            body=Circle((0.5, 0.5), 0.15),
            boundary=Dirichlet(lambda x, y: sine((x, y))),
        )
        found = operator.solve(source)
        fluid = operator.fluid
        assert abs(operator.energy_balance(found, source)["residual"]) < 1e-10
        error = found[fluid] - sine(operator.geometry.centroids[fluid].T)
        volume = operator.geometry.fluid_volume[fluid]
        errors.append(np.sqrt(np.sum(error**2 * volume)))
    assert np.log2(errors[0] / errors[1]) > 1.7


@pytest.mark.parametrize(
    "options",
    [
        {"axis_nodes": (np.linspace(0, 1, 17) ** 1.2, None)},
        {"geometry": "cylindrical"},
        {"periodic": (False, True)},
    ],
    ids=["graded", "cylindrical", "periodic"],
)
def test_both_solvers_on_other_meshes(options) -> None:
    """A potential that depends on the first axis alone, against a mesh refined alike."""
    errors = []
    for ratio in ((2, 1), 2):
        mesh = refined((16, 12), ratio, **options)
        faces = {"x_upper": Dirichlet(1.0)}
        if "geometry" not in options:
            faces["x_lower"] = Dirichlet(0.0)
        nodal, cell = NodalPoisson(mesh, faces=faces), CellOperator(mesh, faces=faces)
        for solver, x in (
            (nodal, nodal.nodes.coordinates[:, 0]),
            (cell, cell.cells.centers[:, 0]),
        ):
            source = np.ones(x.size)
            if "geometry" in options:
                exact = 1.0 + 0.25 * (1.0 - x**2)
            else:
                exact = x + 0.5 * x * (1.0 - x)
            errors.append(np.abs(solver.solve(source) - exact).max())
    assert errors[0] < 1.5 * errors[2] + 1e-9 and errors[1] < 1.5 * errors[3] + 1e-9


# Refluxing and subcycling ----------------------------------------------------------------- #


def upwind_steps(ratio, *, subcycle: bool) -> tuple[AMRHierarchy, TimeStepper, float]:
    mesh = refined((16, 12), ratio, {"u": {"halo": 1}}, periodic=(True, True))
    for patch in mesh.patches:
        x, y = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = 1.0 + np.exp(
            -((x - 0.3) ** 2 + (y - 0.35) ** 2) / 0.01
        )
    mesh.restrict("u")

    def fluxes(patch):
        u = np.asarray(patch.field("u").local_with_halos)
        return u[:-1, 1:-1], 0.5 * u[1:-1, :-1]

    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", fluxes, dt),
        dt=0.2 * min(mesh.spacing(2 if not subcycle else 0)),
        subcycle=subcycle,
    )
    stepper.run(10)
    return mesh, stepper, before


@pytest.mark.parametrize("subcycle", [True, False])
@pytest.mark.parametrize(
    ("ratio", "steps"),
    [((2, 1), (2, 2)), ((1, 2), (2, 2)), ((4, 2), (4, 4)), ([2, (4, 1)], (2, 4))],
    ids=str,
)
def test_advection_conserves_the_integral(ratio, steps, subcycle) -> None:
    mesh, stepper, before = upwind_steps(ratio, subcycle=subcycle)
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    if subcycle:
        # a level takes as many steps as its largest ratio
        assert stepper.level(1).step_count == 10 * steps[0]
        assert stepper.level(2).step_count == 10 * steps[0] * steps[1]


# What still needs one ratio ---------------------------------------------------------------- #


@pytest.mark.parametrize("ratio", [(2, 1), [2, 4]], ids=str)
def test_the_edge_space_refuses_other_ratios(ratio) -> None:
    nodes = CompositeNodes(refined((16, 12), ratio))
    with pytest.raises(
        NotImplementedError, match="CompositeEdges needs one refinement"
    ):
        CompositeEdges(nodes)
