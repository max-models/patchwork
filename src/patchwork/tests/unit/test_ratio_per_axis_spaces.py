"""The edge and face spaces, their patch fields and the curl-curl solve with a ratio per axis."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CompositeCells,
    CompositeEdges,
    CompositeFaces,
    CompositeNodes,
    CurlCurl,
    interpolate,
)
from patchwork.spaces.leaf_lattice import LeafLattice
from patchwork.tests.unit.test_curl_curl import error, manufactured
from patchwork.tests.unit.test_projections import (
    potential,
    potential_gradient,
    staggered_fields,
)
from patchwork.tests.unit.test_ratio_per_axis import CASES, IDS, every_case, refined

HIGHER = [
    (case, name) for case, name in zip(CASES, IDS, strict=True) if len(case[0]) > 1
]
planes_and_boxes = pytest.mark.parametrize(
    ("shape", "ratio"), [case for case, _ in HIGHER], ids=[name for _, name in HIGHER]
)


def spaces(shape, ratio, **options):
    mesh = refined(shape, ratio, **options)
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    return mesh, nodes, edges, CompositeFaces(edges) if len(shape) > 1 else None


def largest(matrix) -> float:
    return abs(matrix).max() if matrix.nnz else 0.0


# The sequence of the spaces ---------------------------------------------------------------- #


@pytest.mark.parametrize("periodic", [False, True])
@every_case
def test_the_edge_constraints_commute_with_the_gradient(shape, ratio, periodic) -> None:
    _, nodes, edges, _ = spaces(shape, ratio, periodic=(periodic,) * len(shape))
    filled = edges.gradient @ nodes.reduction
    assert largest(filled - edges.reduction @ filled) < 1e-13
    # the reduction leaves the free edges and depends on them alone
    free = np.flatnonzero(~edges.hanging)
    assert edges.reduction[:, np.flatnonzero(edges.hanging)].nnz == 0
    np.testing.assert_array_equal(
        edges.reduction[free][:, free].toarray(), np.eye(free.size)
    )


@pytest.mark.parametrize("periodic", [False, True])
@planes_and_boxes
def test_the_sequence_is_exact(shape, ratio, periodic) -> None:
    _, nodes, edges, faces = spaces(shape, ratio, periodic=(periodic,) * len(shape))
    if len(shape) == 2:
        assert largest(faces.cell_curl() @ edges.gradient) == 0.0
    else:
        curl = faces.curl
        assert largest(curl @ edges.gradient) == 0.0
        assert largest(faces.divergence @ curl) == 0.0
        filled = curl @ edges.reduction
        assert largest(filled - faces.reduction @ filled) < 1e-13
    # the flux through a hanging face is part of that of the coarse one: a divergence-free
    # uniform field stays divergence-free
    flux = np.where(faces.normal == 0, faces.area, 0.0)
    np.testing.assert_allclose(
        faces.reduction @ np.where(faces.hanging, 0.0, flux), flux, atol=1e-15
    )
    assert np.abs(faces.divergence @ flux).max() < 1e-14


@planes_and_boxes
def test_the_interpolants_commute(shape, ratio) -> None:
    mesh, nodes, edges, faces = spaces(shape, ratio)
    ndim = len(shape)
    difference = edges.gradient @ interpolate(nodes, potential) - interpolate(
        edges, potential_gradient, order=8
    )
    assert np.abs(difference).max() < 1e-13
    flux = interpolate(faces, lambda *x: (x[0] ** 2 * x[1], x[1] * x[-1], x[-1])[:ndim])

    def divergence(*x):
        if ndim == 2:
            return 2 * x[0] * x[1] + 2 * x[1]
        return 2 * x[0] * x[1] + x[2] + 1.0

    cells = interpolate(CompositeCells(mesh), divergence)
    assert np.abs(faces.divergence @ flux - cells).max() < 1e-13


def test_an_edge_hangs_only_where_the_face_is_refined() -> None:
    """Refined across x only: the y-edges at an x-interface are those of both cells."""
    mesh = AMRHierarchy((4, 4), refinement_ratio=(2, 1))
    mesh.add_patch(1, ((2, 6), (1, 3)))
    edges = CompositeEdges(CompositeNodes(mesh))
    faces = CompositeFaces(edges)
    # the fine x-edges at the two y-interfaces hang: two coarse edges, halved, at each
    assert set(edges.direction[edges.hanging]) == {0}
    assert edges.hanging.sum() == faces.hanging.sum() == 8
    assert set(faces.normal[faces.hanging]) == {1}
    np.testing.assert_array_equal(np.unique(edges.reduction.data), [0.5, 1.0])


@pytest.mark.parametrize("metric", ["mass", "consistent"])
@planes_and_boxes
def test_the_masses_give_the_energy_of_a_uniform_field(shape, ratio, metric) -> None:
    _, _, edges, faces = spaces(shape, ratio)
    field = np.arange(1.0, len(shape) + 1.0)
    for space, value in (
        (edges, field[edges.direction] * edges.length),
        (faces, field[faces.normal] * faces.area),
    ):
        energy = value @ space.mass(lumped=metric == "mass") @ value
        assert energy == pytest.approx(field @ field, rel=1e-12)


# Markers ----------------------------------------------------------------------------------- #


@pytest.mark.parametrize("periodic", [False, True])
@planes_and_boxes
def test_paths_conserve_the_charge(shape, ratio, periodic) -> None:
    ndim = len(shape)
    _, nodes, edges, _ = spaces(shape, ratio, periodic=(periodic,) * ndim)
    rng = np.random.default_rng(7)
    start = 0.15 + 0.7 * rng.random((ndim, 200))
    end = start + 0.3 * (rng.random((ndim, 200)) - 0.5)
    # along a face of the patches too
    start[0, :20] = end[0, :20] = 0.5
    charge = rng.random(200)
    current = edges.deposit_paths(start, end, charge)
    divergence = (edges.gradient @ nodes.reduction).T @ current
    change = nodes.reduction.T @ (
        nodes.deposit(end, charge) - nodes.deposit(start, charge)
    )
    np.testing.assert_allclose(divergence, change, atol=1e-12)
    # the compiled blocks give what one pass over all pieces gives
    np.testing.assert_allclose(
        edges.deposit_paths(start[:, 20:], end[:, 20:], charge[20:]),
        edges._deposit_pieces(start[:, 20:], end[:, 20:], charge[20:]),
        atol=1e-12,
    )


@pytest.mark.parametrize("periodic", [False, True])
@planes_and_boxes
def test_the_gathers_are_the_evaluation(shape, ratio, periodic) -> None:
    ndim = len(shape)
    _, _, edges, faces = spaces(shape, ratio, periodic=(periodic,) * ndim)
    rng = np.random.default_rng(8)
    points = rng.random((ndim, 500))
    for space, count in ((edges, edges.num_edges), (faces, faces.num_faces)):
        values = space.reduction @ rng.random(count)
        expected = np.array([matrix @ values for matrix in space.evaluation(points)])
        np.testing.assert_allclose(space.gather(points, values), expected, rtol=1e-11)
        vectors = rng.random((ndim, 500))
        assert space.deposit(points, vectors) @ values == pytest.approx(
            np.sum(vectors * expected), rel=1e-12
        )


# Patch fields ------------------------------------------------------------------------------ #


@every_case
def test_values_go_to_the_patches_and_back(shape, ratio) -> None:
    mesh, _, edges, faces = spaces(shape, ratio)
    rng = np.random.default_rng(9)
    for kind, space in (("edge", edges), ("face", faces)):
        if space is None:
            continue
        names = staggered_fields(mesh, kind, kind)
        values = space.reduction @ rng.random(space.reduction.shape[0])
        space.to_patches(values, names)
        np.testing.assert_allclose(space.from_patches(names), values, atol=1e-13)
        # a uniform field has its components as the means on every patch
        axis = edges.direction if kind == "edge" else faces.normal
        measure = edges.length if kind == "edge" else faces.area
        space.to_patches((axis + 1.0) * measure, names)
        for patch, (number, name) in itertools.product(mesh.patches, enumerate(names)):
            np.testing.assert_allclose(
                patch.field(name).local, number + 1.0, rtol=1e-12
            )


# The curl-curl solve ----------------------------------------------------------------------- #


@pytest.mark.parametrize("mass", ["lumped", "consistent"])
@pytest.mark.parametrize(
    ("shape", "ratio"),
    [
        ((8, 8), (2, 1)),
        ((8, 8), (4, 2)),
        ((4, 4, 4), (1, 2, 1)),
        ((4, 4, 4), (1, 1, 2)),
    ],
    ids=str,
)
def test_the_curl_curl_solve_converges(shape, ratio, mass) -> None:
    errors = []
    for factor in (1, 2):
        mesh = AMRHierarchy(tuple(factor * n for n in shape), refinement_ratio=ratio)
        mesh.add_patch(1, [(n // 4, 3 * n // 4) for n in mesh.level_shape(1)])
        solver = CurlCurl(mesh, beta=1.0, mass=mass)
        exact, load = manufactured(solver)
        errors.append(error(solver, solver.solve(load), exact))
    assert errors[0] / errors[1] > 2.5


@pytest.mark.parametrize("ratio", [(2, 1), [2, 4]], ids=str)
def test_the_leaf_lattice_refuses_other_ratios(ratio) -> None:
    with pytest.raises(NotImplementedError, match="LeafLattice needs one refinement"):
        LeafLattice(refined((16, 12), ratio))
