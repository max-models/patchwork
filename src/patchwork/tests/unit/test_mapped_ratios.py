"""Mapped hierarchies with arbitrary, anisotropic ratios, 3D patches and adaptive regrid.

The mapped solvers, markers and regrid keep second order and conserve charge when a level
is refined by 3, by a ratio per axis, and in three dimensions.
"""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeNodes,
    Dirichlet,
    NodalPoisson,
)

TURN = 2.0 * np.pi
ANNULUS = ((1.0, 2.0), (0.0, TURN))
ANNULUS3D = ((1.0, 2.0), (0.0, TURN), (0.0, 1.0))


def exact2(x, y):
    return np.cos(x) + np.sin(2.0 * y)


def source2(x, y):
    return np.cos(x) + 4.0 * np.sin(2.0 * y)


def exact3(x, y, z):
    return np.cos(x) * np.sin(np.pi * z)


def source3(x, y, z):
    return (1.0 + np.pi**2) * np.cos(x) * np.sin(np.pi * z)


def ratio_tuple(ratio, ndim):
    if isinstance(ratio, int):
        return (ratio,) * ndim
    return tuple(ratio)


def add_middle_patch(mesh, ratio):
    """A level-1 patch over the middle half of the base cells, aligned to both levels."""
    ratios = ratio_tuple(ratio, mesh.ndim)
    box = tuple(
        ((n // 4) * r, (3 * n // 4) * r)
        for n, r in zip(mesh.level_shape(0), ratios, strict=True)
    )
    mesh.add_patch(1, box)
    return mesh


@pytest.mark.parametrize("kind", ["nodal", "cell"])
@pytest.mark.parametrize("ratio", [3, (2, 3)], ids=["3", "2x3"])
def test_the_2d_mapped_solvers_converge_with_other_ratios(kind, ratio) -> None:
    """A refined annulus keeps second order at a ratio of 3 and per axis."""
    errors = []
    for n in (8, 16):
        mesh = add_middle_patch(
            AMRHierarchy(
                (n, 2 * n),
                ANNULUS,
                periodic=(False, True),
                map="annulus",
                refinement_ratio=ratio,
            ),
            ratio,
        )
        faces = {"x_lower": Dirichlet(exact2), "x_upper": Dirichlet(exact2)}
        if kind == "nodal":
            solver = NodalPoisson(mesh, faces=faces)
            points, volumes = solver.nodes.coordinates, solver.volumes
        else:
            solver = CellOperator(mesh, faces=faces, backend="lu")
            points, volumes = solver.cells.centers, solver.cells.volumes
        difference = solver.solve(source2(*points.T)) - exact2(*points.T)
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert np.log2(errors[0] / errors[1]) > 1.8


@pytest.mark.parametrize("kind", ["nodal", "cell"])
@pytest.mark.parametrize("ratio", [3, (2, 3, 2)], ids=["3", "2x3x2"])
def test_the_3d_mapped_solvers_converge_with_other_ratios(kind, ratio) -> None:
    """A refined 3D annulus keeps second order at a ratio of 3 and per axis."""
    errors = []
    for n in (4, 8):
        mesh = add_middle_patch(
            AMRHierarchy(
                (n, 2 * n, n),
                ANNULUS3D,
                periodic=(False, True, False),
                map="annulus",
                refinement_ratio=ratio,
            ),
            ratio,
        )
        faces = {
            f"{axis}_{side}": Dirichlet(exact3)
            for axis in "xz"
            for side in ("lower", "upper")
        }
        if kind == "nodal":
            solver = NodalPoisson(mesh, faces=faces)
            points, volumes = solver.nodes.coordinates, solver.volumes
        else:
            solver = CellOperator(mesh, faces=faces, backend="lu")
            points, volumes = solver.cells.centers, solver.cells.volumes
        difference = solver.solve(source3(*points.T)) - exact3(*points.T)
        errors.append(np.sqrt(np.sum(difference**2 * volumes) / volumes.sum()))
    assert np.log2(errors[0] / errors[1]) > 1.75


def mapped_markers_mesh(ratio, ndim):
    """A mapped hierarchy with two nested patches at the ratio ``ratio``."""
    ratios = ratio_tuple(ratio, ndim)
    if ndim == 2:
        base, bounds, periodic = (8, 16), ANNULUS, (False, True)
    else:
        base, bounds, periodic = (8, 16, 4), ANNULUS3D, (False, True, False)
    mesh = AMRHierarchy(
        base,
        bounds,
        periodic=periodic,
        map="annulus",
        refinement_ratio=ratio,
    )
    inner = {
        2: ((2, 6), (4, 12)),
        3: ((2, 6), (4, 12), (1, 3)),
    }[ndim]
    deeper = {
        2: ((3, 5), (6, 10)),
        3: ((3, 5), (6, 10), (1, 2)),
    }[ndim]
    mesh.add_patch(
        1,
        tuple((a * r, b * r) for (a, b), r in zip(inner, ratios, strict=True)),
    )
    mesh.add_patch(
        2,
        tuple((a * r * r, b * r * r) for (a, b), r in zip(deeper, ratios, strict=True)),
    )
    mesh.allocate_field("q", centering="node", halo=2)
    return mesh


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("ratio", [3, (2, 3)], ids=["3", "2x3"])
def test_markers_conserve_charge_on_mapped_ratios(ndim, ratio) -> None:
    """Deposit and gather on refined mapped hierarchies with a ratio of 3 and per axis."""
    if ndim == 3 and isinstance(ratio, tuple):
        ratio = (ratio[0], ratio[1], ratio[0])
    mesh = mapped_markers_mesh(ratio, ndim)
    rng = np.random.default_rng(17)
    count = 300
    lower = np.array([lo for lo, _ in mesh.bounds])[:, None]
    length = np.array([hi - lo for lo, hi in mesh.bounds])[:, None]
    points = lower + length * rng.uniform(0.01, 0.99, (ndim, count))
    charge = rng.normal(size=count)
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(points, charge, logical=True)
    mesh.deposit(*points, charge, "q", logical=True)
    mesh.accumulate_halos("q")
    found = nodes.from_patches("q")
    np.testing.assert_allclose(found, expected, rtol=0.0, atol=1.0e-12)
    assert found.sum() == pytest.approx(charge.sum(), rel=1.0e-12)

    values = rng.normal(size=nodes.num_nodes)
    values = nodes.reduction @ values[: nodes.reduction.shape[1]]
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    gathered = mesh.interpolate(*points, "q", logical=True)
    assert gathered @ charge == pytest.approx(values @ expected, rel=1.0e-11)


@pytest.mark.parametrize("kind", ["nodal", "cell"])
@pytest.mark.parametrize("ratio", [3, (2, 3)], ids=["3", "2x3"])
def test_adaptive_regrid_on_a_mapped_ratio(kind, ratio) -> None:
    """Regridding a mapped hierarchy with a ratio of 3 and per axis leaves a solvable mesh."""
    mesh = AMRHierarchy(
        (8, 16),
        ANNULUS,
        periodic=(False, True),
        map="annulus",
        refinement_ratio=ratio,
    )
    mesh.allocate_field("u", halo=1)
    for patch in mesh.patches:
        patch.field("u").local[...] = 2.0
    points = np.meshgrid(
        *((np.arange(n) + 0.5) / n for n in mesh.level_shape(0)), indexing="ij"
    )
    tags = {0: sum((p - 0.45) ** 2 for p in points) < 0.02}
    refined = mesh.regrid(tags)
    assert refined.max_level == 1
    for patch in refined.patches:
        if patch.level == 0:
            continue
        values = patch.field("u").local
        assert np.allclose(values[np.isfinite(values)], 2.0)

    faces = {"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)}
    if kind == "nodal":
        solver = NodalPoisson(refined, faces=faces)
        solution = solver.solve(np.zeros(solver.nodes.num_nodes))
    else:
        solver = CellOperator(refined, faces=faces, backend="multigrid")
        solution = solver.solve(np.zeros(solver.cells.num_cells))
    assert np.all(np.isfinite(solution))
