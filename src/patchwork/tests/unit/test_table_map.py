"""The compiled table of any 2D map: accuracy, inverse, hierarchy and devices."""

from __future__ import annotations

import shutil

import cunumpy as xp
import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CoordinateMap,
    CoreDiscMap,
    Dirichlet,
    FluxSurfaceMap,
    NodalPoisson,
    SquareRingMap,
    TableMap,
    TokamakMap,
)
from patchwork.solvers.reuse import hierarchy_layout

TURN = 2.0 * np.pi


class DShapedRing(CoordinateMap):
    """A ring with a D-shaped outer wall, given by its formula alone."""

    ndim = 2
    bounds = ((0.3, 1.0), (0.0, TURN))
    periodic = (False, True)

    def physical(self, logical):
        radius, angle = logical
        return (
            3.0 + radius * np.cos(angle + 0.4 * radius * np.sin(angle)),
            1.6 * radius * np.sin(angle),
        )


MAPS = [
    ("annulus", AnnulusMap(2), (128, 256)),
    ("core disc", CoreDiscMap(2), (192, 192)),
    ("tokamak", TokamakMap(2), (192, 192)),
    ("square ring", SquareRingMap(), (128, 256)),
    ("D ring", DShapedRing(), (128, 256)),
]


def sample_points(table: TableMap, count: int = 5000) -> np.ndarray:
    """Random logical points away from the singular corners of the core maps."""
    rng = np.random.default_rng(3)
    points = np.stack(
        [rng.uniform(lower, upper, count) for lower, upper in table.bounds],
        axis=0,
    )
    if table.singular_corners:
        near = (np.abs(points[0] - 0.5) > 0.45) & (np.abs(points[1] - 0.5) > 0.45)
        points[:, near] = 0.5 + 0.4 * (points[:, near] - 0.5)
    return points


def wrap_difference(table: TableMap, found: np.ndarray, exact: np.ndarray):
    """Difference of logical points modulo the map's periods."""
    difference = found - exact
    for axis, periodic in enumerate(table.periodic):
        if periodic:
            lower, upper = table.bounds[axis]
            period = upper - lower
            difference[axis] = (difference[axis] + 0.5 * period) % period - 0.5 * period
    return difference


@pytest.mark.parametrize(("name", "exact", "cells"), MAPS)
def test_the_table_matches_the_map_and_its_inverse(name, exact, cells) -> None:
    """F, DF, DF^-1 v and the Newton inverse of the table on the map itself."""
    table = TableMap(exact, cells=cells)
    points = sample_points(table)
    physical = np.stack(table.physical(tuple(points)))
    exact_physical = np.stack(exact.physical(tuple(points)))
    np.testing.assert_allclose(physical, exact_physical, rtol=0, atol=5e-7)
    jacobian = table.jacobian(tuple(points))
    exact_jacobian = exact.jacobian(tuple(points))
    assert np.max(np.abs(jacobian - exact_jacobian)) < 5e-6
    rng = np.random.default_rng(4)
    vectors = rng.normal(size=(2, points.shape[1]))
    pulled = table.apply_inverse_jacobian(points, vectors)
    spare = np.empty_like(pulled)
    assert table.apply_inverse_jacobian(points, vectors, out=spare) is spare
    np.testing.assert_array_equal(spare, pulled)
    exact_pulled = np.einsum(
        "ij...,j...->i...", exact.inverse_jacobian(tuple(points)), vectors
    )
    relative = np.linalg.norm(pulled - exact_pulled, axis=0) / np.maximum(
        np.linalg.norm(exact_pulled, axis=0), 1.0
    )
    assert relative.max() < 5e-6
    inverse = table.inverse_jacobian(tuple(points))
    exact_inverse = exact.inverse_jacobian(tuple(points))
    assert np.max(np.abs(inverse - exact_inverse)) < 5e-5
    back = table.inverse(tuple(physical))
    difference = wrap_difference(table, np.stack(back), points)
    assert np.max(np.abs(difference)) < 1e-10
    # and points of the exact map, which the table only approximates
    back_exact = table.inverse(tuple(exact_physical))
    difference = wrap_difference(table, np.stack(back_exact), points)
    assert np.max(np.abs(difference)) < 1e-6


def test_the_jacobian_is_continuous_over_the_cell_faces_but_not_over_kinks() -> None:
    """``DF`` has one value on each cell face and the periodic seam; a kink keeps its jump."""

    def jumps(table: TableMap, axis: int) -> np.ndarray:
        """The largest jump of ``DF`` over each cell face, the seam last."""
        lower, upper = table.bounds[axis]
        faces = np.linspace(lower, upper, table.cells[axis] + 1)[1:]
        low, high = table.bounds[1 - axis]
        along = np.linspace(low + 0.031, high - 0.047, 41)
        shift = 1e-13 * (upper - lower)
        first = np.where(faces == upper, lower, faces) + shift
        sides = []
        for side in (faces - shift, first):
            point = np.meshgrid(side, along, indexing="ij")
            sides.append(table.jacobian(tuple(point if axis == 0 else point[::-1])))
        return np.abs(sides[0] - sides[1]).max(axis=(0, 1, 3))

    for source, cells in (
        (DShapedRing(), (16, 32)),
        (ColellaMap(2, amplitude=0.1), (24, 24)),
        (CoreDiscMap(2), (24, 24)),
        (SquareRingMap(), (16, 32)),
        (AnnulusMap(2), (4, 8)),
    ):
        table = TableMap(source, cells=cells, lookup_size=32)
        for axis in range(2):
            lower, upper = table.bounds[axis]
            faces = np.linspace(lower, upper, cells[axis] + 1)[1:]
            kink = np.zeros(cells[axis], dtype=bool)
            for line in table.kinks[axis]:
                kink |= np.isclose(faces, line)
                kink[-1] |= bool(np.isclose(line, lower))
            jump = jumps(table, axis)
            if not table.periodic[axis]:
                jump, kink = jump[:-1], kink[:-1]  # the last face is a wall
            assert np.all(jump[~kink] < 1e-10), type(source).__name__
            assert np.all(jump[kink] > 1e-3), type(source).__name__


def test_the_table_of_a_flux_surface_map() -> None:
    """The table takes a map whose physical point is a spline, not a formula."""
    labels = np.linspace(0.2, 1.0, 8)
    angles = TURN * np.arange(16) / 16
    exact = FluxSurfaceMap(
        labels,
        3.0 + labels[:, None] * np.cos(angles),
        0.8 * labels[:, None] * np.sin(angles),
    )
    table = TableMap(exact, cells=(64, 64))
    points = sample_points(table, 300)
    np.testing.assert_allclose(
        np.stack(table.physical(tuple(points))),
        np.stack(exact.physical(tuple(points))),
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        table.jacobian(tuple(points)),
        exact.jacobian(tuple(points)),
        rtol=0,
        atol=1e-8,
    )
    physical = table.physical(tuple(points))
    np.testing.assert_allclose(
        wrap_difference(table, np.stack(table.inverse(physical)), points),
        0.0,
        atol=1e-12,
    )


def test_the_table_from_a_physical_callable_alone() -> None:
    """A map with only ``physical`` and its box gives the same values as a source."""
    source = DShapedRing()
    from_map = TableMap(source, cells=(64, 128))
    from_callable = TableMap(
        source.physical,
        cells=(64, 128),
        bounds=source.bounds,
        periodic=source.periodic,
    )
    np.testing.assert_array_equal(from_map.table, from_callable.table)
    points = sample_points(from_map, 500)
    np.testing.assert_array_equal(
        np.stack(from_map.physical(tuple(points))),
        np.stack(from_callable.physical(tuple(points))),
    )


def test_the_table_is_built_deterministically() -> None:
    first = TableMap(AnnulusMap(2), cells=(32, 64), lookup_size=32)
    second = TableMap(AnnulusMap(2), cells=(32, 64), lookup_size=32)
    np.testing.assert_array_equal(first.table, second.table)
    np.testing.assert_array_equal(first._guess, second._guess)


def test_a_kink_must_be_a_cell_face_of_the_table() -> None:
    with pytest.raises(ValueError, match="not a cell face"):
        TableMap(CoreDiscMap(2), cells=(128, 128))
    with pytest.raises(ValueError, match="not a cell face"):
        TableMap(SquareRingMap(), cells=(128, 255))
    with pytest.raises(ValueError, match="outside the table bounds"):
        TableMap(AnnulusMap(2), cells=(8, 8), kinks=((0.0,), (3.0,)))


def test_the_lookup_and_private_caches_do_not_enter_the_layout() -> None:
    """A solver layout keeps its signature after the inverse builds its cache."""
    table = TableMap(DShapedRing(), cells=(32, 64), lookup_size=32)
    mesh = AMRHierarchy((4, 8), map=table)
    before = hierarchy_layout(mesh)
    points = sample_points(table, 20)
    table.inverse(table.physical(tuple(points)))
    assert hierarchy_layout(mesh) == before
    # the derived map caches its search grid on its first inverse too
    derived_mesh = AMRHierarchy((4, 8), map=DShapedRing())
    derived_before = hierarchy_layout(derived_mesh)
    derived_mesh.map.inverse(derived_mesh.map.physical(tuple(points)))
    assert hierarchy_layout(derived_mesh) == derived_before


def test_the_table_inverse_reports_failures_and_freezes_converged_points() -> None:
    table = TableMap(AnnulusMap(2), cells=(32, 64), lookup_size=32)
    points = sample_points(table, 20)
    physical = table.physical(tuple(points))
    together = table.inverse(physical)
    alone = [table.inverse(tuple(value[i] for value in physical)) for i in range(20)]
    for axis in range(2):
        np.testing.assert_array_equal(
            together[axis], np.array([value[axis] for value in alone])
        )
    with xp.kernels.use_host_kernel_implementation("numpy"):
        together_numpy = table.inverse(physical)
    np.testing.assert_allclose(
        np.stack(together), np.stack(together_numpy), rtol=0, atol=1e-12
    )
    old = table.max_newton_steps
    table.max_newton_steps = 1
    try:
        with pytest.raises(RuntimeError, match="did not converge for 20 points"):
            table.inverse(physical)
    finally:
        table.max_newton_steps = old
    # non-finite points give NaN, finite ones still invert
    x, y = (np.asarray(values).copy() for values in physical)
    x[3], y[4] = np.nan, np.inf
    found = table.inverse((x, y))
    assert np.isnan(found[0][3]) and np.isnan(found[1][4])
    good = np.ones(20, dtype=bool)
    good[3] = good[4] = False
    np.testing.assert_allclose(
        wrap_difference(table, np.stack(found)[:, good], points[:, good]),
        0.0,
        atol=1e-10,
    )


def test_the_table_inverse_reaches_a_singular_corner() -> None:
    """Points near the four degenerate corners invert back, in both kernels."""
    logical = np.array(
        [
            [0.9734602747664127, 0.01, 0.99, 0.02, 0.98],
            [0.9705587631326238, 0.02, 0.01, 0.99, 0.97],
        ]
    )
    corners = (
        logical,
        1.0 - logical,
        np.stack([logical[0], 1.0 - logical[1]]),
        np.stack([1.0 - logical[0], logical[1]]),
    )
    points = np.concatenate(corners, axis=1)
    for implementation in ("numpy", "cpp"):
        with xp.kernels.use_host_kernel_implementation(implementation):
            table = TableMap(CoreDiscMap(2), cells=(24, 24))
            back = table.inverse(table.physical(tuple(points)))
            np.testing.assert_allclose(np.stack(back), points, rtol=0, atol=1e-10)


def test_the_numpy_and_cpp_kernels_agree() -> None:
    table = TableMap(DShapedRing(), cells=(32, 64), lookup_size=32)
    points = sample_points(table, 300)
    physical = table.physical(tuple(points))
    vectors = np.random.default_rng(5).normal(size=(2, points.shape[1]))
    results = {}
    for implementation in ("numpy", "cpp"):
        with xp.kernels.use_host_kernel_implementation(implementation):
            results[implementation] = (
                np.stack(table.physical(tuple(points))),
                table.jacobian(tuple(points)),
                table.inverse_jacobian(tuple(points)),
                table.apply_inverse_jacobian(points, vectors),
                table.inverse(physical),
                table.geometry(tuple(points)),
                table.cofactor(tuple(points)),
            )
    expected = results["numpy"]
    for index, other in enumerate(results["cpp"]):
        if isinstance(other, tuple):
            for one, two in zip(other, expected[index], strict=True):
                if isinstance(one, tuple):
                    for single, double in zip(one, two, strict=True):
                        np.testing.assert_allclose(
                            single, double, rtol=1e-11, atol=1e-11
                        )
                else:
                    np.testing.assert_allclose(one, two, rtol=1e-11, atol=1e-11)
        else:
            np.testing.assert_allclose(other, expected[index], rtol=1e-11, atol=1e-11)


def test_the_geometry_matches_the_separate_derivatives() -> None:
    """The one-pass geometry equals the separate derivatives, also in scalar form."""
    table = TableMap(DShapedRing(), cells=(32, 64), lookup_size=32)
    points = sample_points(table, 40)
    determinant, metric, inverse, cofactor = table.geometry(tuple(points))
    np.testing.assert_array_equal(determinant, table.det(tuple(points)))
    np.testing.assert_array_equal(metric, table.metric(tuple(points)))
    np.testing.assert_array_equal(inverse, table.inverse_metric(tuple(points)))
    np.testing.assert_array_equal(cofactor, table.cofactor(tuple(points)))
    jacobian = table.jacobian(tuple(points))
    determinant = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
    np.testing.assert_allclose(determinant, table.det(tuple(points)), rtol=1e-11)
    np.testing.assert_allclose(
        np.swapaxes(cofactor, 0, 1) / determinant,
        table.inverse_jacobian(tuple(points)),
        rtol=1e-10,
        atol=1e-10,
    )
    # flags leave out what was not asked
    only = table.geometry(tuple(points), metric=False, cofactor=False)
    assert only[1] is None and only[3] is None
    np.testing.assert_allclose(only[0], determinant, rtol=1e-14)
    np.testing.assert_array_equal(only[2], table.inverse_metric(tuple(points)))
    # scalar points keep the shape of the three matrices
    scalar = table.geometry((0.5, 1.0))
    assert scalar[0].shape == ()
    assert scalar[1].shape == (2, 2)
    assert scalar[2].shape == (2, 2)
    assert scalar[3].shape == (2, 2)
    # a map that does not override geometry uses the separate derivatives
    analytic = AnnulusMap(2)
    expected = (
        analytic.det((0.5, 1.0)),
        analytic.metric((0.5, 1.0)),
        analytic.inverse_metric((0.5, 1.0)),
        analytic.cofactor((0.5, 1.0)),
    )
    for found, wanted in zip(analytic.geometry((0.5, 1.0)), expected, strict=True):
        np.testing.assert_allclose(found, wanted, rtol=1e-14)
    assert analytic.geometry((0.5, 1.0), metric=False)[1] is None


DEVICE_JOB = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import CoordinateMap, TableMap

class DShapedRing(CoordinateMap):
    ndim = 2
    bounds = ((0.3, 1.0), (0.0, 2.0 * np.pi))
    periodic = (False, True)
    def physical(self, logical):
        r, t = logical
        return 3.0 + r * np.cos(t + 0.4 * r * np.sin(t)), 1.6 * r * np.sin(t)

table = TableMap(DShapedRing(), cells=(32, 64), lookup_size=32)
rng = np.random.default_rng(6)
q = np.stack([rng.uniform(*b, 200) for b in table.bounds], axis=0)
v = rng.normal(size=(2, 200))
x_host = np.stack(table.physical(tuple(q)))
h_jac = table.jacobian(tuple(q))
h_inv = table.inverse_jacobian(tuple(q))
h_pull = table.apply_inverse_jacobian(q, v)
h_back = np.stack(table.inverse(tuple(x_host)))
h_det = table.det(tuple(q))
h_metric = table.metric(tuple(q))
h_inv_metric = table.inverse_metric(tuple(q))
h_geometry = table.geometry(tuple(q))
h_cofactor = table.cofactor(tuple(q))

with (
    kernel_testing.fake_cupy_session(),
    xp.kernels.use_device_kernel_implementation("cuda"),
):
    import cupy as cp
    cq, cv, cx = cp.asarray(q), cp.asarray(v), cp.asarray(x_host)
    x = table.physical(tuple(cq))
    jac = table.jacobian(tuple(cq))
    inv = table.inverse_jacobian(tuple(cq))
    pull = table.apply_inverse_jacobian(cq, cv)
    back = table.inverse(tuple(cx))
    det = table.det(tuple(cq))
    metric = table.metric(tuple(cq))
    inv_metric = table.inverse_metric(tuple(cq))
    geometry = table.geometry(tuple(cq))
    cofactor = table.cofactor(tuple(cq))
    for value in (
        *x,
        jac,
        inv,
        pull,
        *back,
        det,
        metric,
        inv_metric,
        *geometry,
        cofactor,
    ):
        assert xp.is_gpu(value), type(value)
    np.testing.assert_allclose(xp.to_numpy(np.stack(x)), x_host, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(jac), h_jac, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(inv), h_inv, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(pull), h_pull, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(np.stack(back)), h_back, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(det), h_det, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(metric), h_metric, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(inv_metric), h_inv_metric, rtol=0, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(cofactor), h_cofactor, rtol=0, atol=1e-12)
    for one, two in zip(geometry, h_geometry, strict=True):
        np.testing.assert_allclose(xp.to_numpy(one), two, rtol=0, atol=1e-12)
print("TABLE_DEVICE_OK")
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="no C++ compiler")
def test_the_table_runs_on_the_fake_cupy() -> None:
    from cunumpy import kernel_testing

    done = kernel_testing.run_in_fake_cupy_subprocess(DEVICE_JOB, timeout=300)
    assert "TABLE_DEVICE_OK" in done.stdout


POISSON_CASES = [
    (
        "annulus",
        AnnulusMap(2),
        (128, 256),
        ((1.0, 2.0), (0.0, TURN)),
        (False, True),
        ("x_lower", "x_upper"),
    ),
    (
        "core disc",
        CoreDiscMap(2),
        (192, 192),
        ((0.0, 1.0),) * 2,
        (False, False),
        ("x_lower", "x_upper", "y_lower", "y_upper"),
    ),
    (
        "tokamak",
        TokamakMap(2),
        (192, 192),
        ((0.0, 1.0),) * 2,
        (False, False),
        ("x_lower", "x_upper", "y_lower", "y_upper"),
    ),
    (
        "square ring",
        SquareRingMap(),
        (128, 256),
        ((0.0, 2.0), (0.0, 4.0)),
        (False, True),
        ("x_lower", "x_upper"),
    ),
]


@pytest.mark.parametrize(
    ("name", "exact", "cells", "bounds", "periodic", "faces"), POISSON_CASES
)
def test_nodal_poisson_matches_the_analytic_map(
    name, exact, cells, bounds, periodic, faces
) -> None:
    """The table solves to the same errors as the analytic map, to printed digits."""
    table = TableMap(exact, cells=cells)

    def potential(x, y):
        return x * x - y * y

    exact_errors, table_errors, differences = [], [], []
    for n in (12, 24):
        shape = (n, 2 * n) if name in ("annulus", "square ring") else (n, n)
        solutions = []
        errors = []
        for mapping in (exact, table):
            mesh = AMRHierarchy(shape, bounds, periodic=periodic, map=mapping)
            solver = NodalPoisson(
                mesh,
                faces={face: Dirichlet(potential) for face in faces},
                backend="lu",
            )
            nodes = solver.nodes
            x, y = nodes.coordinates.T
            solution = solver.solve(source=np.zeros(nodes.num_nodes))
            solutions.append(solution)
            errors.append(np.abs(solution - potential(x, y)).max())
        exact_errors.append(errors[0])
        table_errors.append(errors[1])
        differences.append(np.max(np.abs(solutions[0] - solutions[1])))
    # the same errors to the digits of the printed comparison
    for found, wanted in zip(table_errors, exact_errors, strict=True):
        assert abs(found / wanted - 1.0) < 1.0e-3
    assert max(differences) < 1.0e-5
