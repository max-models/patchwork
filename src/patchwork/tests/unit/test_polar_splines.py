"""Polar splines: the sequence, the map, and the marker deposit and gather with an axis."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel
from maybempi import MPI
from scipy import sparse
from scipy.sparse.linalg import lsqr, spsolve

from patchwork import PolarSplineMap, PolarSplines
from patchwork.kernels.push_polar_covectors import kernel
from patchwork.maps.polar_map import polar_disc

TURN = 2.0 * np.pi
pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() > 1, reason="the job of test_ranks_* runs under mpirun"
)

SHAPES = {
    "disc": (2, {}),
    "section": (2, {"major_radius": 3.0, "elongation": 1.6, "triangularity": 0.4}),
    "column": (3, {"length": 2.0, "minor_radius": 0.7}),
    "torus": (
        3,
        {
            "major_radius": 3.0,
            "elongation": 1.6,
            "triangularity": -0.3,
            "toroidal": True,
        },
    ),
}


def space(name: str, cells=(4, 8, 4), degree: int = 3) -> PolarSplines:
    """The polar splines of one of the shapes."""
    ndim, shape = SHAPES[name]
    return PolarSplines(cells[:ndim], degree, **shape)


def points(splines: PolarSplines, count: int = 300, seed: int = 0) -> list[np.ndarray]:
    """Random logical points, the angles over several turns; some at the axis and the wall."""
    rng = np.random.default_rng(seed)
    found = [np.sqrt(rng.uniform(0.0, 1.0, count))]
    found += [rng.uniform(-9.0, 9.0, count) for _ in range(splines.ndim - 1)]
    found[0][:4] = 0.0, 1e-300, 1e-12, 1.0
    return found


def smooth(name: str, x):
    """A smooth function of the physical point, periodic on the column, and its gradient."""
    if name == "column":
        wave = TURN / 2.0
        f = np.exp(0.6 * x[0]) * np.cos(1.1 * x[1] - 0.3) * (2 + np.sin(wave * x[2]))
        slope = np.exp(0.6 * x[0]) * np.cos(1.1 * x[1] - 0.3) * np.cos(wave * x[2])
        across = np.exp(0.6 * x[0]) * np.sin(1.1 * x[1] - 0.3)
        return f, np.stack(
            [0.6 * f, -1.1 * across * (2 + np.sin(wave * x[2])), wave * slope]
        )
    k = np.array([0.6, 1.1, -0.4])[: len(x)]
    phase = sum(a * b for a, b in zip(k, x, strict=True)) + 0.2
    return np.sin(phase), k[:, None] * np.cos(phase)


def fitted(splines: PolarSplines, name: str) -> np.ndarray:
    """The potential closest to `smooth` at the Gauss points of every cell."""
    nodes, weights = np.polynomial.legendre.leggauss(splines.degree + 1)
    axes, measures = [], []
    for n, h in zip(splines.num_cells, splines.cell_size, strict=True):
        axes.append((h * (np.arange(n)[:, None] + 0.5 * (nodes + 1.0))).ravel())
        measures.append(np.tile(0.5 * h * weights, n))
    logical = [a.ravel() for a in np.meshgrid(*axes, indexing="ij")]
    weight = np.ones(1)
    for m in measures:
        weight = np.outer(weight, m).ravel()
    weight = weight * splines.map.det(tuple(logical))
    values, _ = smooth(name, splines.physical_points(*logical))
    matrix = splines.evaluation(*logical)
    mass = (matrix.T @ sparse.diags(weight) @ matrix).tocsc()
    return spsolve(mass, matrix.T @ (weight * values))


# The sequence ---------------------------------------------------------------------#
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("cells", [(3, 5), (1, 4), (3, 5, 3), (2, 4, 1)])
def test_the_sequence_is_exact(cells, degree) -> None:
    splines = PolarSplines(cells, degree)
    rank = np.linalg.matrix_rank
    gradient, curl = splines.gradient(), splines.curl()
    sizes = splines.num_dofs
    assert gradient.shape == (sizes[1], sizes[0]) and curl.shape == sizes[2:0:-1]
    assert abs(curl @ gradient).max() < 1e-15
    assert rank(gradient.toarray()) == sizes[0] - 1  # only the constants
    for form, size in enumerate(sizes):
        assert rank(splines.extraction(form).toarray()) == size
    if len(cells) == 2:
        assert sizes == (
            3 + (cells[0] + degree - 2) * cells[1],
            2 + 2 * (cells[0] + degree - 2) * cells[1],
            (cells[0] + degree - 2) * cells[1],
        )
        assert rank(curl.toarray()) == sizes[2]
        with pytest.raises(ValueError, match="third axis"):
            splines.divergence()
        return
    divergence = splines.divergence()
    assert abs(divergence @ curl).max() < 1e-15
    assert rank(divergence.toarray()) == sizes[3]
    # one loop around the third axis is not a gradient
    assert sizes[1] - rank(curl.toarray()) == rank(gradient.toarray()) + 1
    assert rank(curl.toarray()) == sizes[2] - sizes[3]


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("cells", [(3, 5), (2, 4, 3)])
def test_the_forms_are_tensor_forms_with_the_tensor_derivatives(cells, degree) -> None:
    """$E_{k+1} D_k$ is the tensor-product derivative of $E_k$."""
    splines = PolarSplines(cells, degree)
    radial = sparse.diags(
        [-1.0, 1.0], [0, 1], shape=(splines.shape[0] - 1, splines.shape[0])
    )
    turns = [
        sparse.csr_matrix(np.roll(np.eye(n), 1, axis=1) - np.eye(n))
        for n in splines.shape[1:]
    ]
    one = [sparse.identity(n) for n in splines.shape]
    less = sparse.identity(splines.shape[0] - 1)

    def product(*factors):
        out = factors[0]
        for factor in factors[1:]:
            out = sparse.kron(out, factor)
        return out

    extraction = [splines.extraction(k) for k in range(splines.ndim + 1)]
    if splines.ndim == 2:
        gradient = sparse.vstack([product(radial, one[1]), product(one[0], turns[0])])
        curl = sparse.hstack([-product(less, turns[0]), product(radial, one[1])])
        derivatives = [(gradient, splines.gradient()), (curl, splines.curl())]
    else:
        gradient = sparse.vstack(
            [
                product(radial, one[1], one[2]),
                product(one[0], turns[0], one[2]),
                product(one[0], one[1], turns[1]),
            ]
        )
        curl = sparse.bmat(
            [
                [
                    None,
                    -product(one[0], one[1], turns[1]),
                    product(one[0], turns[0], one[2]),
                ],
                [
                    product(less, one[1], turns[1]),
                    None,
                    -product(radial, one[1], one[2]),
                ],
                [
                    -product(less, turns[0], one[2]),
                    product(radial, one[1], one[2]),
                    None,
                ],
            ]
        )
        divergence = sparse.hstack(
            [
                product(radial, one[1], one[2]),
                product(less, turns[0], one[2]),
                product(less, one[1], turns[1]),
            ]
        )
        derivatives = [
            (gradient, splines.gradient()),
            (curl, splines.curl()),
            (divergence, splines.divergence()),
        ]
    for form, (tensor, polar) in enumerate(derivatives):
        difference = tensor @ extraction[form] - extraction[form + 1] @ polar
        assert abs(difference).max() < 1e-14


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_array_operations_are_the_matrices(name) -> None:
    splines = space(name, degree=2)
    rng = np.random.default_rng(3)
    potential, edges = (rng.normal(size=n) for n in splines.num_dofs[:2])
    close = {"rtol": 0.0, "atol": 1e-14}
    np.testing.assert_allclose(
        splines.gradient_values(potential), splines.gradient() @ potential, **close
    )
    tensor = splines.extend(potential)
    assert tensor.shape == splines.shape
    np.testing.assert_allclose(
        tensor.ravel(), splines.extraction(0) @ potential, **close
    )
    np.testing.assert_allclose(
        splines.restrict(tensor), splines.extraction(0).T @ tensor.ravel(), **close
    )
    field = splines.extend_edges(edges)
    parts = [field[:-1, ..., 0]] + [field[..., a] for a in range(1, splines.ndim)]
    assert not field[-1, ..., 0].any()
    np.testing.assert_allclose(
        np.concatenate([part.ravel() for part in parts]),
        splines.extraction(1) @ edges,
        **close,
    )


# The map --------------------------------------------------------------------------#
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_map_its_derivative_and_its_inverse(name, degree) -> None:
    splines = space(name, degree=degree)
    s, *angles = points(splines)
    s = np.clip(s, 0.05, None)
    if splines.ndim == 3 and not splines.toroidal:
        angles[1] = np.mod(angles[1], 2.0)
    logical = (s, *angles)
    physical = splines.physical_points(*logical)
    jacobian = splines.map.jacobian(logical)
    step = 1e-6
    for axis in range(splines.ndim):
        there, back = list(logical), list(logical)
        there[axis], back[axis] = there[axis] + step, back[axis] - step
        slope = (
            np.stack(splines.physical_points(*there))
            - np.stack(splines.physical_points(*back))
        ) / (2 * step)
        np.testing.assert_allclose(jacobian[:, axis], slope, atol=3e-8)
    determinant = splines.map.det(logical)
    assert (determinant > 0.0).all()
    np.testing.assert_allclose(
        determinant, np.linalg.det(np.moveaxis(jacobian, 2, 0)), rtol=1e-11
    )
    found = splines.logical_points(*physical)
    np.testing.assert_allclose(found[0], s, rtol=1e-12)
    np.testing.assert_allclose(np.cos(found[1]), np.cos(angles[0]), atol=1e-12)
    np.testing.assert_allclose(np.sin(found[1]), np.sin(angles[0]), atol=1e-12)
    assert (found[1] >= 0.0).all() and (found[1] < TURN).all()
    axis = splines.logical_points(
        *splines.physical_points(*(np.zeros(1) for _ in range(splines.ndim)))
    )
    assert abs(axis[0][0]) < 1e-15 and np.isfinite(axis[1][0])


POLAR_CUPY = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import Extruded, PolarSplineMap, PolarSplines, Torus

shape = {
    "minor_radius": 0.7,
    "elongation": 1.4,
    "triangularity": 0.3,
    "major_radius": 3.0,
}
for ndim, toroidal in ((2, False), (3, False), (3, True)):
    splines = PolarSplines((4, 8, 4)[:ndim], 3, toroidal=toroidal, **shape)
    if ndim == 2:
        assert type(splines.map) is PolarSplineMap
    elif toroidal:
        assert isinstance(splines.map, Torus)
        assert type(splines.map.inner) is PolarSplineMap
    else:
        assert isinstance(splines.map, Extruded)
        assert type(splines.map.inner) is PolarSplineMap
    rng = np.random.default_rng(2)
    logical = [rng.uniform(0.05, 0.95, 30), rng.uniform(-3.0, 9.0, 30)]
    if ndim == 3:
        logical.append(rng.uniform(0.0, 2.0, 30))
    physical = splines.physical_points(*logical)
    found = splines.logical_points(*physical)
    with kernel_testing.fake_cupy_session():
        import cupy as cp
        cl = tuple(cp.asarray(v) for v in logical)
        cp_physical = splines.physical_points(*cl)
        assert all(xp.is_gpu(v) for v in cp_physical)
        for got, want in zip(cp_physical, physical, strict=True):
            np.testing.assert_allclose(xp.to_numpy(got), want, rtol=0, atol=1e-12)
        cp_found = splines.logical_points(*(cp.asarray(v) for v in physical))
        assert all(xp.is_gpu(v) for v in cp_found)
        for got, want in zip(cp_found, found, strict=True):
            np.testing.assert_allclose(xp.to_numpy(got), want, rtol=0, atol=1e-11)
        cp_map = splines.map.physical(tuple(cp.asarray(v) for v in logical))
        assert all(xp.is_gpu(v) for v in cp_map)
        cp_back = splines.map.inverse(tuple(cp.asarray(v) for v in physical))
        assert all(xp.is_gpu(v) for v in cp_back)
print("POLAR_CUPY_OK")
"""


def test_the_map_and_spaces_are_cupy_aware() -> None:
    """The composed map and the spaces take CuPy arrays; the results are the host's."""
    from cunumpy import kernel_testing

    done = kernel_testing.run_in_fake_cupy_subprocess(POLAR_CUPY, timeout=300)
    assert "POLAR_CUPY_OK" in done.stdout, done.stderr[-3000:]


@pytest.mark.parametrize("degree", [2, 3])
def test_the_circle_is_a_curve_of_the_splines(degree) -> None:
    """x and y are in the space, exactly, and the wall nears the circle at order p + 1."""
    splines = PolarSplines((3, 7), degree)
    logical = points(splines)
    x, y = splines.physical_points(*logical)
    matrix = splines.evaluation(*logical)
    for target in (x, y):
        solution = lsqr(matrix, target, atol=1e-15, btol=1e-15, iter_lim=2000)[0]
        np.testing.assert_allclose(matrix @ solution, target, atol=1e-12)
    errors = []
    angles = np.linspace(0.0, TURN, 1001)
    for num in (8, 16):
        x, y = PolarSplineMap(num, degree).physical((np.ones(1001), angles))
        errors.append(np.abs(np.hypot(x, y) - 1.0).max())
    assert np.log2(errors[0] / errors[1]) > degree + 0.8
    nodes = PolarSplineMap(7, degree).physical((1.0, TURN * np.arange(7) / 7))
    np.testing.assert_allclose(nodes[0], np.cos(TURN * np.arange(7) / 7), atol=1e-14)


# Deposit and gather -----------------------------------------------------------------#
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_deposit_keeps_the_charge_and_is_the_transpose(name, degree) -> None:
    splines = space(name, degree=degree)
    logical = points(splines)
    rng = np.random.default_rng(5)
    charges = rng.normal(size=300)
    potential = rng.normal(size=splines.num_dofs[0])
    load = splines.deposit(*logical, charges=charges, logical=True)
    assert load.sum() == pytest.approx(charges.sum(), rel=1e-12)
    values = splines.evaluate(potential, *logical, logical=True)
    assert load @ potential == pytest.approx(charges @ values, rel=1e-12)
    matrix = splines.evaluation(*logical)
    np.testing.assert_allclose(load, matrix.T @ charges, atol=1e-12)
    np.testing.assert_allclose(values, matrix @ potential, atol=1e-13)
    physical = splines.physical_points(*logical)
    inside = logical[0] < 1.0  # on the wall the way back rounds
    np.testing.assert_allclose(
        splines.evaluate(potential, *physical)[inside], values[inside], atol=1e-10
    )


@pytest.mark.slow
@pytest.mark.parametrize(("degree", "order"), [(2, 2), (3, 3)])
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_gathered_gradient_converges(name, degree, order) -> None:
    """Order p for the gradient of a smooth function, also in the cells at the axis."""
    axial = 24 if name == "torus" else 8
    errors, central = [], []
    for fine in (1, 2):
        cells = (3 * fine, 8 * fine, axial * fine)
        splines = space(name, cells, degree)
        logical = points(splines)
        logical[0][4:60] *= 0.1
        physical = splines.physical_points(*logical)
        potential = fitted(splines, name)
        found = splines.gather_gradient(potential, *logical, logical=True)
        error = np.abs(found - smooth(name, physical)[1])
        errors.append(error.max())
        central.append(error[:, :60].max())
    assert np.log2(errors[0] / errors[1]) > order - 0.35
    assert np.log2(central[0] / central[1]) > order - 0.5
    assert errors[1] < 0.1


@pytest.mark.parametrize("name", list(SHAPES))
def test_the_field_is_the_slope_of_the_potential(name) -> None:
    """The gather against differences of the evaluated potential along the physical axes."""
    splines = space(name)
    logical = points(splines)
    logical[0] = np.clip(logical[0], 0.01, 0.98)
    potential = np.random.default_rng(1).normal(size=splines.num_dofs[0])
    physical = splines.physical_points(*logical)
    if name == "column":
        logical[2] = np.mod(logical[2], 2.0)
    found = splines.gather_gradient(potential, *physical)
    step = 1e-5
    for axis in range(splines.ndim):
        there, back = list(physical), list(physical)
        there[axis], back[axis] = there[axis] + step, back[axis] - step
        slope = (
            splines.evaluate(potential, *there) - splines.evaluate(potential, *back)
        ) / (2 * step)
        np.testing.assert_allclose(found[axis], slope, atol=2e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", list(SHAPES))
def test_the_field_at_the_axis_has_one_value(name, dtype) -> None:
    """At s = 0 and just beside it the field does not depend on the angle."""
    splines = space(name)
    rng = np.random.default_rng(2)
    edges = rng.normal(size=splines.num_dofs[1])
    angles = np.linspace(0.0, TURN, 33, dtype=dtype)
    third = [np.full(33, 0.4, dtype=dtype)] * (splines.ndim - 2)
    scale = np.abs(edges).max()
    fields = [
        splines.gather(edges, np.full(33, s, dtype=dtype), angles, *third, logical=True)
        for s in (0.0, 1e-30, 1e-6)
    ]
    epsilon = np.finfo(dtype).eps
    for field in fields:
        assert field.dtype == dtype
        assert np.ptp(field, axis=1).max() < scale * (4e-4 + 100 * epsilon)
        np.testing.assert_allclose(
            field, fields[0], atol=scale * (4e-4 + 100 * epsilon)
        )
    for field in fields[:2]:
        assert np.ptp(field, axis=1).max() < scale * 400 * epsilon


def test_markers_outside_or_not_finite_do_nothing() -> None:
    splines = space("section")
    s = np.array([0.5, 1.0 + 1e-9, -0.1, np.nan, 0.5, 0.5, 1e300, np.inf])
    angle = np.array([0.1, 0.1, 0.1, 0.1, np.nan, np.inf, 0.1, 0.1])
    load = splines.deposit(s, angle, charges=np.arange(1.0, 9.0), logical=True)
    assert load.sum() == pytest.approx(1.0, rel=1e-13)
    potential = np.arange(float(splines.num_dofs[0]))
    values = splines.evaluate(potential, s, angle, logical=True)
    field = splines.gather_gradient(potential, s, angle, logical=True)
    assert values[0] != 0.0 and field[:, 0].all()
    assert not values[1:].any() and not field[:, 1:].any()
    x, y = splines.physical_points(np.array([1.0001, 0.9999]), np.array([0.3, 0.3]))
    assert splines.deposit(x, y, charges=1.0).sum() == pytest.approx(1.0, rel=1e-13)


@pytest.mark.parametrize("name", list(SHAPES))
def test_a_marker_not_finite_in_any_coordinate_does_nothing(name) -> None:
    splines = space(name)
    potential = np.arange(1.0, splines.num_dofs[0] + 1.0)
    for logical in (True, False):
        for axis in range(splines.ndim):
            for bad in (np.nan, np.inf, -np.inf):
                given = [np.full(2, 0.4) for _ in range(splines.ndim)]
                if not logical:
                    given = [np.array(x) for x in splines.physical_points(*given)]
                given[axis][1] = bad
                with np.errstate(invalid="ignore", divide="ignore"):
                    load = splines.deposit(*given, charges=1.0, logical=logical)
                    field = splines.gather_gradient(potential, *given, logical=logical)
                assert load.sum() == pytest.approx(1.0, rel=1e-13)
                assert field[:, 0].any() and not field[:, 1].any()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset", [None, 1e3])
@pytest.mark.parametrize("name", list(SHAPES))
def test_a_physical_point_of_the_wall_is_inside(name, offset, dtype) -> None:
    """Also when its coordinates are rounded: in float32, and far from the origin."""
    ndim, shape = SHAPES[name]
    if offset is not None:
        shape = {**shape, "major_radius": offset}
    splines = PolarSplines((4, 8, 4)[:ndim], **shape)
    logical = points(splines, 5000)
    logical[0][:] = 1.0
    physical = [x.astype(dtype) for x in splines.physical_points(*logical)]
    load = splines.deposit(*physical, charges=1.0)
    assert load.sum() == pytest.approx(5000.0, rel=1e-13)
    # one coordinate of single precision is enough to round the point
    for axis in (0, 1):
        mixed = list(physical)
        mixed[axis] = mixed[axis].astype(np.float64)
        load = splines.deposit(*mixed, charges=1.0)
        assert load.sum() == pytest.approx(5000.0, rel=1e-13)


@pytest.mark.parametrize(("dtype", "beyond"), [(np.float64, 1e-12), (np.float32, 1e-4)])
@pytest.mark.parametrize("name", list(SHAPES))
def test_a_physical_point_beyond_the_wall_is_outside(name, dtype, beyond) -> None:
    splines = space(name)
    logical = points(splines, 2000)
    logical[0][:] = 1.0 + beyond
    physical = [x.astype(dtype) for x in splines.physical_points(*logical)]
    assert not splines.deposit(*physical, charges=1.0).any()


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("name", list(SHAPES))
def test_markers_on_the_seam_of_the_angles(name, degree) -> None:
    """At 0, a turn and beside them a marker is the same one, for every radius."""
    splines = space(name, degree=degree)
    potential = np.random.default_rng(6).normal(size=splines.num_dofs[0])
    turn = np.array([TURN, splines.length])[: splines.ndim - 1]
    for s in (0.0, 0.1, 0.6, 1.0):
        for axis in range(1, splines.ndim):
            size = turn[axis - 1]
            seam = np.array(
                [0.0, -5e-324, -1e-17, size, np.nextafter(size, 0.0), -size, 2 * size]
            )
            logical = [np.full(seam.size, v) for v in (s, 0.7, 0.3)[: splines.ndim]]
            logical[axis] = seam
            matrix = splines.evaluation(*(x[:1] for x in logical)).toarray()[0]
            for n in range(seam.size):
                load = splines.deposit(
                    *(x[n : n + 1] for x in logical), charges=2.0, logical=True
                )
                np.testing.assert_allclose(load, 2.0 * matrix, atol=1e-13)
            values = splines.evaluate(potential, *logical, logical=True)
            np.testing.assert_allclose(values, matrix @ potential, atol=1e-12)
            field = splines.gather_gradient(potential, *logical, logical=True)
            np.testing.assert_allclose(
                field, np.repeat(field[:, :1], seam.size, axis=1), atol=1e-11
            )


def test_the_angles_of_the_inverse_are_in_one_turn() -> None:
    splines = space("torus")
    beside = np.array([0.0, -1e-17, -1e-9, 1e-9, 3.0, -3.0, TURN])
    half = np.full(beside.size, 0.5)
    for logical in ((half, beside, half), (half, half, beside)):
        found = splines.logical_points(*splines.physical_points(*logical))
        for angle in found[1:]:
            assert (angle >= 0.0).all() and (angle < TURN).all()


def test_the_precision_of_the_results() -> None:
    """That of logical markers; physical ones are inverted, and answered, in float64."""
    splines = space("section")
    potential = np.arange(float(splines.num_dofs[0]))
    x = np.array([0.4, 0.5], dtype=np.float32)
    assert splines.evaluate(potential, x, x, logical=True).dtype == np.float32
    assert splines.gather_gradient(potential, x, x, logical=True).dtype == np.float32
    assert splines.evaluate(potential, x + 3, x).dtype == np.float64
    assert splines.gather_gradient(potential, x + 3, x).dtype == np.float64


def test_complex_numbers_are_refused() -> None:
    """Nothing here is complex: dropping the imaginary part would be a wrong answer."""
    splines = space("disc")
    x = np.array([0.1, 0.2])
    potential, edges = (np.ones(n, dtype=complex) for n in splines.num_dofs[:2])
    for call in (
        lambda: splines.deposit(x, x, charges=x + 1j),
        lambda: splines.deposit(x, x, charges=1j),
        lambda: splines.deposit(x + 1j, x, charges=1.0, logical=True),
        lambda: splines.deposit(x, x + 1j, charges=1.0),
        lambda: splines.evaluate(potential, x, x),
        lambda: splines.gather(edges, x, x),
        lambda: splines.gather_gradient(potential, x, x),
        lambda: splines.restrict(np.ones(splines.shape, dtype=complex)),
        lambda: splines.evaluation(x + 1j, x),
    ):
        with pytest.raises(TypeError, match="real"):
            call()


@pytest.mark.parametrize("name", list(SHAPES))
def test_complex_positions_are_refused(name) -> None:
    splines = space(name)
    for axis in range(splines.ndim):
        given = [np.array([0.1, 0.2])] * splines.ndim
        given[axis] = given[axis] + 1j
        for points_of in (splines.logical_points, splines.physical_points):
            with pytest.raises(TypeError, match="real"):
                points_of(*given)
        for name_of in ("inverse", "physical", "jacobian", "det"):
            with pytest.raises(TypeError, match="real"):
                getattr(splines.map, name_of)(tuple(given))


def test_the_markers_are_not_changed_and_may_be_none_or_one() -> None:
    splines = space("torus")
    potential = np.arange(float(splines.num_dofs[0]))
    given = [np.array([0.0, 2.0]), np.array([0.1, 0.2]), np.array([0.3, 0.4])]
    kept = [g.copy() for g in given]
    splines.gather_gradient(potential, *given, logical=True)
    splines.deposit(*given, charges=1.0, logical=True)
    assert all(np.array_equal(a, b) for a, b in zip(given, kept, strict=True))
    none = [np.empty(0)] * 3
    for logical in (True, False):
        assert not splines.deposit(*none, charges=np.empty(0), logical=logical).any()
        assert splines.evaluate(potential, *none, logical=logical).shape == (0,)
        assert splines.gather_gradient(potential, *none, logical=logical).shape == (
            3,
            0,
        )
    whole = points(splines, 5)
    many = splines.gather_gradient(potential, *whole, logical=True)
    for n in range(5):
        one = splines.gather_gradient(potential, *(p[n] for p in whole), logical=True)
        np.testing.assert_allclose(one[:, 0], many[:, n], rtol=1e-12, atol=1e-10)


def test_an_angle_many_turns_away_and_integers() -> None:
    splines = space("disc")
    potential = np.random.default_rng(0).normal(size=splines.num_dofs[0])
    here = splines.gather_gradient(potential, 0.5, 1.0, logical=True)
    there = splines.gather_gradient(potential, 0.5, 1.0 - 50 * TURN, logical=True)
    np.testing.assert_allclose(there, here, atol=1e-10)
    whole = splines.evaluate(potential, np.array([1]), np.array([2]), logical=True)
    np.testing.assert_allclose(
        whole, splines.evaluate(potential, 1.0, 2.0, logical=True), rtol=1e-14
    )


# The kernel -------------------------------------------------------------------------#
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", list(SHAPES))
def test_every_version_of_the_kernel_agrees_with_the_jacobian(
    name, dtype, degree
) -> None:
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    splines = space(name, degree=degree)
    count = 5000  # enough for the threads
    positions = np.stack(points(splines, count)).astype(dtype)
    positions[0] = np.clip(positions[0], 0.02, None)
    covectors = np.random.default_rng(4).normal(size=positions.shape).astype(dtype)
    disc = polar_disc(splines.map)
    shape = (
        disc.circle,
        disc.cell_size,
        degree,
        splines.minor_radius,
        splines.elongation,
        splines.triangularity,
        splines.major_radius,
        int(splines.toroidal),
    )
    inverse = splines.map.inverse_jacobian(tuple(positions.astype(float)))
    expected = np.einsum("aij,ai...j->ij", inverse, covectors[:, None])
    scale = np.abs(expected).max()
    tolerance = 1e-12 if dtype is np.float64 else 2e-5
    for version in ("numpy", "cpp", "cuda"):
        result = np.zeros_like(covectors)
        arguments = (positions, covectors, result, *shape)
        if version == "cuda":
            emulate_cuda_kernel(
                kernel.cuda_kernel.instantiate(Real=dtype), *arguments, n_threads=count
            )
        else:
            kernel.host_kernel.kernel.get(version)(*arguments)
        np.testing.assert_allclose(result, expected, atol=tolerance * scale)
        in_place = covectors.copy()
        if version != "cuda":
            kernel.host_kernel.kernel.get(version)(
                positions, in_place, in_place, *shape
            )
            assert np.array_equal(in_place, result)


def test_without_a_compiler_the_numpy_kernels_give_the_same() -> None:
    splines = space("torus")
    logical = points(splines)
    potential = np.random.default_rng(0).normal(size=splines.num_dofs[0])
    compiled = splines.gather_gradient(potential, *logical, logical=True)
    load = splines.deposit(*logical, charges=1.0, logical=True)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        plain = splines.gather_gradient(potential, *logical, logical=True)
        np.testing.assert_allclose(
            splines.deposit(*logical, charges=1.0, logical=True), load, atol=1e-12
        )
    np.testing.assert_allclose(plain, compiled, atol=1e-11)


# Refusals and ranks -------------------------------------------------------------------#
@pytest.mark.parametrize(
    ("cells", "degree", "shape", "message"),
    [
        ((4, 8), 1, {}, "degrees 2 and 3"),
        ((4, 8), 4, {}, "degrees 2 and 3"),
        ((4, 3), 3, {}, "at least 4 cells"),
        ((4,), 3, {}, "cells"),
        ((0, 8), 3, {}, "cells"),
        ((4, 8), 3, {"toroidal": True, "major_radius": 3.0}, "3 axes"),
        ((4, 8, 2), 3, {"toroidal": True}, "R = 0"),
        (
            (4, 8, 2),
            3,
            {"toroidal": True, "major_radius": 3.0, "length": 1.0},
            "length",
        ),
        ((4, 8), 3, {"length": 1.0}, "length"),
        ((4, 8, 2), 3, {"length": 0.0}, "length"),
        (
            (4, 8, 2),
            3,
            {"toroidal": True, "major_radius": 1.0, "minor_radius": 1.5},
            "R = 0",
        ),
        ((4, 8), 3, {"minor_radius": 0.0}, "positive"),
        ((4, 8), 3, {"triangularity": 1.0}, "triangularity"),
    ],
)
def test_what_the_splines_do_not_take(cells, degree, shape, message) -> None:
    with pytest.raises(ValueError, match=message):
        PolarSplines(cells, degree, **shape)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize(
    "parameter",
    ["minor_radius", "elongation", "triangularity", "major_radius", "length"],
)
def test_a_shape_that_is_not_finite_is_refused(parameter, value) -> None:
    with pytest.raises(ValueError, match="finite|positive"):
        PolarSplines((4, 8, 2), **{parameter: value})


def test_a_fraction_of_a_cell_is_refused() -> None:
    with pytest.raises(TypeError):
        PolarSplines((4.7, 8))


def test_arrays_of_the_wrong_size_are_refused() -> None:
    splines = space("disc")
    x = np.array([0.1, 0.2])
    with pytest.raises(ValueError, match="2 coordinates"):
        splines.deposit(x, charges=1.0)
    with pytest.raises(ValueError, match="one length"):
        splines.deposit(x, x[:1], charges=1.0)
    with pytest.raises(ValueError, match="charge"):
        splines.deposit(x, x, charges=np.ones(3))
    with pytest.raises(ValueError, match="0-forms"):
        splines.evaluate(np.ones(3), x, x)
    with pytest.raises(ValueError, match="1-forms"):
        splines.gather(np.ones(3), x, x)
    with pytest.raises(ValueError, match="tensor grid"):
        splines.restrict(np.ones(3))
    with pytest.raises(ValueError, match="forms are"):
        splines.extraction(3)


@pytest.mark.parametrize("ranks", [2, 4])
def test_ranks_give_the_deposit_of_one(ranks) -> None:
    if shutil.which("mpirun") is None or pytest.importorskip("mpi4py") is None:
        pytest.skip("needs MPI")
    job = Path(__file__).with_name("_mpi_polar_job.py")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    done = subprocess.run(
        ["mpirun", "--oversubscribe", "-n", str(ranks), sys.executable, str(job)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=False,
    )
    assert "MPI_JOB_OK" in done.stdout, done.stdout + done.stderr
