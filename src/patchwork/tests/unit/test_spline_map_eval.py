"""The compiled cubic tensor-product spline kernel of the flux-surface map."""

from __future__ import annotations

import shutil

import cunumpy as xp
import numpy as np
import pytest
import scipy

from patchwork import FluxSurfaceMap
from patchwork.kernels.spline_map_eval.spline_map_eval_numpy import spline_map_eval

TURN = 2.0 * np.pi
MAJOR, KAPPA = 3.0, 1.7
EDGE = 0.5 * KAPPA * ((MAJOR + 1.0) ** 2 - MAJOR**2)


def surface(s, angle):
    """The point of the surface with the normalised flux ``s**2``."""
    c = EDGE * np.asarray(s)
    radius = np.sqrt(MAJOR**2 + 2.0 * c * np.cos(angle) / KAPPA)
    return radius, c * np.sin(angle) / radius


def mapping(num_s: int = 33, num_angle: int = 64, nonuniform: bool = False):
    """The Solov'ev map, with an optional nonuniform table of labels."""
    labels = (
        0.1 + 0.9 * np.linspace(0.0, 1.0, num_s) ** 1.3
        if nonuniform
        else np.linspace(0.1, 1.0, num_s)
    )
    angles = TURN * np.arange(num_angle) / num_angle
    radius, height = surface(labels[:, None], angles)
    return FluxSurfaceMap(labels, radius, height)


def points(count: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Points in the table, on its end labels and angles, and wrapped by whole turns."""
    rng = np.random.default_rng(7)
    s = np.concatenate(
        [
            rng.uniform(0.1, 1.0, count),
            np.array([0.1, 1.0, 0.1, 1.0]),
        ]
    )
    angle = np.concatenate(
        [
            rng.uniform(-3.0 * TURN, 3.0 * TURN, count),
            np.array([0.0, TURN, -TURN, 0.5]),
        ]
    )
    return s, angle


def scipy_reference(table: FluxSurfaceMap):
    """The `NdBSpline` the map used to evaluate directly."""
    labels = table.labels
    num_angle = table.radius.shape[1]
    points = np.stack([table.radius, table.height], axis=-1)
    angles = TURN * np.arange(num_angle + 1) / num_angle
    closed = np.concatenate([points, points[:, :1]], axis=1)
    around = scipy.interpolate.make_interp_spline(
        angles, closed, k=3, axis=1, bc_type="periodic"
    )
    along = scipy.interpolate.make_interp_spline(
        labels, np.moveaxis(around.c, 0, 1), k=3, axis=0
    )
    return scipy.interpolate.NdBSpline((along.t, around.t), along.c, k=3)


def kernel_arguments(table: FluxSurfaceMap) -> tuple:
    """The arrays and scalars shared by the kernel calls."""
    return (
        table._coefficients,
        table._x_spans,
        table._lookup,
        table._num_basis[0],
        table._num_basis[1],
        table._nspans,
        table._bins,
        1,
        table._lower_x,
        table._upper_x,
        table._inverse_bin,
        table._angle_inverse_h,
        TURN,
        table._inverse_period,
        float(table.center[0]),
        float(table.center[1]),
    )


def evaluate(table: FluxSurfaceMap, s, angle):
    """F and DF of the map, as ``values (2, N)`` and ``jacobian (4, N)``."""
    arguments = kernel_arguments(table)
    positions = np.stack([np.asarray(s).ravel(), np.asarray(angle).ravel()])
    values = np.empty((2, positions.shape[1]))
    jacobian = np.empty((4, positions.shape[1]))
    spline_map_eval(
        *arguments[:3],
        positions,
        values,
        jacobian,
        *arguments[3:],
    )
    return values, jacobian


@pytest.mark.parametrize(
    ("num_s", "num_angle", "nonuniform"),
    [(33, 64, False), (9, 12, True), (4, 4, False)],
)
def test_the_numpy_kernel_matches_the_scipy_spline(num_s, num_angle, nonuniform):
    """F, DF and det of the NumPy kernel against the spline's own evaluation."""
    table = mapping(num_s, num_angle, nonuniform)
    reference = scipy_reference(table)
    s, angle = points()
    coordinates = np.stack([s, np.mod(angle, TURN)], axis=-1)
    values, jacobian = evaluate(table, s, angle)
    np.testing.assert_allclose(
        values, np.moveaxis(reference(coordinates), -1, 0), rtol=1e-12, atol=1e-12
    )
    for order, column in (((1, 0), 0), ((0, 1), 1)):
        expected = np.moveaxis(reference(coordinates, nu=order), -1, 0)
        found = np.stack([jacobian[2 * row + column] for row in range(2)])
        np.testing.assert_allclose(found, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs g++")
@pytest.mark.parametrize("nonuniform", [False, True])
def test_the_cpp_kernel_agrees_with_numpy_and_the_map(nonuniform) -> None:
    """The C++ kernel through the map, including scalars, broadcasting and empty input."""
    table = mapping(nonuniform=nonuniform)
    s, angle = points()
    squeezes = np.concatenate([s[:40], [0.1, 1.0]])
    squeezed_angle = np.concatenate([angle[:40], [0.0, TURN]])
    with xp.kernels.use_host_kernel_implementation("numpy"):
        expected = (
            table.physical((squeezes, squeezed_angle))
            + (table.jacobian((squeezes, squeezed_angle)),)
            + (table.det((squeezes, squeezed_angle)),)
        )
    with xp.kernels.use_host_kernel_implementation("cpp"):
        found = (
            table.physical((squeezes, squeezed_angle))
            + (table.jacobian((squeezes, squeezed_angle)),)
            + (table.det((squeezes, squeezed_angle)),)
        )
    for one, two in zip(found, expected, strict=True):
        np.testing.assert_allclose(one, two, rtol=1e-12, atol=1e-12)
    alone = table.physical((0.7, 1.1))
    assert all(np.shape(value) == () for value in alone)
    grid = table.physical((np.array([0.2, 0.8]), 1.1))
    assert all(np.shape(value) == (2,) for value in grid)
    alone_points = np.stack(
        [np.stack(table.physical((value, 1.1))) for value in (0.2, 0.8)], axis=1
    )
    np.testing.assert_allclose(alone_points, np.stack(grid), rtol=0.0, atol=1e-15)
    empty = table.jacobian((np.zeros(0), np.zeros(0)))
    assert empty.shape == (2, 2, 0)
    broken = table.physical(
        (
            np.array([np.nan, np.inf, 0.5]),
            np.array([0.5, np.nan, -np.inf]),
        )
    )
    assert all(np.isnan(item).all() for item in broken)


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs g++")
def test_the_cuda_kernel_agrees_with_numpy_when_emulated() -> None:
    """The CUDA version's arithmetic, run on the CPU one point per thread."""
    from cunumpy import kernel_testing

    from patchwork.kernels.spline_map_eval import kernel

    if kernel_testing.emulation_compiler() is None:
        pytest.skip("needs a C++ compiler")
    table = mapping()
    s, angle = points(80)
    positions = np.stack([s, angle])
    count = positions.shape[1]
    arguments = kernel_arguments(table)
    expected_values = np.empty((2, count))
    expected_jacobian = np.empty((4, count))
    spline_map_eval(
        *arguments[:3],
        positions,
        expected_values,
        expected_jacobian,
        *arguments[3:],
    )
    values = np.empty((2, count))
    jacobian = np.empty((4, count))
    kernel_testing.emulate_cuda_kernel(
        kernel.cuda_kernel,
        *arguments[:3],
        positions,
        values,
        jacobian,
        *arguments[3:],
        n_threads=count,
    )
    np.testing.assert_allclose(values, expected_values, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jacobian, expected_jacobian, rtol=1e-12, atol=1e-12)


DEVICE_JOB = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import FluxSurfaceMap

TURN = 2.0 * np.pi
MAJOR, KAPPA = 3.0, 1.7
EDGE = 0.5 * KAPPA * ((MAJOR + 1.0) ** 2 - MAJOR**2)


def surface(s, angle):
    c = EDGE * np.asarray(s)
    radius = np.sqrt(MAJOR**2 + 2.0 * c * np.cos(angle) / KAPPA)
    return radius, c * np.sin(angle) / radius


labels = np.linspace(0.1, 1.0, 33)
angles = TURN * np.arange(64) / 64
radius, height = surface(labels[:, None], angles)
table = FluxSurfaceMap(labels, radius, height)
rng = np.random.default_rng(8)
s = rng.uniform(0.1, 1.0, 300)
angle = rng.uniform(-TURN, 2.0 * TURN, 300)
host_x = np.stack(table.physical((s, angle)))
host_jac = table.jacobian((s, angle))
host_det = table.det((s, angle))
with (
    kernel_testing.fake_cupy_session(),
    xp.kernels.use_device_kernel_implementation("cuda"),
):
    import cupy as cp
    cs, ca = cp.asarray(s), cp.asarray(angle)
    x = table.physical((cs, ca))
    jac = table.jacobian((cs, ca))
    det = table.det((cs, ca))
    for value in (*x, jac, det):
        assert xp.is_gpu(value), type(value)
    np.testing.assert_allclose(xp.to_numpy(np.stack(x)), host_x, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(jac), host_jac, atol=1e-12)
    np.testing.assert_allclose(xp.to_numpy(det), host_det, atol=1e-12)
print("SPLINE_DEVICE_OK")
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs g++")
def test_the_map_runs_on_the_fake_cupy() -> None:
    from cunumpy import kernel_testing

    done = kernel_testing.run_in_fake_cupy_subprocess(DEVICE_JOB, timeout=300)
    assert "SPLINE_DEVICE_OK" in done.stdout
