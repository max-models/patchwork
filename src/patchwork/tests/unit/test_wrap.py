"""`AMRHierarchy.wrap`: into ``[lower, upper)`` in the type of the points, as `locate` does."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import AMRHierarchy

TYPES = pytest.mark.parametrize("dtype", [np.float32, np.float64])


@TYPES
@pytest.mark.parametrize(
    ("lower", "upper"), [(0.0, 1.0), (0.3, 1.0), (0.7, 1.3), (-2.0, 1.0)]
)
def test_wrapped_points_are_inside_and_in_the_patch_located(lower, upper, dtype):
    """Rounding errors around both faces, many periods out: same patch before and after."""
    mesh = AMRHierarchy(
        (8,), bounds=[(lower, upper)], periodic=[True], base_boxes=[[[0, 4]], [[4, 8]]]
    )
    length = upper - lower
    near = np.array([0.0, 1e-30, 1e-17, 1e-9, 1e-7, 0.25])
    offsets = np.concatenate([-near, near])
    faces = np.concatenate([np.arange(-6, 7), [1000, -1000]])
    x = (lower + length * (faces[:, None] + offsets)).ravel().astype(dtype)
    x = np.concatenate(
        [x, np.nextafter(x, dtype(np.inf)), np.nextafter(x, dtype(-9e9))]
    )
    x = np.concatenate([x, np.array([-1e-17, -1e-9, -1e-45], dtype=dtype)])
    points = x[None].copy()
    mesh.wrap(points)
    assert points.dtype == dtype
    exact = points[0].astype(float)
    assert ((exact >= lower) & (exact < upper)).all()
    np.testing.assert_array_equal(mesh.locate(points[0]), mesh.locate(x))
    np.testing.assert_array_equal(mesh.wrapped(x[None]), points)
    kept = (x.astype(float) >= lower) & (x.astype(float) < upper)
    np.testing.assert_array_equal(points[0, kept], x[kept])


@TYPES
def test_a_position_that_is_not_finite_stays_outside(dtype):
    mesh = AMRHierarchy((8,), bounds=[(0.0, 1.0)], periodic=[True])
    points = np.array([[np.nan, np.inf, -np.inf, 0.5]], dtype=dtype)
    with np.errstate(invalid="ignore"):
        mesh.wrap(points)
    np.testing.assert_array_equal(np.isnan(points[0]), [True, True, True, False])


def test_integer_points_are_wrapped_as_float64():
    mesh = AMRHierarchy((8,), bounds=[(0.0, 4.0)], periodic=[True])
    wrapped = mesh.wrapped(np.array([[-1, 2, 9]]))
    np.testing.assert_array_equal(wrapped, [[3.0, 2.0, 1.0]])
    assert wrapped.dtype == np.float64
