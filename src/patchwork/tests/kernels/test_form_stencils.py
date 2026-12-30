"""The C++ form kernels against NumPy on markers inside the grid and at bounded walls.

A component of a 1- or 2-form is staggered along some axes and not others, so a marker
shares the nodes of one axis among the components and drops the edges past a wall: the two
stencil paths of the C++ `gather_forms_spline_*` and `scatter_forms_spline_*`.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from patchwork import BlockGrid


def _call(name, version, arguments):
    """Run one version of a kernel on copies of its arguments and return it."""
    folder = importlib.import_module(f"patchwork.kernels.{name}")
    host = folder.kernel.host_kernel.kernel
    assert host.available(version), host.errors
    copies = [a.copy() if isinstance(a, np.ndarray) else a for a in arguments]
    host.get(version)(*copies)
    return copies


def _case(ndim, form, degree, periodic, dtype):
    rng = np.random.default_rng(degree + form)
    num = (9, 8, 7)[:ndim]
    size = np.array((0.5, 0.4, 0.3)[:ndim])
    grid = BlockGrid.from_geometry(np.zeros(ndim), size, num, periodic)
    components = ndim if form < ndim else 1
    upper = size * (np.array(num) - 1)
    # most markers inside, the rest on and around the walls, where edges are dropped
    count = 200
    points = rng.uniform(0.0, 1.0, (ndim, count)) * upper[:, None]
    points[:, : count // 4] = rng.uniform(-0.2, 0.0, (ndim, count // 4)) * size[:, None]
    points[:, count // 4 : count // 2] = (
        upper[:, None] + rng.uniform(0.0, 0.2, (ndim, count // 4)) * size[:, None]
    )
    points = np.ascontiguousarray(points.astype(dtype))
    values = rng.normal(size=(components, count)).astype(dtype)
    values[:, ::11] = 0.0
    field = rng.normal(size=(*num, components))
    return grid, points, values, field


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("periodic", [0, 1])
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize(("ndim", "form"), [(2, 1), (3, 1), (3, 2)])
def test_compiled_forms_match_numpy_inside_and_at_walls(
    dtype, periodic, degree, ndim, form
):
    grid, points, values, field = _case(ndim, form, degree, (periodic,) * ndim, dtype)
    tolerance = 1e-12 if dtype == np.float64 else 2e-5
    for prefix in ("scatter", "gather"):
        name = f"{prefix}_forms_spline_{ndim}d"
        if prefix == "scatter":
            arguments = [points, values, np.zeros_like(field)]
        else:
            arguments = [points, field, np.zeros_like(values)]
        arguments += [*grid.geometry, degree, form]
        expected = _call(name, "numpy", arguments)[2]
        found = _call(name, "cpp", arguments)[2]
        scale = max(1.0, float(np.max(np.abs(expected))))
        np.testing.assert_allclose(
            found, expected, rtol=0, atol=tolerance * scale, err_msg=name
        )


def test_scatter_forms_skip_zero_markers_with_non_finite_positions():
    grid, points, values, field = _case(3, 2, 3, (0, 0, 0), np.float64)
    values[:, 3] = 0.0
    points[0, 3] = np.nan
    points[1, 3] = np.inf
    arguments = [points, values, np.zeros_like(field), *grid.geometry, 3, 2]
    deposit = _call("scatter_forms_spline_3d", "cpp", arguments)[2]
    kept = np.ones(points.shape[1], bool)
    kept[3] = False
    clean = [
        np.ascontiguousarray(points[:, kept]),
        np.ascontiguousarray(values[:, kept]),
        np.zeros_like(field),
        *grid.geometry,
        3,
        2,
    ]
    reference = _call("scatter_forms_spline_3d", "numpy", clean)[2]
    np.testing.assert_allclose(deposit, reference, rtol=0, atol=1e-13)
