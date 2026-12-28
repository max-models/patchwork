"""The compiled deposits and gathers when OpenMP gives fewer threads than asked for.

``OMP_THREAD_LIMIT`` below ``OMP_NUM_THREADS`` makes every team smaller than
``omp_get_max_threads()``. The variables are read when OpenMP loads, so each case runs in a
process of its own.
"""

from __future__ import annotations

import importlib
import os
import shutil
import sys

import numpy as np
import pytest
from threadpoolctl import threadpool_info

from patchwork.kernels.catalog import KERNEL_NAMES
from patchwork.tests.kernels import (
    test_cpp_kernels,
    test_gather_patches,
    test_scatter_linear_1d_cpp,
    test_scatter_patches,
    test_scatter_rows,
    test_scatter_rows_2d,
)
from patchwork.tests.kernels._serial import run_serial_python

#: The deposits and gathers outside the catalog.
OTHERS = (
    "scatter_rows_2d",
    "scatter_rows_3d",
    "deposit_nodes",
    "deposit_nodes_1d",
    "deposit_nodes_3d",
)
PERIODIC = (0, 1, 0)


def _patches_case(name, ndim, count):
    """The only marker on another rank's cell is in the last share of the markers."""
    tests = test_scatter_patches if "scatter" in name else test_gather_patches
    case = tests._case(ndim)
    points, values = tests._markers(case, n=count)
    cell = np.floor(points[0] / case["spacing"][0])
    points[0, (cell >= 2) & (cell < 4)] = 0.7 * case["spacing"][0]
    points[:, -1] = 2.5 * case["spacing"][: len(points)]
    values[-1] = 1.0
    if "scatter" in name:
        return [*tests._args(case, points, values)]
    field = np.random.default_rng(2).normal(size=case["field"].size)
    args = [*tests._gather_args(case, points, field)]
    args[-2] = np.full(count, 7.0)  # a marker without a cell gets 0
    return args


def _case(name, count):
    """The arguments of the kernel, with ``count`` markers."""
    tests = test_cpp_kernels
    if "_line_" in name:
        return tests._line_cases(True, np.float64, count)[name]
    if name == "scatter_linear_1d":
        x, values, num, tail = test_scatter_linear_1d_cpp._case(count, 1)
        return [x, values, np.full(num, 0.5), *tail]
    if name.startswith("scatter_rows"):
        rows = test_scatter_rows_2d if name.endswith("2d") else test_scatter_rows
        points, values, tail = rows._case(PERIODIC[: len(rows.SHAPE)], n=count)
        return [*points, values, np.full(int(np.prod(rows.SHAPE)), 0.5), *tail]
    ndim = 2 if name == "deposit_nodes" else int(name[-2])
    if name.startswith("deposit_nodes"):
        return tests._nodes_case(ndim, PERIODIC, count)
    if "_patches_" in name:
        return _patches_case(name, ndim, count)
    degree = 2 if "_spline_" in name else None
    if name.startswith("deposit_paths"):
        return tests._path_case(ndim, PERIODIC, np.float64, count, degree)
    form = 1 if "_forms_" in name else "edges" if "_edges_" in name else None
    components = 1 if form == 1 and ndim == 1 else ndim if form else 2
    return tests._marker_case(
        name, ndim, PERIODIC, np.float64, count, components, degree, form
    )


def _run(host, version, args):
    args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    host.get(version)(*args)
    return args


def _run_strided(host, args, changed):
    """The dispatched kernel, with the arrays it writes one column of a wider storage."""
    args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    storages = [np.stack([args[i], np.full_like(args[i], 7)], axis=-1) for i in changed]
    for index, storage in zip(changed, storages, strict=True):
        args[index] = storage[..., 0]
    host(*args)
    assert all((storage[..., 1] == 7).all() for storage in storages)
    return args


def _differences(expected, found):
    """The indices of the arrays that differ by more than round-off."""
    wrong = []
    for index, (a, b) in enumerate(zip(expected, found, strict=True)):
        if isinstance(a, np.ndarray):
            scale = max(1.0, float(np.nanmax(np.abs(a), initial=0.0)))
            if not np.allclose(b, a, rtol=0, atol=1e-11 * scale, equal_nan=True):
                wrong.append(index)
    return wrong


def check(count, asked):
    """Compare every compiled version with the NumPy one, with ``asked`` threads asked for."""
    failed = {}
    for name in (*KERNEL_NAMES, *OTHERS):
        folder = importlib.import_module(f"patchwork.kernels.{name}")
        host = folder.kernel.host_kernel.kernel
        args = _case(name, count)
        expected = _run(host, "numpy", args)
        found = {}
        for version in host.compiled_names:
            assert host.available(version), (name, version, host.errors)
            found[version] = _run(host, version, args)
        changed = _differences(args, expected)
        assert changed, f"{name} writes nothing"
        found["strided"] = _run_strided(host, args, changed)
        for version, result in found.items():
            if wrong := _differences(expected, result):
                failed[f"{name} {version}"] = wrong
    teams = {
        library["num_threads"]
        for library in threadpool_info()
        if library["user_api"] == "openmp"
    }
    assert teams == {asked}, "OpenMP did not take OMP_NUM_THREADS"
    assert not failed, f"other than NumPy (kernel and version: arguments): {failed}"


@pytest.mark.slow
@pytest.mark.parametrize(
    ("asked", "given", "count"),
    [
        (4, 2, 30000),
        (4, 1, 30000),
        # shares of 67 markers: the last one is short and the one after it empty
        (300, 2, 20000),
    ],
)
def test_a_small_team_takes_every_marker(asked, given, count):
    if sys.platform == "emscripten":
        pytest.skip("no processes in Pyodide")
    for variable, default in (("CXX", "c++"), ("CC", "cc")):
        if shutil.which(os.environ.get(variable, default).split()[0]) is None:
            pytest.skip(f"no {default} here")
    result = run_serial_python(
        "from patchwork.tests.kernels.test_small_team import check\n"
        f"check({count}, {asked})",
        env={"OMP_NUM_THREADS": str(asked), "OMP_THREAD_LIMIT": str(given)},
    )
    assert result.returncode == 0, result.stderr
