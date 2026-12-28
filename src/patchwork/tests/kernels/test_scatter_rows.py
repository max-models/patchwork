"""scatter_rows_3d (C++ and NumPy) against scatter_linear_3d, and LINEAR's choice of it."""

from __future__ import annotations

import os
import shutil
import sys
import textwrap

import numpy as np
import pytest

from patchwork import LINEAR, BlockGrid
from patchwork.kernels.catalog import KERNELS
from patchwork.kernels.scatter_rows_3d import kernel as scatter_rows_3d
from patchwork.tests.kernels._serial import run_serial_python

SHAPE = (7, 6, 5)


def _case(periodic, n=30000, seed=0):
    rng = np.random.default_rng(seed)
    lower, spacing = np.array([0.0, -1.0, 2.0]), np.array([0.25, 0.5, 0.1])
    cells = np.array(SHAPE) - 1 + np.array(periodic)
    upper = lower + spacing * cells
    # inside, outside, more than a period away, and on the upper faces
    positions = rng.uniform(lower - 2.0 * spacing * cells, upper + 0.3, (n, 3)).T.copy()
    positions[:, : n // 2] = rng.uniform(lower, upper, (n // 2, 3)).T
    positions[:, :10] = upper[:, None]
    values = rng.normal(size=n)
    values[::7] = 0.0
    positions[:, 7] = np.nan  # a zero value deposits nothing, whatever its position
    geometry = (*lower, *spacing, *SHAPE, *(int(p) for p in periodic))
    return positions, values, geometry


def _cpp():
    """The C++ version, or skip the test without a compiler (a failed build is a failure)."""
    if shutil.which(os.environ.get("CXX", "c++").split()[0]) is None:
        pytest.skip("no C++ compiler here")
    return scatter_rows_3d.host_kernel.kernel.get("cpp")


def _version(name):
    return _cpp() if name == "cpp" else scatter_rows_3d.host_kernel.kernel.get(name)


versions = pytest.mark.parametrize("implementation", ["cpp", "numpy"])


def _reference(positions, values, geometry):
    field = np.full((int(np.prod(SHAPE)), 1), 0.5)
    KERNELS["scatter_linear_3d"](positions, values.reshape(1, -1), field, *geometry)
    return field[:, 0]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("implementation", ["cpp", "numpy"])
@pytest.mark.parametrize("periodic", [(0, 0, 0), (0, 1, 1), (1, 1, 1)])
def test_every_version_matches_scatter_linear_3d(implementation, periodic, dtype):
    # float32 markers: the arithmetic is float64, so the reference is the float64
    # deposit of the same (rounded) positions and values
    deposit = _version(implementation)
    positions, values, geometry = _case(periodic)
    geometry = tuple(np.array(g).item() for g in geometry)
    positions, values = positions.astype(dtype), values.astype(dtype)
    expected = _reference(positions.astype(float), values.astype(float), geometry)
    field = np.full(int(np.prod(SHAPE)), 0.5)
    deposit(*positions, values, field, *geometry)
    np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)


def test_linear_gives_float32_markers_to_the_rows_kernel_as_they_are(monkeypatch):
    import patchwork.fields.weighting as weighting

    _cpp()
    grid = BlockGrid.from_geometry((0.0, -1.0, 2.0), (0.25, 0.5, 0.1), SHAPE, (0, 1, 1))
    positions, values, _ = _case((0, 1, 1))
    positions, values = positions.astype(np.float32), values.astype(np.float32)
    seen = []
    kernel = weighting.scatter_rows_3d

    def spy(*args):
        seen.append(args[0].dtype)
        kernel(*args)

    spy.selected = kernel.selected
    monkeypatch.setattr(weighting, "scatter_rows_3d", spy)
    field = np.zeros((*SHAPE, 1))
    LINEAR.scatter_block(positions, values, field, grid)
    assert seen == [np.float32]
    expected = _reference(positions.astype(float), values.astype(float), grid.geometry)
    np.testing.assert_allclose(
        field.reshape(-1), expected - 0.5, rtol=1e-12, atol=1e-12
    )


def test_linear_takes_the_rows_kernel_and_agrees():
    grid = BlockGrid.from_geometry((0.0, -1.0, 2.0), (0.25, 0.5, 0.1), SHAPE, (0, 1, 1))
    positions, values, _ = _case((0, 1, 1))
    storage = np.zeros((3, positions.shape[1] + 50))
    storage[:, : positions.shape[1]] = positions  # strided rows, as a marker store's
    field = np.zeros((*SHAPE, 1))
    LINEAR.scatter_block(storage[:, : positions.shape[1]], values, field, grid)
    expected = _reference(positions, values, grid.geometry)
    np.testing.assert_allclose(
        field.reshape(-1), expected - 0.5, rtol=1e-12, atol=1e-12
    )


def _sorted_case(periodic, n=60000, seed=1):
    """Markers sorted by cell, many to a cell: long runs, and some out of order."""
    positions, values, geometry = _case(periodic, n=n, seed=seed)
    lower, spacing = np.array(geometry[:3]), np.array(geometry[3:6])
    cells = np.array(SHAPE) - 1 + np.array(periodic)
    rel = (positions.T - lower) / spacing
    # the kernel's cells: wrapped on a periodic axis, clamped on the others
    rel = np.where(np.array(periodic, bool), rel % cells, np.clip(rel, 0, cells - 1))
    cell = np.floor(rel)
    key = (cell[:, 0] * SHAPE[1] + cell[:, 1]) * SHAPE[2] + cell[:, 2]
    order = np.argsort(np.nan_to_num(key, nan=-1.0), kind="stable")
    order[n // 2 : n // 2 + 3000] = order[n // 2 : n // 2 + 3000][::-1]
    return positions[:, order].copy(), values[order].copy(), geometry


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("periodic", [(0, 0, 0), (0, 1, 1), (1, 1, 1)])
def test_the_cpp_version_on_markers_sorted_by_cell(periodic, threads, dtype):
    _cpp()
    # the runs of one cell are summed before they reach the grid; a block of short
    # runs goes through the scalar version; zero values (NaN positions among them)
    # inside the runs
    code = textwrap.dedent(
        f"""
        import numpy as np
        from patchwork.tests.kernels.test_scatter_rows import _sorted_case, _reference
        from patchwork.kernels.scatter_rows_3d import kernel
        positions, values, geometry = _sorted_case({periodic!r})
        positions, values = positions.astype("{dtype}"), values.astype("{dtype}")
        expected = _reference(positions.astype(float), values.astype(float), geometry)
        field = np.full(expected.shape, 0.5)
        kernel.host_kernel.kernel.get("cpp")(*positions, values, field, *geometry)
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": str(threads)})
    assert result.returncode == 0, result.stderr


def test_the_cpp_version_on_several_threads():
    _cpp()
    code = textwrap.dedent(
        """
        import numpy as np
        from patchwork.tests.kernels.test_scatter_rows import _case, _reference
        from patchwork.kernels.scatter_rows_3d import kernel
        positions, values, geometry = _case((0, 1, 1), n=60000)
        expected = _reference(positions, values, geometry)
        field = np.full(expected.shape, 0.5)
        kernel.host_kernel.kernel.get("cpp")(*positions, values, field, *geometry)
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "3"})
    assert result.returncode == 0, result.stderr


def test_the_threaded_deposits_skip_nan_positions_of_zero_values():
    # the band scan of the threaded scatter_linear_2d/3d read every position: a NaN one
    # gave an undefined plane, a garbage band and NaN nodes (or a crash)
    code = textwrap.dedent(
        """
        import numpy as np
        from patchwork.kernels.catalog import KERNELS
        rng = np.random.default_rng(0)
        n = 40000
        for ndim, shape in ((2, (7, 6)), (3, (7, 6, 5))):
            positions = rng.uniform(-3.0, 9.0, (ndim, n))
            values = rng.normal(size=(1, n))
            positions[:, 5] = np.nan
            values[:, 5] = 0.0
            # the 2D kernel takes the grid (nx, ny, ncomp), the 3D one its rows
            field = np.zeros((*shape, 1) if ndim == 2 else (int(np.prod(shape)), 1))
            geometry = (*([0.0] * ndim), *([1.0] * ndim), *shape, *([1] * ndim))
            KERNELS[f"scatter_linear_{ndim}d"](positions, values, field, *geometry)
            assert np.isfinite(field).all()
            np.testing.assert_allclose(field.sum(), values.sum(), rtol=1e-12)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "3"})
    assert result.returncode == 0, result.stderr


def test_the_cpp_version_is_chosen_when_it_builds():
    _cpp()
    assert scatter_rows_3d.selected() == "cpp"
    assert not {"c", "pyccel"} & set(scatter_rows_3d.host_kernel.kernel.errors)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [0, 1, 3, 255, 256, 257, 1026])
def test_the_cpp_version_matches_numpy_around_a_block(n, dtype):
    """No marker, and counts around the blocks of 256 and the groups of four."""
    positions, values, geometry = _sorted_case((0, 1, 1), n=max(n, 20))
    positions, values = positions[:, :n].astype(dtype), values[:n].astype(dtype)
    fields = []
    for name in ("cpp", "numpy"):
        fields.append(np.full(int(np.prod(SHAPE)), 0.5))
        _version(name)(*positions, values, fields[-1], *geometry)
    np.testing.assert_allclose(*fields, rtol=1e-12, atol=1e-12)
    assert (fields[0] != 0.5).any() == bool(values.any())


UNIT = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)


@versions
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_positions_far_outside(implementation, dtype, axis):
    """On the face of a bounded axis, somewhere on a periodic one: no charge is lost."""
    deposit = _version(implementation)
    # beyond an int32, beyond an int64 and infinite
    far = [-np.inf, -1e20, -3e9, 3e9, 1e20, np.inf]
    for index, x in enumerate(far):
        rows = np.full((3, 1), 1.0, dtype)
        rows[axis] = x
        field = np.zeros(4**3)
        deposit(*rows, np.ones(1, dtype), field, *UNIT, 4, 4, 4, 0, 0, 0)
        node = [1, 1, 1]
        node[axis] = 0 if index < 3 else 3
        expected = np.zeros((4, 4, 4))
        expected[tuple(node)] = 1.0
        np.testing.assert_array_equal(field.reshape(4, 4, 4), expected)
        if np.isinf(x):
            continue
        field = np.zeros(4**3)
        deposit(*rows, np.ones(1, dtype), field, *UNIT, 4, 4, 4, 1, 1, 1)
        assert field.min() >= 0.0
        np.testing.assert_allclose(field.sum(), 1.0, rtol=1e-14)


@versions
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize(("bad", "periodic"), [(np.nan, 0), (np.nan, 1), (np.inf, 1)])
def test_a_marker_at_no_position_gives_nan(implementation, bad, periodic, axis):
    """NaN on nodes of the grid, the first cell's, and nothing written beside the field."""
    deposit = _version(implementation)
    rows = np.full((3, 1), 2.0)
    rows[axis] = bad
    storage = np.zeros(3 * 4**3)
    field = storage[4**3 : 2 * 4**3]
    deposit(*rows, np.ones(1), field, *UNIT, 4, 4, 4, *(periodic,) * 3)
    assert not storage[: 4**3].any() and not storage[2 * 4**3 :].any()
    touched = np.isnan(np.moveaxis(field.reshape(4, 4, 4), axis, 0))
    assert touched[:2, 2, 2].all() and not touched[2:].any()


@versions
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("periodic", [0, 1])
def test_an_axis_of_one_node_takes_all_the_weight(implementation, axis, periodic):
    deposit = _version(implementation)
    shape, wraps = [3, 3, 3], [0, 0, 0]
    shape[axis], wraps[axis] = 1, periodic
    rows = np.full((3, 4), 0.25)
    rows[axis] = [-0.7, 0.0, 0.4, 5.0]
    storage = np.zeros(27)
    deposit(*rows, np.ones(4), storage[9:18], *UNIT, *shape, *wraps)
    plane = np.outer([0.75, 0.25, 0.0], [0.75, 0.25, 0.0])
    np.testing.assert_allclose(storage[9:18].reshape(3, 3), 4.0 * plane, rtol=1e-14)
    assert not storage[:9].any() and not storage[18:].any()


@versions
@pytest.mark.parametrize("other", [0, 1, 2, 3, 4])
def test_mixed_element_types_are_refused(implementation, other):
    """One of the rows or the values in float32, or a float32 field."""
    deposit = _version(implementation)
    arrays = [np.ones(2), np.ones(2), np.ones(2), np.ones(2), np.zeros(27)]
    arrays[other] = arrays[other].astype(np.float32)
    with pytest.raises(TypeError):
        deposit(*arrays, *UNIT, 3, 3, 3, 0, 0, 0)


@pytest.mark.parametrize("implementation", ["cpp", "numpy", "selected"])
@pytest.mark.parametrize("shape", [(27, 1), (3, 3, 3), "strided", "row", "values"])
def test_arrays_of_more_dimensions_are_refused(implementation, shape):
    """The NumPy version wrote into a copy of a strided 2D field: nothing was deposited."""
    selected = implementation == "selected"
    deposit = scatter_rows_3d if selected else _version(implementation)
    arrays = [np.ones(2), np.ones(2), np.ones(2), np.ones(2), np.zeros(27)]
    if shape == "strided":
        arrays[4] = np.zeros((9, 6))[:, ::2]
    elif shape in ("row", "values"):
        arrays[0 if shape == "row" else 3] = np.ones((2, 1))
    else:
        arrays[4] = np.zeros(shape)
    with pytest.raises(TypeError):
        deposit(*arrays, *UNIT, 3, 3, 3, 0, 0, 0)


def test_strided_arrays_run_the_numpy_version():
    """The C++ version takes contiguous arrays only: a direct call falls back."""
    positions, values, geometry = _case((0, 1, 1), n=500)
    field = np.full(2 * int(np.prod(SHAPE)), 0.5)
    rows = [np.repeat(row, 2)[::2] for row in (*positions, values)]
    scatter_rows_3d(*rows, field[::2], *geometry)
    expected = _reference(positions, values, geometry)
    np.testing.assert_allclose(field[::2], expected, rtol=1e-12, atol=1e-12)
    assert (field[1::2] == 0.5).all()


def _child(code, **env):
    """Run ``code`` in a process of its own (the kernel and the cases of this file at hand)."""
    if sys.platform == "emscripten":
        pytest.skip("no processes in Pyodide")
    start = """
import numpy as np
from patchwork.tests.kernels import test_scatter_rows as tests
from patchwork.kernels.scatter_rows_3d import kernel
host = kernel.host_kernel.kernel
"""
    result = run_serial_python(start + textwrap.dedent(code), env=env)
    assert result.returncode == 0, result.stderr
    return result.stdout


#: Both dtypes on markers sorted by cell and in any order, by the version that runs.
COMPARE = """
for dtype in (np.float64, np.float32):
    for case in (tests._case, tests._sorted_case):
        for periodic in ((0, 0, 0), (0, 1, 1), (1, 1, 1)):
            positions, values, geometry = case(periodic, n=4001)
            positions, values = positions.astype(dtype), values.astype(dtype)
            expected = tests._reference(
                positions.astype(float), values.astype(float), geometry
            )
            field = np.full(expected.shape, 0.5)
            kernel(*positions, values, field, *geometry)
            np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
"""


@pytest.mark.slow
def test_without_a_compiler_the_numpy_version_runs(tmp_path):
    """And LINEAR takes scatter_linear_3d."""
    code = """
from patchwork import LINEAR, BlockGrid
from patchwork.fields import weighting
# by function: cunumpy lists the NumPy version of a kernel without Pyccel as "pyccel" too
assert host.resolve() is host.get("numpy")
weighting.scatter_linear_3d, called = (
    lambda *a, kernel=weighting.scatter_linear_3d, **k: (called.append(1), kernel(*a, **k)),
    [],
)
grid = BlockGrid.from_geometry((0.0, -1.0, 2.0), (0.25, 0.5, 0.1), tests.SHAPE, (0, 1, 1))
positions, values, _ = tests._case((0, 1, 1), n=500)
field = np.zeros((*tests.SHAPE, 1))
LINEAR.scatter_block(positions, values, field, grid)
assert called
expected = tests._reference(positions, values, grid.geometry) - 0.5
np.testing.assert_allclose(field.ravel(), expected, rtol=1e-12, atol=1e-12)
"""
    _child(
        COMPARE + code,
        PATCHWORK_KERNEL_CACHE=str(tmp_path),
        CC="/no/compiler",
        CXX="/no/compiler",
    )


@pytest.mark.slow
def test_grids_beyond_32_bit_indices(tmp_path):
    """The 64-bit indices, for grids too large to test: built to start at two nodes."""
    _cpp()
    _child(
        "assert kernel.selected() == 'cpp'\n" + COMPARE,
        PATCHWORK_KERNEL_CACHE=str(tmp_path),
        PATCHWORK_C_FLAGS="-O3 -march=native -DSCATTER_ROWS_3D_NODES_32=1",
    )


def test_a_grid_too_large_for_32_bits():
    """A grid of that size itself; with 32-bit indices the process writes outside it."""
    _cpp()
    # 17 GB of address space, of which two pages are touched
    out = _child(
        """
        num = 2**31 + 10
        try:
            field = np.zeros(num)
        except MemoryError:
            print("no room")
            raise SystemExit
        rows = [np.array([x]) for x in (0.0, 0.0, num - 1.75)]
        host.get("cpp")(*rows, np.ones(1), field, *tests.UNIT, 1, 1, num, 0, 0, 0)
        print(field[:2].tolist(), field[-3:].tolist())
        """
    )
    if "no room" in out:
        pytest.skip("not enough address space for the field")
    assert out.split("\n")[-2] == "[0.0, 0.0] [0.0, 0.75, 0.25]"


def test_a_team_smaller_than_asked_for_deposits_every_marker():
    _cpp()
    _child(
        """
        positions, values, geometry = tests._case((0, 1, 1), n=60000)
        expected = tests._reference(positions, values, geometry)
        field = np.full(expected.shape, 0.5)
        host.get("cpp")(*positions, values, field, *geometry)
        np.testing.assert_allclose(field, expected, rtol=1e-12, atol=1e-12)
        """,
        OMP_NUM_THREADS="4",
        OMP_THREAD_LIMIT="2",
    )
