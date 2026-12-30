"""The C++ kernels against their NumPy versions, on random and on edge inputs.

One case builder per family of kernels; every version gets copies of the same arguments
and must write the same arrays.
"""

from __future__ import annotations

import importlib
import importlib.util
import itertools
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
import scipy.sparse as sparse
from cunumpy.kernel_testing import emulation_compiler
from threadpoolctl import threadpool_limits

import patchwork.kernels
from patchwork.fields.line import LineGrid

#: Enough for the threads of the scatters (20000) on the small grids used here.
MANY = 30000
AXES = [(0, 0, 0), (1, 1, 1), (1, 0, 1), (0, 1, 0)]
FORMS = [(ndim, form) for ndim in (1, 2, 3) for form in range(1, ndim + 1)]


def _run(name, version, args):
    """The arguments after a call of one version on copies of them."""
    args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    folder = importlib.import_module(f"patchwork.kernels.{name}")
    host = folder.kernel.host_kernel.kernel
    assert host.available(version), host.errors
    with threadpool_limits(4, user_api="openmp"):
        host.get(version)(*args)
    return args


def _compare(name, args, tolerance=1e-12, versions=("cpp",)):
    expected = _run(name, "numpy", args)
    for version in versions:
        found = _run(name, version, args)
        for index, (a, b) in enumerate(zip(expected, found, strict=True)):
            if isinstance(a, np.ndarray):
                scale = max(1.0, float(np.nanmax(np.abs(a), initial=0.0)))
                np.testing.assert_allclose(
                    b, a, rtol=0, atol=tolerance * scale, err_msg=f"{version} {index}"
                )


def _tolerance(dtype, count=1):
    """Of a result: the NumPy versions compute the positions in the markers' precision."""
    return 1e-12 if dtype == np.float64 else 2e-5 * max(1.0, count**0.5 / 10)


def _grid(ndim, periodic, num=(7, 6, 5)):
    lower = (-0.5, 0.25, 1.0)[:ndim]
    size = (0.5, 0.25, 0.125)[:ndim]
    return lower, size, tuple(num[:ndim]), tuple(periodic[:ndim])


def _points(rng, grid, count, dtype, spread=0.4):
    """Positions in and around the box, some of them on nodes, midpoints and walls."""
    lower, size, num, _ = grid
    rel = np.empty((len(num), count))
    for d, n in enumerate(num):
        rel[d] = rng.uniform(-spread * n, (1 + spread) * n, count)
        special = np.array([0.0, 0.5, 1.0, n - 1.5, n - 1.0, n - 0.5, n, -0.5, -1.0])
        some = rng.random(count) < 0.2
        rel[d, some] = rng.choice(special, some.sum())
    return (np.asarray(lower)[:, None] + rel * np.asarray(size)[:, None]).astype(dtype)


def _extents(num, periodic, degree=0):
    return tuple(
        n + degree - 1 if p == 2 else n for n, p in zip(num, periodic, strict=True)
    )


def _values(rng, components, count, dtype):
    values = rng.normal(size=(components, count)).astype(dtype)
    values[:, ::7] = 0.0  # skipped by the scatters
    return values


def _marker_case(
    name, ndim, periodic, dtype, count, components=2, degree=None, form=None
):
    """The arguments of a scatter_* or gather_* kernel on a uniform grid."""
    rng = np.random.default_rng(3)
    grid = _grid(ndim, periodic)
    lower, size, num, periodic = grid
    extents = _extents(num, periodic, degree or 0)
    positions = _points(rng, grid, count, dtype)
    if form == "edges":
        components = ndim
    field = rng.normal(size=(*extents, components))
    if "linear_3d" in name:
        field = field.reshape(-1, components)
    tail = [*lower, *size, *num, *periodic]
    tail += [] if degree is None else [degree]
    tail += [form] if isinstance(form, int) else []
    if name.startswith("scatter"):
        return [positions, _values(rng, components, count, dtype), field, *tail]
    return [positions, field, np.zeros((components, count), dtype), *tail]


dtypes = pytest.mark.parametrize("dtype", [np.float32, np.float64])
counts = pytest.mark.parametrize("count", [0, 1, 400, MANY])
dimensions = pytest.mark.parametrize("ndim", [1, 2, 3])
axes = pytest.mark.parametrize("periodic", AXES)


@dtypes
@counts
@dimensions
@axes
@pytest.mark.parametrize("components", [1, 3])
@pytest.mark.parametrize("weights", ["linear", "quadratic"])
def test_scatter_and_gather(weights, components, periodic, ndim, count, dtype):
    for kind in ("scatter", "gather"):
        name = f"{kind}_{weights}_{ndim}d"
        if name == "scatter_linear_1d":  # has its own test
            continue
        args = _marker_case(name, ndim, periodic, dtype, count, components)
        _compare(name, args, _tolerance(dtype, count))


@dtypes
@counts
@dimensions
@pytest.mark.parametrize("degree", [0, 1, 2, 3])
@pytest.mark.parametrize("periodic", [*AXES, (2, 2, 2), (2, 1, 0)])
def test_spline_scatter_and_gather(periodic, degree, ndim, count, dtype):
    if degree == 0 and 2 in periodic:
        pytest.skip("clamped knots start at degree 1")
    for kind, components in itertools.product(("scatter", "gather"), (1, 2)):
        name = f"{kind}_spline_{ndim}d"
        args = _marker_case(name, ndim, periodic, dtype, count, components, degree)
        _compare(name, args, _tolerance(dtype, count))


@dtypes
@counts
@pytest.mark.parametrize(("ndim", "form"), FORMS)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("periodic", [*AXES, (2, 2, 2), (2, 1, 0)])
def test_spline_forms(periodic, degree, ndim, form, count, dtype):
    components = ndim if form < ndim else 1
    for kind in ("scatter", "gather"):
        name = f"{kind}_forms_spline_{ndim}d"
        args = _marker_case(
            name, ndim, periodic, dtype, count, components, degree, form
        )
        _compare(name, args, _tolerance(dtype, count))


@dtypes
@counts
@dimensions
@pytest.mark.parametrize("periodic", [*AXES, (2, 2, 2)])
def test_edge_fields(periodic, ndim, count, dtype):
    if 2 not in periodic:
        name = f"gather_edges_{ndim}d"
        args = _marker_case(name, ndim, periodic, dtype, count, form="edges")
        _compare(name, args, _tolerance(dtype))
    for degree in (1, 2, 3):
        name = f"gather_edges_spline_{ndim}d"
        args = _marker_case(name, ndim, periodic, dtype, count, 0, degree, "edges")
        _compare(name, args, _tolerance(dtype))


def _path_case(ndim, periodic, dtype, count, degree=None):
    """The arguments of a deposit_paths_* kernel on a uniform grid."""
    rng = np.random.default_rng(4)
    grid = _grid(ndim, periodic)
    lower, size, num, periodic = grid
    start = _points(rng, grid, count, dtype)
    # short steps, steps over several cells, along one axis, and none at all
    step = rng.normal(size=(ndim, count)) * rng.choice([0.3, 3.0], count)
    step[:, ::5] *= np.eye(ndim)[:, [0]]
    step[:, ::11] = 0.0
    end = (start + step * np.asarray(size)[:, None]).astype(dtype)
    charges = _values(rng, 1, count, dtype)[0]
    edges = rng.normal(size=(*_extents(num, periodic, degree or 0), ndim))
    tail = [*lower, *size, *num, *periodic]
    tail += [] if degree is None else [degree]
    return [start, end, charges, edges, *tail]


@dtypes
@pytest.mark.parametrize("count", [0, 1, 300, 21000])
@dimensions
@pytest.mark.parametrize("periodic", [*AXES, (2, 2, 2)])
def test_path_deposits(periodic, ndim, count, dtype):
    tolerance = _tolerance(dtype, count)
    if 2 not in periodic:
        args = _path_case(ndim, periodic, dtype, count)
        _compare(f"deposit_paths_{ndim}d", args, tolerance)
    # the threads need many paths, not every degree
    for degree in (1, 2, 3) if count < 1000 else (2,):
        args = _path_case(ndim, periodic, dtype, count, degree)
        _compare(f"deposit_paths_spline_{ndim}d", args, tolerance)


def _line_cases(periodic, dtype, count):
    """The arguments of the kernels on a line of sorted nodes, by name."""
    rng = np.random.default_rng(5)
    nodes = np.array([0.0, 0.125, 0.5, 0.75, 2.0, 2.25, 4.0])
    grid = LineGrid.from_nodes(nodes, 5.0 if periodic else None)
    line, size = grid.geometry, grid.num_nodes
    x = rng.uniform(-6.0, 10.0, (1, count)).astype(dtype)
    x[0, ::3] = rng.choice([*nodes, -4.0, 8.0], x[0, ::3].size)
    end = (x + rng.normal(size=(1, count)) * 2.0).astype(dtype)
    charges = _values(rng, 1, count, dtype)[0]
    result = np.zeros((2, count), dtype)
    edges = rng.normal(size=(grid.num_cells, 1))
    return {
        "scatter_line_1d": [x[0], charges, rng.normal(size=size), *line],
        "gather_line_1d": [x, rng.normal(size=(size, 2)), result, *line],
        "gather_edges_line_1d": [x, edges, result[:1].copy(), *line],
        "deposit_paths_line_1d": [x, end, charges, edges, *line],
    }


@pytest.mark.slow
@dtypes
@counts
@pytest.mark.parametrize("periodic", [False, True])
def test_line_kernels(periodic, count, dtype):
    tolerance = _tolerance(dtype, count)
    for name, args in _line_cases(periodic, dtype, count).items():
        _compare(name, args, tolerance * (10 if name == "gather_edges_line_1d" else 1))


def _nodes_case(ndim, periodic, count):
    """Leaf cells of span 1 and 2 with a gap, points on its walls and outside."""
    rng = np.random.default_rng(6)
    cells = np.array([8, 4, 4][:ndim], dtype=np.int64)
    leaf_map = np.full(tuple(cells), -1, dtype=np.int64)
    lowers, spans = [], []
    for corner in np.ndindex(*(int(c) // 2 for c in cells)):
        low = 2 * np.array(corner)
        if corner[0] == 1:  # the gap
            continue
        span = 2 if corner[0] == 0 else 1
        for at in np.ndindex(*(2 // span,) * ndim):
            first = low + np.array(at) * span
            leaf_map[tuple(slice(f, f + span) for f in first)] = len(lowers)
            lowers.append(first)
            spans.append(span)
    lowers, spans = np.array(lowers, dtype=np.int64), np.array(spans, dtype=np.int64)
    corners = np.array(
        [[(c >> d) & 1 for d in range(ndim)] for c in range(2**ndim)], dtype=np.int64
    )
    nodes = lowers[:, None, :] + corners[None] * spans[:, None, None]
    shape = tuple(int(c) + 1 for c in cells)
    cell_corners = np.ravel_multi_index(tuple(np.moveaxis(nodes, -1, 0)), shape)
    origin, spacing = np.full(ndim, -0.5), np.full(ndim, 0.25)
    rel = rng.uniform(-1.0, 9.0, (ndim, count))
    rel[:, ::4] = rng.integers(0, 9, rel[:, ::4].shape)
    rel[:, 5:6] = np.nan
    rel[:, 6:7] = np.inf
    return [
        origin[:, None] + rel * spacing[:, None],
        rng.normal(size=count),
        origin,
        spacing,
        cells,
        np.array(periodic[:ndim], dtype=np.int64),
        leaf_map,
        cell_corners.astype(np.int64),
        lowers,
        spans,
        rng.integers(0, 5, len(spans)),
        np.zeros(count, dtype=np.int64),
        rng.normal(size=int(np.prod(shape))),
    ]


@pytest.mark.parametrize("ndim", [1, 3])
@pytest.mark.parametrize("periodic", AXES)
@pytest.mark.parametrize("count", [0, 1, 500, MANY])
def test_deposit_nodes(count, periodic, ndim):
    _compare(f"deposit_nodes_{ndim}d", _nodes_case(ndim, periodic, count))


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("periodic", AXES)
@pytest.mark.parametrize("count", [0, 1, 500, MANY])
def test_deposit_nodes_fast(count, periodic, ndim):
    """The fast deposit gives the field of the full kernel without the patches."""
    name = "deposit_nodes_fast" if ndim == 2 else "deposit_nodes_3d_fast"
    case = _nodes_case(ndim, periodic, count)
    case[9] = 1.0 / case[9]  # the fast kernels take the inverse spans
    _compare(name, [*case[:10], case[12]])


@pytest.mark.parametrize("ndim", [2, 3])
def test_deposit_nodes_fast_without_a_compiler_uses_numpy(ndim):
    name = "deposit_nodes_fast" if ndim == 2 else "deposit_nodes_3d_fast"
    kernel = importlib.import_module(f"patchwork.kernels.{name}").kernel
    host = kernel.host_kernel.kernel
    assert host.available("numpy")
    with xp.kernels.use_host_kernel_implementation("numpy"):
        assert kernel.selected() == "numpy"


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_marker_blocks(ndim, degree):
    """Markers in blocks of different shapes in one flat buffer."""
    rng = np.random.default_rng(7)
    shapes = [(5, 6, 7)[:ndim], (8, 5, 5)[:ndim]]
    sizes = [int(np.prod(s)) for s in shapes]
    block = rng.integers(0, 2, 300)
    count = np.array(shapes, dtype=np.int64)[block].T.copy()
    strides = [np.cumprod([1, *s[:0:-1]])[::-1] for s in shapes]
    stride = np.array(strides, dtype=np.int64)[block].T.copy()
    base = np.array([0, sizes[0]], dtype=np.int64)[block]
    rel = rng.uniform(-0.5, 1.05, (ndim, 300)) * count
    buffer, values = rng.normal(size=sum(sizes)), rng.normal(size=300)
    values[::9] = 0.0
    _compare("scatter_blocks", [rel, count, stride, base, values, degree, buffer])
    _compare("gather_blocks", [rel, count, stride, base, degree, buffer, np.zeros(300)])


@pytest.mark.parametrize("count", [400, MANY])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_marker_blocks_parallel(ndim, degree, count):
    """Many markers in a small buffer: the threaded path of both block kernels."""
    rng = np.random.default_rng(11)
    shapes = [(4, 5, 4)[:ndim], (5, 4, 4)[:ndim]]
    sizes = [int(np.prod(s)) for s in shapes]
    block = rng.integers(0, 2, count)
    shape = np.array(shapes, dtype=np.int64)[block]
    count_array = shape.T.copy()
    strides = [np.cumprod([1, *s[:0:-1]])[::-1] for s in shapes]
    stride = np.array(strides, dtype=np.int64)[block].T.copy()
    base = np.array([0, sizes[0]], dtype=np.int64)[block]
    rel = rng.uniform(-0.5, 1.05, (ndim, count)) * count_array
    buffer, values = rng.normal(size=sum(sizes)), rng.normal(size=count)
    values[::9] = 0.0
    _compare(
        "scatter_blocks",
        [rel, count_array, stride, base, values, degree, buffer],
        tolerance=1e-10,
    )
    _compare(
        "gather_blocks",
        [rel, count_array, stride, base, degree, buffer, np.zeros(count)],
    )


@dtypes
@pytest.mark.parametrize("size", [0, 1, 1000])
def test_vector_kernels(size, dtype):
    rng = np.random.default_rng(8)
    data, weights, constant = rng.normal(size=(3, size))
    charge = rng.normal(size=size + 5).astype(dtype)
    _compare("solve_source", [data, charge, weights, constant, 3])
    out = np.zeros(size + 9, dtype)
    _compare("embed_solution", [out, data, rng.normal(size=size + 9), 4])


@dtypes
@pytest.mark.parametrize(("rows", "modes"), [(1, 4), (2, 1), (9, 5)])
def test_line_solve_kernels(rows, modes, dtype):
    rng = np.random.default_rng(9)
    a, b, c = rng.normal(size=(3, rows * modes)).astype(dtype)
    tolerance = 1e-13 if dtype == np.float64 else 1e-5
    ends = rng.normal(size=(2, modes)).astype(dtype)
    _compare("line_correct", [a, b, c, *ends], tolerance)
    _compare("line_sweep", [a, 0.2 * b, 0.2 * c, -0.7, modes], tolerance)


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("values", [np.float32, np.float64])
def test_csr_kernels(threads, index, values):
    rng = np.random.default_rng(10)
    n = 60
    matrix = sparse.random(n, n, 0.1, rng=rng, format="csr") + 4.0 * sparse.eye(n)
    matrix = matrix.tocsr()
    matrix.sort_indices()
    ptr, idx = matrix.indptr.astype(index), matrix.indices.astype(index)
    x, out = rng.normal(size=(2, n)).astype(values)
    data = matrix.data.astype(values)
    exact = matrix @ x
    rounding = 200 * float(np.finfo(values).eps)
    for keep, scale in ((0.0, 1.0), (1.0, -1.0), (0.5, 2.0)):
        args = [ptr, idx, data, keep, scale, threads, x, out]
        _compare("csr_apply", args, rounding)
        found = _run("csr_apply", "cpp", args)[-1]
        np.testing.assert_allclose(found, keep * out + scale * exact, atol=rounding)
    # keep = 0 does not read the old values
    args = [ptr, idx, data, 0.0, 1.0, threads, x, np.full_like(out, np.nan)]
    for version in ("cpp", "numpy"):
        found = _run("csr_apply", version, args)[-1]
        np.testing.assert_allclose(found, exact, atol=rounding)
    if values == np.float32:
        return
    # one colour: rows 10 to 19 coupled to themselves only through the diagonal
    dense = matrix.toarray()
    dense[10:20, 10:20] = np.diag(np.arange(1.0, 11.0))
    colour = sparse.csr_matrix(dense)
    ptr, idx = colour.indptr.astype(index), colour.indices.astype(index)
    _compare("csr_relax", [ptr, idx, colour.data, 10, 20, threads, out, x])


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("rows", [0, 1, 60, 8191, 8192, 9001])
def test_csr_cg_step(rows, index, threads):
    """Three steps of conjugate gradients, each from the arrays the one before left."""
    rng = np.random.default_rng(14)
    off = rng.uniform(-1.0, 0.0, max(rows - 1, 0))
    matrix = sparse.csr_matrix((rows, rows))
    if rows > 1:
        matrix = sparse.diags([off, np.full(rows, 2.5), off], [-1, 0, 1]).tocsr()
    elif rows:
        matrix = 2.5 * sparse.eye(1, format="csr")
    rows_of = [matrix.indptr.astype(index), matrix.indices.astype(index), matrix.data]
    b, z = rng.normal(size=(2, rows))
    args = [*rows_of, threads, z, *np.full((3, rows), 0.0), b, np.zeros(3)]
    before = b @ b
    for _ in range(3):
        _compare("csr_cg_step", args, 1e-12)
        args = _run("csr_cg_step", "cpp", args)
        image, x, residual, sums = args[-4:]
        size = max(1.0, *(np.abs(v).max(initial=0.0) for v in (b, x, image)))
        np.testing.assert_allclose(residual, b - matrix @ x, rtol=0, atol=1e-13 * size)
        np.testing.assert_allclose(sums[2], residual @ residual, rtol=1e-12)
        np.testing.assert_allclose(image, matrix @ args[5], rtol=0, atol=1e-14 * size)
        args[4] = residual / 2.5
    assert rows < 2 or sums[2] < before


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("values", [np.float32, np.float64])
@pytest.mark.parametrize("rows", [0, 1, 60, 9001])
def test_csr_smooth(rows, values, index, threads):
    """A Chebyshev step on rows with ghosts, below and above the least work for threads."""
    rng = np.random.default_rng(15)
    columns = rows + 7
    matrix = sparse.random(rows, columns, min(1.0, 5 / columns), rng=rng, format="csr")
    matrix = sparse.csr_matrix(matrix + 4.0 * sparse.eye(rows, columns))
    csr = [matrix.indptr.astype(index), matrix.indices.astype(index)]
    csr.append(matrix.data.astype(values))
    inverse, b, step = rng.uniform(0.2, 1.0, (3, rows)).astype(values)
    x = rng.normal(size=columns).astype(values)
    rounding = 50 * float(np.finfo(values).eps)
    for keep in (0.0, 0.3):
        before = np.full_like(step, np.nan) if keep == 0.0 else step
        args = [*csr, inverse, keep, 0.7, 0, threads, b, before, x]
        _compare("csr_smooth", args, rounding)
        after = _run("csr_smooth", "cpp", args)
        change = 0.7 * inverse * (b - matrix @ x) + (keep * step if keep else 0.0)
        np.testing.assert_allclose(after[-2], change, rtol=0, atol=10 * rounding)
        np.testing.assert_allclose(
            after[-1][:rows], x[:rows] + change, atol=10 * rounding
        )
        np.testing.assert_array_equal(after[-1][rows:], x[rows:])
    # from zero nothing of the old x, step and matrix is read, and the ghosts stay
    nan = np.full(columns, np.nan, dtype=values)
    args = [*csr[:2], np.full_like(csr[2], np.nan), inverse, 0.0, 0.7, 1, threads]
    for version in ("cpp", "numpy"):
        after = _run("csr_smooth", version, [*args, b, nan[:rows], nan])
        np.testing.assert_allclose(after[-1][:rows], 0.7 * inverse * b, rtol=rounding)
        np.testing.assert_array_equal(after[-1][:rows], after[-2])
        assert np.isnan(after[-1][rows:]).all()


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("rows", [0, 1, 8191, 9001])
def test_cg_update(rows, threads):
    direction, image, x, residual = np.random.default_rng(16).normal(size=(4, rows))
    args = [0.3, threads, direction, image, x, residual, np.full(1, np.nan)]
    _compare("cg_update", args, 1e-12)
    *_, solution, left, square = _run("cg_update", "cpp", args)
    np.testing.assert_allclose(solution, x + 0.3 * direction, atol=1e-14)
    np.testing.assert_allclose(left, residual - 0.3 * image, atol=1e-14)
    np.testing.assert_allclose(square[0], left @ left, rtol=1e-12)


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("values", [np.float32, np.float64])
@pytest.mark.parametrize("rows", [0, 1, 8191, 9001])
def test_cg_dot_and_direction(rows, values, threads):
    z, direction = np.random.default_rng(17).normal(size=(2, rows))
    z = z.astype(values)
    args = [threads, z, direction, np.full(1, np.nan)]
    _compare("cg_dot", args, 1e-12)
    # summed in double precision also where z is single
    total = _run("cg_dot", "cpp", args)[-1][0]
    np.testing.assert_allclose(total, z.astype(float) @ direction, rtol=0, atol=1e-11)
    args = [0.3, 2.0, threads, z, direction]
    _compare("cg_direction", args, 1e-14)
    # keep = 0 does not read the old direction
    args = [0.0, 2.0, threads, z, np.full(rows, np.nan)]
    for version in ("cpp", "numpy"):
        found = _run("cg_direction", version, args)[-1]
        np.testing.assert_array_equal(found, 2.0 * z.astype(float))


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("shape", [(0, 3), (1, 1), (4, 5)])
def test_jacobian_solve(ndim, shape):
    """The logical covector of a vector field at every point, well-conditioned."""
    rng = np.random.default_rng(18)
    jacobian = rng.normal(size=(ndim, ndim, *shape))
    for axis in range(ndim):
        jacobian[axis, axis] += 3.0 * ndim
    if ndim == 1:
        determinant = jacobian[0, 0]
    elif ndim == 2:
        determinant = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
    else:
        a, b, c = jacobian[0]
        d, e, f = jacobian[1]
        g, h, i = jacobian[2]
        determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    components = rng.normal(size=(ndim, *shape))
    args = [jacobian, determinant, components, np.empty_like(components)]
    _compare("jacobian_solve", args, 1e-12)
    found = _run("jacobian_solve", "cpp", args)[-1]
    product = np.einsum("ij...,j...->i...", jacobian, found)
    scale = max(1.0, float(np.abs(components).max(initial=0.0)))
    np.testing.assert_allclose(product, components, rtol=0, atol=1e-12 * scale)


def test_csr_cg_step_breaks_down_to_nan():
    """A direction of zero gives NaN sums in both versions, as the caller expects."""
    matrix = sparse.eye(4, format="csr")
    zeros = np.zeros((3, 4))
    args = [matrix.indptr, matrix.indices, matrix.data, 1, np.zeros(4), *zeros]
    for version in ("numpy", "cpp"):
        found = _run("csr_cg_step", version, [*args, np.ones(4), np.zeros(3)])
        assert np.isnan(found[-1][2])


def _block(rng, shape, ghost, shifts_3d):
    """A block, the shifts of its stencil in the box, and random coefficients."""
    box = np.array(shape) + 2 * np.array(ghost)
    strides = np.array([box[1] * box[2], box[2], 1])
    shifts = np.array([int(np.dot(s, strides)) for s in shifts_3d], dtype=np.int64)
    nodes = int(np.prod(shape))
    coef = rng.normal(size=(len(shifts), nodes))
    coef[list(shifts).index(0)] += 9.0
    return nodes, int(np.prod(box)), shifts, coef


STAR = [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)]
STENCILS = {
    "3D star": ((4, 5, 6), (1, 1, 1), STAR),
    "2D star": ((1, 5, 6), (0, 1, 1), STAR[1:6]),
    "line": ((1, 1, 9), (0, 0, 1), STAR[2:5]),
    "2D box": ((1, 5, 6), (0, 1, 1), [(0, *s) for s in np.ndindex(2, 2)]),
}


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("stencil", STENCILS)
def test_block_vector_kernels(stencil, threads):
    rng = np.random.default_rng(11)
    shape, ghost, star = STENCILS[stencil]
    nodes, boxed, shifts, coef = _block(rng, shape, ghost, star)
    shape, ghost = np.array(shape, dtype=np.int64), np.array(ghost, dtype=np.int64)
    b, d, q, r, own = rng.normal(size=(5, nodes))
    x = rng.normal(size=boxed)
    for direction in (0, 1):
        _compare("block_cg", [shape, ghost, 0.3, direction, threads, d, q, own, x, r])
    for residual in (0, 1):
        args = [shape, ghost, shifts, coef, x, b, residual, threads, np.zeros(nodes)]
        _compare("block_stencil", args)
    out_ghost = 2 * ghost
    out = rng.normal(size=int(np.prod(shape + 2 * out_ghost)))
    for a, zero, keep in itertools.product((0.0, 0.4), (0, 1), (0, 1)):
        args = [shape, ghost, shifts, coef, a, 0.7, zero, keep, threads, b, x, d]
        _compare("block_chebyshev", [*args, out_ghost, out])


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("shape", [(5, 7, 9), (1, 5, 9), (1, 1, 5)])
def test_block_transfers(shape, threads):
    """The interpolation from every second node and its transpose."""
    rng = np.random.default_rng(12)
    longest = max(shape)
    cbox = np.array([(n + 1) // 2 for n in shape], dtype=np.int64)
    left, right = np.zeros((2, 3, longest), dtype=np.int64)
    weight = np.ones((3, longest))
    start = np.zeros((3, max(cbox) + 1), dtype=np.int64)
    fine = np.zeros((3, 2 * longest), dtype=np.int64)
    share = np.zeros((3, 2 * longest))
    for a, n in enumerate(shape):
        node = np.arange(n)
        left[a, :n], right[a, :n] = node // 2, (node + 1) // 2
        weight[a, :n] = np.where(node % 2 == 0, 1.0, 0.25 + 0.5 * rng.random(n))
        dense = np.zeros((cbox[a], n))
        np.add.at(dense, (left[a, :n], node), weight[a, :n])
        np.add.at(dense, (right[a, :n], node), 1.0 - weight[a, :n])
        rows = sparse.csr_matrix(dense)
        start[a, : cbox[a] + 1] = rows.indptr
        start[a, cbox[a] + 1 :] = rows.nnz
        fine[a, : rows.nnz], share[a, : rows.nnz] = rows.indices, rows.data
    sizes = np.array(shape, dtype=np.int64)
    nodes, cells = int(np.prod(sizes)), int(np.prod(cbox))
    active = (rng.random(nodes) < 0.8).astype(float)
    ghost = np.array([0, 1, 2], dtype=np.int64)
    x = rng.normal(size=int(np.prod(sizes + 2 * ghost)))
    coarse, r = rng.normal(size=cells), rng.normal(size=nodes)
    args = [sizes, cbox, left, right, weight, active, coarse, ghost, threads, x]
    _compare("block_prolong", args)
    args = [sizes, cbox, start, fine, share, left, right, weight, active, r, threads]
    _compare("block_restrict", [*args, coarse])


@pytest.mark.slow
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("sweeps", [1, 2])
@pytest.mark.parametrize("index", [np.int32, np.int64])
@pytest.mark.parametrize("values", [np.float32, np.float64])
@pytest.mark.parametrize("vectors", [np.float32, np.float64])
def test_multigrid_vcycle(sweeps, threads, index, values, vectors):
    """Three levels of the 1D Laplacian with red-black sweeps, the unknowns shuffled."""
    rng = np.random.default_rng(13)
    sizes = [15, 7, 3]
    matrices, transfers = [], []
    matrix = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(15, 15)).tocsr()
    for size in sizes[1:]:
        p = np.zeros((2 * size + 1, size))
        for j in range(size):
            p[2 * j : 2 * j + 3, j] = 0.5, 1.0, 0.5
        matrices.append(matrix)
        transfers.append(sparse.csr_matrix(p))
        matrix = (transfers[-1].T @ matrix @ transfers[-1]).tocsr()

    def colour(level):  # the red rows first
        order = np.r_[0 : sizes[level] : 2, 1 : sizes[level] : 2]
        return order, (sizes[level] + 1) // 2

    order = [colour(level)[0] for level in range(2)] + [np.arange(3)]
    matrices = [m[order[i]][:, order[i]] for i, m in enumerate(matrices)]
    transfers = [p[order[i]][:, order[i + 1]] for i, p in enumerate(transfers)]

    def packed(blocks):
        pointers, starts, used = [], [], 0
        for block in blocks:
            starts.append(sum(len(p) for p in pointers))
            pointers.append(block.indptr + used)
            used += block.nnz
        return [
            np.concatenate(pointers).astype(np.int64),
            np.array(starts, dtype=np.int64),
            np.concatenate([b.indices for b in blocks]).astype(index),
            np.concatenate([b.data for b in blocks]).astype(values),
        ]

    color_start = [0, 8, 15, 0, 4, 7]
    b = rng.normal(size=15)
    shuffled = rng.permutation(15)  # the unknown of every row
    args = [
        3,
        np.array([0, 15, 22, 25], dtype=np.int64),
        *packed([*matrices, matrix]),  # the coarsest one too
        *packed(transfers),
        *packed([p.T.tocsr() for p in transfers]),
        np.linalg.inv(matrix.toarray()),
        np.array(color_start, dtype=np.int64),
        np.array([0, 3, 6], dtype=np.int64),
        sweeps,
        threads,
        2.0**-3,
        shuffled.astype(index),
        b,
        np.zeros(15),
    ]
    solution = len(args) - 1
    args += list(np.zeros((3, 25), dtype=vectors))
    # the work arrays bs, xs and rs are free to differ
    expected = _run("multigrid_vcycle", "numpy", args)[solution]
    versions = ["cpp"]
    if importlib.util.find_spec("pyccel") is not None:
        versions.append("pyccel")
    for version in versions:
        found = _run("multigrid_vcycle", version, args)[solution]
        # the values are of order one; Pyccel adds up in double
        tolerance = 1e-13 if vectors is np.float64 else 3e-6
        np.testing.assert_allclose(found, expected, rtol=0, atol=tolerance)
        single = found.astype(np.float32) == found
        assert single.all() == (vectors is np.float32)
    fine = matrices[0]
    assert np.linalg.norm(b[shuffled] - fine @ found[shuffled]) < 0.3 * np.linalg.norm(
        b
    )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e19, -1e19, 1e300])
@pytest.mark.parametrize("periodic", [0, 1])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_far_and_non_finite_positions_stay_in_the_field(ndim, periodic, bad):
    """One bad marker does not reach outside the arrays or change the others' results."""
    for weights, degree in (("linear", None), ("quadratic", None), ("spline", 3)):
        name = f"gather_{weights}_{ndim}d"
        args = _marker_case(name, ndim, (periodic,) * 3, np.float64, 40, 1, degree)
        good = _run(name, "cpp", args)[2]
        args[0][0, 7] = bad
        found = _run(name, "cpp", args)[2]
        others = np.arange(40) != 7
        np.testing.assert_array_equal(found[:, others], good[:, others])
        assert np.isnan(found[0, 7]) == (
            np.isnan(bad) or (np.isinf(bad) and periodic == 1)
        )
        name = f"scatter_{weights}_{ndim}d"
        if name == "scatter_linear_1d":
            continue
        args = _marker_case(name, ndim, (periodic,) * 3, np.float64, 40, 1, degree)
        args[0][0, 7] = bad
        args[1][:] = 0.0
        args[1][0, 7] = 1.0
        before = args[2].copy()
        added = _run(name, "cpp", args)[2] - before
        if not np.isnan(added).any():
            assert added.sum() == pytest.approx(1.0)


def test_every_pyccel_kernel_has_a_compiled_version():
    """No kernel depends on Pyccel to be compiled."""
    folder = Path(patchwork.kernels.__file__).parent
    names = [source.parent.name for source in folder.glob("*/*_pyccel.py")]
    assert names
    for name in names:
        assert (folder / name / f"{name}_cpp.cpp").is_file(), name


@pytest.mark.slow
def test_every_cpp_kernel_builds_where_there_is_a_compiler():
    """The tests of a version skip when it is not available: a failed build fails here."""
    if emulation_compiler() is None:
        pytest.skip("no C++ compiler here")
    folder = Path(patchwork.kernels.__file__).parent
    names = [source.parent.name for source in folder.glob("*/*_cpp.cpp")]
    assert names
    for name in names:
        module = importlib.import_module(f"patchwork.kernels.{name}")
        host = module.kernel.host_kernel.kernel
        assert host.available("cpp"), (name, host.errors)
