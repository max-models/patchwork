"""The kernels on a line of sorted nodes: against a search, the uniform kernels and each other.

The CUDA versions run on the CPU through cunumpy's emulator; one test launches all four on
a GPU where there is one.
"""

from __future__ import annotations

import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

from patchwork import LineGrid
from patchwork.fields.line import BUCKETS_PER_CELL
from patchwork.kernels.catalog import KERNELS
from patchwork.kernels.line_cell import line_cell
from patchwork.tests.kernels._serial import run_serial_python

SCATTER, GATHER = "scatter_line_1d", "gather_line_1d"
EDGES, PATHS = "gather_edges_line_1d", "deposit_paths_line_1d"
EMULATOR = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")
VERSIONS = ["pyccel", "numpy", pytest.param("cuda", marks=EMULATOR)]


def _nodes(widths, lower=-0.7):
    return lower + np.concatenate([[0.0], np.cumsum(widths)])


#: The nodes of lines with every kind of spacing; cells of different widths in all but one.
LINES = {
    "uniform": np.linspace(-0.7, 1.9, 38),
    "ratio 1.05": _nodes(1e-3 * 1.05 ** np.arange(120)),
    "ratio 8": _nodes(1e-4 * 8.0 ** np.arange(6)),
    "alternating 8": _nodes(np.tile([0.01, 0.08], 15)),
    "both ends 8": _nodes(1e-3 * 8.0 ** np.array([0, 1, 2, 3, 2, 1, 0])),
    # 100 cells in one bucket
    "ratio 1e4": _nodes(np.concatenate([[1.0], np.full(100, 1e-4), [1.0, 1.0]])),
    "one cell": np.array([2.0, 2.5]),
}


def _line(name, periodic):
    """The line, closed by a cell as wide as its first one if periodic."""
    nodes = LINES[name]
    if not periodic:
        return LineGrid.from_nodes(nodes)
    return LineGrid.from_nodes(nodes, period=nodes[-1] - nodes[0] + nodes[1] - nodes[0])


ALL = [(name, periodic) for name in LINES for periodic in (False, True)]


def _row(x):
    """``(N,)`` as ``(1, N)`` (``x[None]`` has a stride of 0, which Pyccel refuses)."""
    return x.reshape(1, -1)


def _call(version, name, *args):
    """Run one version of a kernel on NumPy arrays."""
    kernel = KERNELS[name]
    if version == "cuda":
        instance = kernel.cuda_kernel.kernel_for(*args)
        emulate_cuda_kernel(instance, *args, n_threads=args[0].shape[-1])
        return
    host = kernel.host_kernel.kernel
    if not host.available(version):
        pytest.skip(f"no {version} version")
    host.get(version)(*args)


def _scatter(version, x, values, line, start=0.0):
    field = np.full(line.num_nodes, start)
    _call(version, SCATTER, x, values, field, *line.geometry)
    return field


def _gather(version, x, field, line):
    result = np.full((field.shape[1], x.size), 7.0, dtype=x.dtype)
    _call(version, GATHER, _row(x), field, result, *line.geometry)
    return result


def _gather_edges(version, x, edges, line):
    result = np.full((1, x.size), 7.0, dtype=x.dtype)
    _call(version, EDGES, _row(x), edges.reshape(-1, 1), result, *line.geometry)
    return result[0]


def _paths(version, a, b, charges, line):
    edges = np.zeros((line.num_nodes, 1))
    _call(version, PATHS, _row(a), _row(b), charges, edges, *line.geometry)
    return edges[:, 0]


def _divergence(edges, line):
    """The change of the node charge by a current: in through the left cell, out right."""
    if line.periodic:
        return np.roll(edges, 1) - edges
    return np.concatenate([[0.0], edges[:-1]]) - np.append(edges[:-1], 0.0)


def _markers(line, n, seed, dtype=float, outside=0.3):
    """Random positions, some outside the line, and values, some zero."""
    rng = np.random.default_rng(seed)
    lower, upper = line.points[0], line.points[-1]
    margin = outside * (upper - lower)
    values = rng.normal(size=n)
    values[::7] = 0.0
    return rng.uniform(lower - margin, upper + margin, n).astype(dtype), values.astype(
        dtype
    )


def _reference_cell(x, line):
    """The cell by a search over all nodes."""
    cell = np.searchsorted(line.points, x, side="right") - 1
    return np.clip(cell, 0, line.num_cells - 1)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("name", "periodic"), ALL)
def test_the_cell_and_fraction_are_those_of_a_search(name, periodic, version):
    """The number of the cell from an edge field, the fraction from a node field."""
    line = _line(name, periodic)
    lower, upper = line.points[0], line.points[-1]
    inside = np.random.default_rng(0).uniform(lower, upper, 100_000)
    # on every node, and one float to either side of it
    nodes = line.points[:-1] if periodic else line.points
    x = np.concatenate(
        [inside, nodes, np.nextafter(nodes, upper), np.nextafter(nodes[1:], lower)]
    )
    cell = _reference_cell(x, line)
    width = np.diff(line.points)
    # an edge field whose field in cell i is i + 1
    numbers = np.zeros(line.num_nodes)
    numbers[: line.num_cells] = width * (1.0 + np.arange(line.num_cells))
    found = np.rint(_gather_edges(version, x, numbers, line)).astype(int) - 1
    np.testing.assert_array_equal(found, cell)
    fraction = (x - line.points[cell]) / width[cell]
    field = np.random.default_rng(1).normal(size=(line.num_nodes, 2))
    right = (cell + 1) % line.num_nodes
    expected = (1.0 - fraction) * field[cell].T + fraction * field[right].T
    np.testing.assert_allclose(
        _gather(version, x, field, line), expected, rtol=0, atol=1e-13
    )


def test_the_numpy_line_cell_on_the_nodes():
    line = _line("ratio 8", False)
    left, right, fraction, turns = line_cell(line.points, line.points, False)
    n = line.num_cells
    np.testing.assert_array_equal(left, [*range(n), n - 1])
    np.testing.assert_array_equal(right, left + 1)
    np.testing.assert_array_equal(fraction, [0.0] * n + [1.0])
    np.testing.assert_array_equal(turns, 0.0)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("periodic", [False, True])
def test_equal_nodes_give_the_uniform_kernels(version, periodic):
    num, lower, size = 33, -0.4, 0.07
    nodes = lower + size * np.arange(num)
    line = LineGrid.from_nodes(nodes, period=size * num if periodic else None)
    uniform = (lower, size, num, int(periodic))
    x, values = _markers(line, 5000, 3)
    rng = np.random.default_rng(4)

    expected = np.zeros(num)
    KERNELS["scatter_linear_1d"](x, values, expected, *uniform)
    scale = np.abs(expected).max()
    np.testing.assert_allclose(
        _scatter(version, x, values, line), expected, rtol=0, atol=1e-13 * scale
    )

    field = rng.normal(size=(num, 2))
    expected = np.zeros((2, x.size))
    KERNELS["gather_linear_1d"](_row(x), field, expected, *uniform)
    np.testing.assert_allclose(
        _gather(version, x, field, line), expected, rtol=0, atol=1e-13
    )

    edges = rng.normal(size=num)
    expected = np.zeros((1, x.size))
    KERNELS["gather_edges_1d"](_row(x), edges.reshape(-1, 1), expected, *uniform)
    np.testing.assert_allclose(
        _gather_edges(version, x, edges, line),
        expected[0],
        rtol=0,
        atol=1e-13 * np.abs(expected).max(),
    )

    end = x + rng.normal(scale=10 * size, size=x.size)
    end[::5] = x[::5] + rng.normal(scale=3 * num * size, size=x[::5].size)
    expected = np.zeros((num, 1))
    KERNELS["deposit_paths_1d"](_row(x), _row(end), values, expected, *uniform)
    np.testing.assert_allclose(
        _paths(version, x, end, values, line),
        expected[:, 0],
        rtol=0,
        atol=1e-13 * np.abs(expected).max(),
    )


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("periodic", [False, True])
def test_the_edge_field_on_equal_nodes_with_exact_quotients(version, periodic):
    """On the nodes, where the field jumps: a spacing and a lower bound exact in binary."""
    num, lower, size = 16, -0.5, 0.125
    line = LineGrid.from_nodes(
        lower + size * np.arange(num), period=size * num if periodic else None
    )
    edges = np.random.default_rng(5).normal(size=num)
    expected = np.zeros((1, num))
    x = lower + size * np.arange(num)
    KERNELS["gather_edges_1d"](
        _row(x), edges.reshape(-1, 1), expected, lower, size, num, int(periodic)
    )
    np.testing.assert_array_equal(_gather_edges(version, x, edges, line), expected[0])


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("name", "periodic"), ALL)
def test_the_current_of_the_paths_is_the_change_of_the_charge(name, periodic, version):
    line = _line(name, periodic)
    x, charges = _markers(line, 1000, 6)
    length = line.points[-1] - line.points[0]
    rng = np.random.default_rng(7)
    # up to several cells, and several periods in both directions
    end = x + rng.normal(scale=0.2 * length, size=x.size)
    end[::4] = x[::4] + rng.normal(scale=3.0 * length, size=x[::4].size)
    current = _paths(version, x, end, charges, line)
    change = _scatter(version, end, charges, line) - _scatter(version, x, charges, line)
    np.testing.assert_allclose(_divergence(current, line), change, rtol=0, atol=1e-12)
    # the continuity equation leaves a constant current open: the total is the
    # charge times the distance, on a bounded line between the clamped ends
    if not periodic:
        x, end = np.clip([x, end], line.points[0], line.points[-1])
    moved = np.sum(current[: line.num_cells] * np.diff(line.points))
    assert moved == pytest.approx(np.sum(charges * (end - x)), rel=1e-11, abs=1e-11)


@pytest.mark.parametrize("version", VERSIONS)
def test_single_paths_by_hand(version):
    """Cells of width 1, 2 and 4: the part of each that a path passes, with its sign."""
    nodes = np.array([0.0, 1.0, 3.0])
    line = LineGrid.from_nodes(nodes, period=7.0)

    def current(a, b, q=2.0):
        return list(_paths(version, np.array([a]), np.array([b]), np.array([q]), line))

    assert current(0.25, 0.75) == [1.0, 0.0, 0.0]
    assert current(0.75, 4.0) == [0.5, 2.0, 0.5]
    assert current(4.0, 0.75) == [-0.5, -2.0, -0.5]
    assert current(5.0, 8.0) == [2.0, 0.0, 1.0]  # over the seam
    assert current(8.0, 5.0) == [-2.0, 0.0, -1.0]
    assert current(2.0, 2.0 + 21.0) == [6.0, 6.0, 6.0]  # three turns
    assert current(2.0, 2.5 - 14.0) == [-4.0, -3.5, -4.0]
    assert current(2.0, 2.0) == [0.0, 0.0, 0.0]
    # to and from the seam, which is node 0 of the next period: no turn too many
    assert current(5.0, 7.0) == [0.0, 0.0, 1.0]
    assert current(7.0, 5.0) == [0.0, 0.0, -1.0]
    assert current(7.0, 7.5) == [1.0, 0.0, 0.0]
    assert current(7.5, 7.0) == [-1.0, 0.0, 0.0]
    assert current(0.0, 7.0) == [2.0, 2.0, 2.0]
    assert current(7.0, 0.0) == [-2.0, -2.0, -2.0]
    assert current(-7.0, 7.0) == [4.0, 4.0, 4.0]
    assert current(0.0, -2.0) == [0.0, 0.0, -1.0]
    assert current(-7.0, -6.5) == [1.0, 0.0, 0.0]
    bounded = LineGrid.from_nodes(np.array([0.0, 1.0, 3.0, 7.0]))
    edges = _paths(
        version, np.array([-9.0]), np.array([99.0]), np.array([2.0]), bounded
    )
    assert list(edges) == [2.0, 2.0, 2.0, 0.0]


@pytest.mark.parametrize("version", VERSIONS)
def test_a_path_of_very_many_periods_costs_no_more_than_the_cells(version):
    line = LineGrid.from_nodes(np.array([0.0, 1.0, 3.0]), period=8.0)
    turns = 1e12
    current = _paths(
        version, np.array([0.5]), np.array([0.5 + 8.0 * turns]), np.array([1.0]), line
    )
    np.testing.assert_array_equal(current, turns)


@pytest.mark.slow
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("name", list(LINES))
def test_outside_a_bounded_line_the_end_node_takes_everything(name, version):
    line = _line(name, False)
    lower, upper = line.points[0], line.points[-1]
    field = np.random.default_rng(8).normal(size=(line.num_nodes, 1))
    for x, node in ((lower - 1.0, 0), (upper + 1.0, -1), (-np.inf, 0), (np.inf, -1)):
        deposit = _scatter(version, np.array([x]), np.array([3.0]), line)
        expected = np.zeros(line.num_nodes)
        expected[node] = 3.0
        np.testing.assert_array_equal(deposit, expected)
        assert _gather(version, np.array([x]), field, line)[0, 0] == field[node, 0]
        cell = 0 if node == 0 else line.num_cells - 1
        width = np.diff(line.points)[cell]
        edge = _gather_edges(version, np.array([x]), field[:, 0], line)
        assert edge[0] == pytest.approx(field[cell, 0] / width, rel=1e-15, abs=0)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("name", list(LINES))
def test_a_periodic_line_wraps(name, version):
    line = _line(name, True)
    lower, upper = line.points[0], line.points[-1]
    period = upper - lower
    x = np.random.default_rng(9).uniform(lower, upper, 300)
    field = np.random.default_rng(10).normal(size=(line.num_nodes, 1))
    inside = _gather(version, x, field, line)
    # the rounding of the shifted position, in units of the smallest cell
    tolerance = 1e-14 * period / np.diff(line.points).min()
    for periods in (-3, 1, 4):
        shifted = _gather(version, x + periods * period, field, line)
        np.testing.assert_allclose(shifted, inside, rtol=0, atol=30 * tolerance)
    # on the seam, and a hair below it: the first node
    for seam in (upper, np.nextafter(lower, -np.inf), np.nextafter(upper, lower)):
        deposit = _scatter(version, np.array([seam]), np.array([1.0]), line)
        assert deposit[0] == pytest.approx(1.0, abs=10 * tolerance)
        assert deposit.sum() == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("name", list(LINES))
def test_the_seam_belongs_to_the_first_cell(name, version):
    line = _line(name, True)
    width = np.diff(line.points)
    numbers = width * (1.0 + np.arange(line.num_cells))
    field = _gather_edges(version, line.points[[-1, 0]], numbers, line)
    np.testing.assert_allclose(field, 1.0, rtol=1e-14)


@pytest.mark.slow
@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("periodic", [False, True])
def test_non_finite_positions(version, periodic):
    line = _line("alternating 8", periodic)
    ones = np.ones((line.num_nodes, 1))
    for x in (np.nan, *((np.inf, -np.inf) if periodic else ())):
        position, value = np.array([x]), np.array([1.0])
        deposit = _scatter(version, position, value, line)
        assert np.isnan(deposit[:2]).all()
        assert (deposit[2:] == 0.0).all()
        assert np.isnan(_gather(version, position, ones, line)).all()
        assert np.isnan(_gather_edges(version, position, ones[:, 0], line)).all()
        # a dead marker's position is not read
        assert (_scatter(version, position, np.array([0.0]), line) == 0.0).all()
    for x in (np.nan, np.inf, -np.inf):
        position, inside = np.array([x]), line.points[1:2] + 0.001
        charge = np.array([1.0])
        assert (_paths(version, position, inside, charge, line) == 0.0).all()
        assert (_paths(version, inside, position, charge, line) == 0.0).all()


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_value_reaches_only_its_nodes(version, bad):
    line = LineGrid.from_nodes(np.array([0.0, 1.0, 3.0, 4.0]), period=8.0)
    x, y = np.array([1.5]), np.array([2.5])
    deposit = _scatter(version, x, np.array([bad]), line)
    np.testing.assert_array_equal(np.isfinite(deposit), [True, False, False, True])
    current = _paths(version, x, y, np.array([bad]), line)
    np.testing.assert_array_equal(np.isfinite(current), [True, False, True, True])
    # over the seam, in both directions: the cells on the way only
    before, after = np.array([7.0]), np.array([8.5])
    for a, b in ((before, after), (after, before)):
        current = _paths(version, a, b, np.array([bad]), line)
        np.testing.assert_array_equal(np.isfinite(current), [False, True, True, False])
    # a path of zero length deposits nothing, whatever its charge
    assert (_paths(version, x, x, np.array([bad]), line) == 0.0).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("periodic", [False, True])
def test_no_marker(dtype, periodic):
    """Nothing happens; Pyccel refuses arrays without elements, as for every kernel."""
    line = _line("ratio 8", periodic)
    none = np.zeros(0, dtype=dtype)
    ones = np.ones((line.num_nodes, 1))
    assert (_scatter("numpy", none, none, line, start=2.0) == 2.0).all()
    assert (_paths("numpy", none, none, none, line) == 0.0).all()
    assert _gather("numpy", none, ones, line).shape == (1, 0)
    assert _gather_edges("numpy", none, ones[:, 0], line).size == 0
    if not KERNELS[SCATTER].host_kernel.kernel.available("pyccel"):
        return
    for call in (
        lambda: _scatter("pyccel", none, none, line),
        lambda: _paths("pyccel", none, none, none, line),
        lambda: _gather("pyccel", none, ones, line),
        lambda: _gather_edges("pyccel", none, ones[:, 0], line),
    ):
        with pytest.raises(TypeError):
            call()


@pytest.mark.parametrize("version", VERSIONS)
def test_a_periodic_line_of_one_node(version):
    """The two ends of its cell are the same node: all the charge, a constant field."""
    line = LineGrid.from_nodes(np.array([1.0]), period=2.0)
    x, values = np.array([1.0, 1.5, 2.9, 7.3]), np.array([1.0, 2.0, 3.0, 4.0])
    assert _scatter(version, x, values, line) == pytest.approx([10.0])
    assert _gather(version, x, np.array([[5.0]]), line) == pytest.approx(5.0)
    assert _gather_edges(version, x, np.array([5.0]), line) == pytest.approx(2.5)
    current = _paths(version, x, x + 1.0, values, line)
    assert current == pytest.approx([5.0])


@pytest.mark.parametrize("version", ["pyccel", pytest.param("cuda", marks=EMULATOR)])
@pytest.mark.parametrize(("name", "periodic"), ALL)
def test_the_versions_agree_with_numpy(name, periodic, version):
    line = _line(name, periodic)
    x, values = _markers(line, 3000, 11)
    end = np.roll(x, 1)
    rng = np.random.default_rng(12)
    field = rng.normal(size=(line.num_nodes, 3))

    def close(function, *args):
        expected = function("numpy", *args, line)
        atol = 1e-13 * max(np.abs(expected).max(), 1.0)
        np.testing.assert_allclose(
            function(version, *args, line), expected, rtol=0, atol=atol
        )

    close(_scatter, x, values)
    close(_gather, x, field)
    close(_gather_edges, x, field[:, 0])
    close(_paths, x, end, values)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("name", "periodic"), ALL)
def test_float32_markers(name, periodic, version):
    """The CPU versions compute in double: the float64 result of the rounded markers."""
    line = _line(name, periodic)
    x, values = _markers(line, 2000, 13, np.float32)
    end = np.roll(x, 1)
    field = np.random.default_rng(14).normal(size=(line.num_nodes, 2))
    double = [array.astype(float) for array in (x, values, end)]
    tolerance = 1e-5 if version == "cuda" else 1e-13

    def close(actual, expected, tolerance=tolerance):
        atol = tolerance * np.abs(expected).max()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

    close(_scatter(version, x, values, line), _scatter("numpy", *double[:2], line))
    close(
        _paths(version, x, end, values, line),
        _paths("numpy", double[0], double[2], double[1], line),
    )
    # the results are float32: rounded once
    gathered = _gather(version, x, field, line)
    assert gathered.dtype == np.float32
    close(gathered, _gather("numpy", double[0], field, line), 1e-6)
    close(
        _gather_edges(version, x, field[:, 0], line),
        _gather_edges("numpy", double[0], field[:, 0], line),
        1e-6,
    )


@pytest.mark.parametrize("version", VERSIONS)
def test_float32_markers_in_cells_below_their_spacing(version):
    """Cells of 1e-6 at x = 100, where float32 numbers are 8e-6 apart: the right cell."""
    nodes = np.concatenate([[0.0, 100.0], 100.0 + 1e-6 * np.arange(1, 200), [101.0]])
    line = LineGrid.from_nodes(nodes)
    x = np.unique(np.linspace(100.0, 100.0002, 50, dtype=np.float32))
    assert x.size > 10
    numbers = np.zeros(line.num_nodes)
    numbers[:-1] = np.diff(line.points) * np.arange(1, line.num_nodes)
    found = np.rint(_gather_edges(version, x, numbers, line)).astype(int) - 1
    np.testing.assert_array_equal(found, _reference_cell(x.astype(float), line))


@pytest.mark.parametrize("name", [SCATTER, GATHER, EDGES, PATHS])
def test_markers_of_two_element_types_are_refused(name):
    kernel = KERNELS[name]
    if not kernel.host_kernel.kernel.available("pyccel"):
        pytest.skip("no Pyccel")
    line = _line("ratio 8", False)
    x, values = np.ones(3, dtype=np.float32), np.ones(3)
    nodes = np.zeros((line.num_nodes, 1))
    args = {
        SCATTER: (x, values, nodes[:, 0].copy()),
        GATHER: (_row(x), nodes, _row(values)),
        EDGES: (_row(x), nodes, _row(values)),
        PATHS: (_row(x), _row(x), values, nodes),
    }[name]
    with pytest.raises(TypeError):
        kernel(*args, *line.geometry)


@pytest.mark.slow
def test_the_threaded_deposits_are_the_serial_ones():
    """Above 20000 markers on 4 threads, each with its own grid, against pieces below it."""
    code = """
import numpy as np
from patchwork import LineGrid
from patchwork.kernels.catalog import KERNELS
from pyccel.stdlib.internal.openmp import omp_get_max_threads

nodes = np.concatenate([[0.0], np.cumsum(1.05 ** np.arange(60))])
rng = np.random.default_rng(0)
for n in (19999, 20000, 50001):
    for period in (None, nodes[-1] + 1.0):
        line = LineGrid.from_nodes(nodes, period=period)
        x, end = rng.uniform(-50.0, nodes[-1] + 50.0, (2, 1, n))
        q = rng.normal(size=n)
        # added to what the arrays hold
        whole, parts = np.full((2, line.num_nodes), 50.0)
        current, pieces = np.full((2, line.num_nodes, 1), 50.0)
        scatter = KERNELS["scatter_line_1d"].host_kernel.kernel.get("pyccel")
        paths = KERNELS["deposit_paths_line_1d"].host_kernel.kernel.get("pyccel")
        scatter(x[0], q, whole, *line.geometry)
        paths(x, end, q, current, *line.geometry)
        for i in range(0, n, 10000):
            s = slice(i, i + 10000)
            a, b, w = x[:, s].copy(), end[:, s].copy(), q[s].copy()
            scatter(a[0], w, parts, *line.geometry)
            paths(a, b, w, pieces, *line.geometry)
        for one, other in ((whole, parts), (current, pieces)):
            scale = np.abs(other).max()
            np.testing.assert_allclose(one, other, rtol=0, atol=1e-13 * scale)
"""
    if not KERNELS[SCATTER].host_kernel.kernel.available("pyccel"):
        pytest.skip("no Pyccel")
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "4"})
    assert result.returncode == 0, result.stderr


def test_the_line_holds_what_the_kernels_take():
    nodes = np.array([0.0, 1.0, 3.0])
    bounded = LineGrid.from_nodes(nodes)
    assert (bounded.num_cells, bounded.num_nodes) == (2, 3)
    assert not bounded.periodic
    periodic = LineGrid.from_nodes(nodes, period=7.0)
    assert (periodic.num_cells, periodic.num_nodes) == (3, 3)
    np.testing.assert_array_equal(periodic.points, [0.0, 1.0, 3.0, 7.0])
    assert periodic.geometry[3] == 1
    points, buckets, inverse, _ = bounded.geometry
    assert buckets.dtype == np.int32
    assert inverse * 3.0 == buckets.size - 1
    # the nodes are copied: changing them later does not change the line
    nodes[1] = 2.0
    assert points[1] == 1.0
    assert LineGrid.from_nodes([0, 1, 3]).points.dtype == float


@pytest.mark.parametrize(
    "nodes",
    [
        np.arange(257.0),
        0.1 * np.arange(257),  # equal widths up to round-off
        np.linspace(-0.7, 1.9, 257),
        _nodes([1.0, 1e-9, 1.0, 1.0]),
    ],
)
def test_most_buckets_lie_in_one_cell(nodes):
    """The size of the table does not depend on the widths, nor on their round-off."""
    line = LineGrid.from_nodes(nodes)
    assert line.buckets.size - 1 == BUCKETS_PER_CELL * line.num_cells
    shared = np.count_nonzero(np.diff(line.buckets))
    assert shared <= (line.buckets.size - 1) / 8


def test_the_table_reaches_a_last_cell_at_round_off():
    """The left end of a last cell one float wide can round to the end of the table."""
    for length in np.random.default_rng(17).uniform(0.1, 10.0, 200):
        nodes = np.array([0.0, 0.3 * length, np.nextafter(length, 0.0), length])
        line = LineGrid.from_nodes(nodes)
        assert (line.buckets[0], line.buckets[-1]) == (0, line.num_cells - 1)
        assert (np.diff(line.buckets) >= 0).all()


@pytest.mark.parametrize(
    ("nodes", "period", "message"),
    [
        ([[0.0, 1.0]], None, "1D"),
        (3.0, None, "1D"),
        ([0.0], None, "at least 2"),
        ([], 1.0, "at least 1"),
        ([0.0, np.nan, 1.0], None, "finite"),
        ([0.0, np.inf], None, "finite"),
        ([np.nan], 1.0, "nodes .* must be finite"),
        ([0.0, np.inf], 5.0, "nodes .* must be finite"),
        ([-1.7e308, 1.7e308], None, "finite"),
        ([0.0, 1.0, 1.0], None, "increasing"),
        ([0.0, 2.0, 1.0], None, "increasing"),
        ([0.0, 2.0, 1.0], 3.0, "increasing"),
        ([0.0, 1.0], 1.0, "period"),
        ([0.0, 1.0], 0.5, "period"),
        ([0.0], 0.0, "period"),
        ([0.0], -1.0, "period"),
        ([0.0, 1.0], np.nan, "period"),
        ([0.0, 1.0], np.inf, "period"),
        ([1e308], 1.7e308, "period"),
        ([0.0, 5e-324], None, "too short"),
    ],
)
def test_bad_lines_are_refused(nodes, period, message):
    with pytest.raises(ValueError, match=message):
        LineGrid.from_nodes(np.array(nodes), period=period)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("periodic", [False, True])
def test_the_kernels_on_a_gpu(dtype, periodic):
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy cannot compile CUDA kernels")
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    host = _line("ratio 1.05", periodic)
    line = LineGrid.from_nodes(
        cupy.asarray(LINES["ratio 1.05"]),
        period=host.points[-1] - host.points[0] if periodic else None,
    )
    assert isinstance(line.points, cupy.ndarray)
    x, values = _markers(host, 100_000, 15, dtype)
    end = np.roll(x, 1)
    field = np.random.default_rng(16).normal(size=(host.num_nodes, 2))
    device = [cupy.asarray(array) for array in (x, end, values, field)]
    gx, gend, gvalues, gfield = device
    tolerance = 1e-5 if dtype == np.float32 else 1e-12

    def close(actual, expected):
        atol = tolerance * np.abs(expected).max()
        np.testing.assert_allclose(cupy.asnumpy(actual), expected, rtol=0, atol=atol)

    deposit = cupy.zeros(host.num_nodes)
    KERNELS[SCATTER](gx, gvalues, deposit, *line.geometry)
    close(deposit, _scatter("numpy", x, values, host))
    current = cupy.zeros((host.num_nodes, 1))
    KERNELS[PATHS](_row(gx), _row(gend), gvalues, current, *line.geometry)
    close(current[:, 0], _paths("numpy", x, end, values, host))
    result = cupy.zeros((2, x.size), dtype=dtype)
    KERNELS[GATHER](_row(gx), gfield, result, *line.geometry)
    close(result, _gather("numpy", x, field, host))
    result = cupy.zeros((1, x.size), dtype=dtype)
    KERNELS[EDGES](_row(gx), gfield[:, :1], result, *line.geometry)
    close(result[0], _gather_edges("numpy", x, field[:, 0], host))
