"""The quadratic, spline, edge and form kernels on float32 markers, against float64.

The Pyccel versions read float32 markers as double and compute in double: their result
is that of the float64 markers rounded to float32. The NumPy versions are generic and
work in the markers' precision (so agree to about 1e-5). The CUDA float instances
compute in float on their own tests (``test_cuda_emulated.py``). ``Weighting`` and
``EdgeWeighting`` pass float32 markers to every built-in kernel without a float64 copy.
"""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    CUBIC,
    CUBIC_EDGES,
    QUADRATIC,
    QUADRATIC_EDGES,
    WHITNEY,
    BlockGrid,
    splines,
)
from patchwork.kernels.catalog import KERNELS
from patchwork.kernels.spline_forms import num_components

LOWER = (0.0, -1.0, 2.0)
SPACING = (0.25, 0.5, 0.1)
SHAPES = {1: (7,), 2: (5, 6), 3: (4, 5, 3)}
CASES = [
    (1, (0,)),
    (1, (1,)),
    (2, (0, 0)),
    (2, (1, 0)),
    (2, (1, 1)),
    (3, (0, 0, 0)),
    (3, (0, 1, 1)),
    (3, (1, 1, 1)),
]
NCOMP = 2


def _grid(ndim, periodic):
    return BlockGrid.from_geometry(LOWER[:ndim], SPACING[:ndim], SHAPES[ndim], periodic)


def _markers(ndim, periodic, n=300, seed=0):
    rng = np.random.default_rng(seed)
    lower, spacing = np.array(LOWER[:ndim]), np.array(SPACING[:ndim])
    cells = np.array(SHAPES[ndim]) - 1 + np.array(periodic)
    upper = lower + spacing * cells
    positions = np.empty((ndim, n))
    for axis in range(ndim):
        positions[axis] = rng.uniform(
            lower[axis] - 0.3 * spacing[axis] * cells[axis], upper[axis] + 0.3, n
        )
    values = rng.normal(size=(NCOMP, n))
    values[:, ::7] = 0.0
    dead = values[0] == 0.0
    positions[0, dead] = np.nan
    return positions, values


def _live(array, mask):
    """Return the columns ``mask`` of ``array`` in a fresh C-ordered array."""
    out = np.empty((array.shape[0], int(mask.sum())), dtype=array.dtype, order="C")
    out[...] = array[:, mask]
    return out


def _field(ndim, components=NCOMP, seed=1):
    return np.random.default_rng(seed).normal(size=(*SHAPES[ndim], components))


def _assert_close(actual, expected, rtol):
    scale = max(float(np.abs(expected).max()), 1e-30)
    np.testing.assert_allclose(actual / scale, expected / scale, rtol=0.0, atol=rtol)


def _args(ndim, periodic, degree=None, form=None):
    geometry = (
        *LOWER[:ndim],
        *SPACING[:ndim],
        *SHAPES[ndim],
        *periodic,
    )
    if degree is not None:
        geometry += (degree,)
    if form is not None:
        geometry += (form,)
    return geometry


def _host(name, implementation):
    kernel = KERNELS[name].host_kernel.kernel
    if not kernel.available(implementation):
        pytest.skip(f"no {implementation} version of {name}")
    return kernel.get(implementation)


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
@pytest.mark.parametrize("kind", ["quadratic", "spline"])
@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
def test_the_float32_node_deposits(kind, ndim, periodic, implementation):
    degrees = [None] if kind == "quadratic" else [0, 1, 2, 3]
    positions, values = _markers(ndim, periodic)
    pos32 = positions.astype(np.float32)
    val32 = values.astype(np.float32)
    name = f"scatter_{kind}_{ndim}d"
    run = _host(name, implementation)
    for degree in degrees:
        args = _args(ndim, periodic, degree=degree)
        expected = np.zeros((*SHAPES[ndim], NCOMP))
        run(pos32.astype(np.float64), val32.astype(np.float64), expected, *args)
        got = np.zeros_like(expected)
        run(pos32, val32, got, *args, **{})
        tol = 1e-13 if implementation == "pyccel" else 1e-5
        _assert_close(got, expected, tol)
        np.testing.assert_allclose(
            got.reshape(-1, NCOMP).sum(axis=0),
            val32.astype(np.float64).sum(axis=1),
            rtol=1e-5,
            atol=1e-5 * np.abs(val32).max(),
        )


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
@pytest.mark.parametrize("kind", ["quadratic", "spline"])
@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
def test_the_float32_node_gathers(kind, ndim, periodic, implementation):
    degrees = [None] if kind == "quadratic" else [0, 1, 2, 3]
    positions, _ = _markers(ndim, periodic)
    pos32 = positions.astype(np.float32)
    alive = np.isfinite(positions).all(axis=0)
    pos32 = _live(pos32, alive)
    field = _field(ndim)
    name = f"gather_{kind}_{ndim}d"
    run = _host(name, implementation)
    for degree in degrees:
        args = _args(ndim, periodic, degree=degree)
        expected = np.zeros((NCOMP, pos32.shape[1]))
        run(pos32.astype(np.float64), field, expected, *args)
        got = np.zeros((NCOMP, pos32.shape[1]), dtype=np.float32)
        run(pos32, field, got, *args)
        assert got.dtype == np.float32
        tol = 1e-6 if implementation == "pyccel" else 1e-5
        _assert_close(got, expected, tol)


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
def test_the_float32_edge_gathers_and_path_deposits(ndim, periodic, implementation):
    positions, values = _markers(ndim, periodic, seed=3)
    pos32 = positions.astype(np.float32)
    rng = np.random.default_rng(4)
    end64 = (
        positions + rng.normal(size=positions.shape) * np.array(SPACING[:ndim])[:, None]
    )
    end32 = end64.astype(np.float32)
    charges64 = values[0].copy()
    charges32 = charges64.astype(np.float32)
    edges = _field(ndim, components=ndim, seed=5)
    alive = np.isfinite(pos32).all(axis=0)

    gather = _host(f"gather_edges_{ndim}d", implementation)
    live64 = _live(pos32.astype(np.float64), alive)
    expected = np.zeros(live64.shape)
    gather(live64, edges, expected, *_args(ndim, periodic))
    got_live = np.zeros(live64.shape, dtype=np.float32)
    gather(_live(pos32, alive), edges, got_live, *_args(ndim, periodic))
    assert got_live.dtype == np.float32
    tol = 1e-6 if implementation == "pyccel" else 1e-5
    _assert_close(got_live, expected, tol)

    deposit = _host(f"deposit_paths_{ndim}d", implementation)
    start = pos32.copy()
    end = end32.copy()
    expected_edges = np.zeros((*SHAPES[ndim], ndim))
    dead = ~alive
    start[:, dead] = 0.0
    end[:, dead] = 0.0
    charges32 = charges32.copy()
    charges32[dead] = 0.0
    deposit(
        start.astype(np.float64),
        end.astype(np.float64),
        charges32.astype(np.float64),
        expected_edges,
        *_args(ndim, periodic),
    )
    got_edges = np.zeros_like(expected_edges)
    deposit(start, end, charges32, got_edges, *_args(ndim, periodic))
    tol = 1e-13 if implementation == "pyccel" else 1e-5
    _assert_close(got_edges, expected_edges, tol)


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
def test_the_float32_spline_edge_kernels(ndim, periodic, degree, implementation):
    positions, values = _markers(ndim, periodic, seed=6)
    pos32 = positions.astype(np.float32)
    alive = np.isfinite(pos32).all(axis=0)
    rng = np.random.default_rng(7)
    end64 = (
        positions + rng.normal(size=positions.shape) * np.array(SPACING[:ndim])[:, None]
    )
    end32 = end64.astype(np.float32)
    charges = values[0].astype(np.float32)
    charges[~alive] = 0.0
    start32 = pos32.copy()
    end32[:, ~alive] = 0.0
    start32[:, ~alive] = 0.0
    edges = _field(ndim, components=ndim, seed=8)
    args = _args(ndim, periodic, degree=degree)

    gather = _host(f"gather_edges_spline_{ndim}d", implementation)
    live64 = _live(pos32.astype(np.float64), alive)
    expected = np.zeros(live64.shape)
    gather(live64, edges, expected, *args)
    got = np.zeros(expected.shape, dtype=np.float32)
    gather(_live(pos32, alive), edges, got, *args)
    assert got.dtype == np.float32
    tol = 1e-6 if implementation == "pyccel" else 1e-5
    _assert_close(got, expected, tol)

    deposit = _host(f"deposit_paths_spline_{ndim}d", implementation)
    expected_edges = np.zeros((*SHAPES[ndim], ndim))
    deposit(
        start32.astype(np.float64),
        end32.astype(np.float64),
        charges.astype(np.float64),
        expected_edges,
        *args,
    )
    got_edges = np.zeros_like(expected_edges)
    deposit(start32, end32, charges, got_edges, *args)
    tol = 1e-13 if implementation == "pyccel" else 1e-5
    _assert_close(got_edges, expected_edges, tol)


@pytest.mark.parametrize(("ndim", "periodic"), CASES)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("implementation", ["pyccel", "numpy"])
def test_the_float32_form_kernels(ndim, periodic, degree, implementation):
    positions, _ = _markers(ndim, periodic, seed=9)
    pos32 = positions.astype(np.float32)
    rng = np.random.default_rng(10)
    for form in range(1, ndim + 1):
        components = num_components(form, ndim)
        values = rng.normal(size=(components, pos32.shape[1]))
        values[:, ::7] = 0.0
        val32 = values.astype(np.float32)
        args = _args(ndim, periodic, degree=degree, form=form)
        field = _field(ndim, components=components, seed=11 + form)

        scatter = _host(f"scatter_forms_spline_{ndim}d", implementation)
        expected = np.zeros_like(field)
        scatter(pos32.astype(np.float64), val32.astype(np.float64), expected, *args)
        got = np.zeros_like(field)
        scatter(pos32, val32, got, *args)
        tol = 1e-13 if implementation == "pyccel" else 1e-5
        _assert_close(got, expected, tol)

        gather = _host(f"gather_forms_spline_{ndim}d", implementation)
        expected = np.zeros((components, pos32.shape[1]))
        gather(pos32.astype(np.float64), field, expected, *args)
        got = np.zeros(expected.shape, dtype=np.float32)
        gather(pos32, field, got, *args)
        assert got.dtype == np.float32
        tol = 1e-6 if implementation == "pyccel" else 1e-5
        _assert_close(got, expected, tol)


def _spy(monkeypatch, kernel):
    calls = []
    cls = type(kernel)
    original = cls.__call__

    def spy(self, *args, **kwargs):
        if self is kernel:
            calls.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, "__call__", spy)
    return calls


@pytest.mark.parametrize("weighting", [QUADRATIC, CUBIC], ids=lambda w: w.name)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_weightings_keep_float32_markers(monkeypatch, weighting, ndim):
    periodic = (1,) * ndim
    positions, values = _markers(ndim, periodic, seed=12)
    alive = np.isfinite(positions).all(axis=0)
    positions = np.ascontiguousarray(positions[:, alive])
    values = np.ascontiguousarray(values[:, alive])
    pos32 = positions.astype(np.float32)
    val32 = values.astype(np.float32)
    grid = _grid(ndim, periodic)
    kernel = weighting.scatter_kernel(ndim)
    base = getattr(kernel, "kernel", kernel)
    calls = _spy(monkeypatch, base)
    field = np.zeros((*SHAPES[ndim], NCOMP))
    weighting.scatter_block(pos32, val32, field, grid)
    ((given_pos, given_vals, *_),) = calls
    assert given_pos is pos32
    assert given_vals.dtype == np.float32
    assert np.shares_memory(given_vals, val32)

    gather_kernel = weighting.gather_kernel(ndim)
    base_gather = getattr(gather_kernel, "kernel", gather_kernel)
    calls = _spy(monkeypatch, base_gather)
    result = np.zeros((NCOMP, pos32.shape[1]), dtype=np.float32)
    weighting.gather_block(pos32, field, result, grid)
    ((given_pos, _, out, *_),) = calls
    assert given_pos is pos32
    assert out is result
    assert result.dtype == np.float32


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_spline_form_weightings_keep_float32_markers(monkeypatch, degree, ndim):
    shape = splines(degree)
    weightings = [(shape.cells, 1)]
    if ndim == 3:
        weightings.append((shape.faces, 3))
    periodic = (1,) * ndim
    grid = _grid(ndim, periodic)
    for weighting, components in weightings:
        positions, values = _markers(ndim, periodic, seed=16)
        alive = np.isfinite(positions).all(axis=0)
        pos32 = _live(positions.astype(np.float32), alive)
        val32 = np.ascontiguousarray(values[:components, alive].astype(np.float32))
        kernel = weighting.scatter_kernel(ndim)
        base = getattr(kernel, "kernel", kernel)
        calls = _spy(monkeypatch, base)
        field = np.zeros((*SHAPES[ndim], components))
        weighting.scatter_block(pos32, val32, field, grid)
        ((given_pos, given_vals, *_),) = calls
        assert given_pos is pos32
        assert given_vals.dtype == np.float32
        assert np.shares_memory(given_vals, val32)
        assert np.any(field != 0.0)

        gather_kernel = weighting.gather_kernel(ndim)
        base_gather = getattr(gather_kernel, "kernel", gather_kernel)
        calls = _spy(monkeypatch, base_gather)
        result = np.zeros((components, pos32.shape[1]), dtype=np.float32)
        weighting.gather_block(pos32, field, result, grid)
        ((given_pos, _, out, *_),) = calls
        assert given_pos is pos32
        assert out is result
        assert result.dtype == np.float32


@pytest.mark.parametrize(
    "weighting", [WHITNEY, QUADRATIC_EDGES, CUBIC_EDGES], ids=lambda w: w.name
)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_edge_weightings_keep_float32_markers(monkeypatch, weighting, ndim):
    periodic = (1,) * ndim
    positions, values = _markers(ndim, periodic, seed=13)
    alive = np.isfinite(positions).all(axis=0)
    start = np.ascontiguousarray(positions[:, alive])
    end = start + 0.1
    charges = np.ascontiguousarray(values[0, alive])
    start32 = start.astype(np.float32)
    end32 = end.astype(np.float32)
    charges32 = charges.astype(np.float32)
    grid = _grid(ndim, periodic)
    edges = np.zeros((*SHAPES[ndim], ndim))

    gather_kernel = weighting.gather_kernel(ndim)
    base = getattr(gather_kernel, "kernel", gather_kernel)
    calls = _spy(monkeypatch, base)
    result = np.zeros(start32.shape, dtype=np.float32)
    weighting.gather_block(start32, edges, result, grid)
    ((given_pos, _, out, *_),) = calls
    assert given_pos is start32
    assert out is result

    deposit_kernel = weighting.deposit_paths_kernel(ndim)
    base_deposit = getattr(deposit_kernel, "kernel", deposit_kernel)
    calls = _spy(monkeypatch, base_deposit)
    weighting.deposit_paths_block(start32, end32, charges32, edges, grid)
    ((given_start, given_end, given_q, *_),) = calls
    assert given_start is start32
    assert given_end is end32
    assert given_q.dtype == np.float32
    assert np.shares_memory(given_q, charges32) or given_q.base is not None


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_mixed_marker_types_are_copied_to_float64(monkeypatch, ndim):
    periodic = (1,) * ndim
    positions, values = _markers(ndim, periodic, seed=14)
    alive = np.isfinite(positions).all(axis=0)
    pos32 = np.ascontiguousarray(positions[:, alive].astype(np.float32))
    val64 = np.ascontiguousarray(values[:, alive])
    grid = _grid(ndim, periodic)
    kernel = QUADRATIC.scatter_kernel(ndim)
    calls = _spy(monkeypatch, kernel)
    field = np.zeros((*SHAPES[ndim], NCOMP))
    QUADRATIC.scatter_block(pos32, val64, field, grid)
    ((given_pos, given_vals, *_),) = calls
    assert given_pos.dtype == np.float64
    assert given_vals.dtype == np.float64
    np.testing.assert_allclose(field.sum(), val64.sum(), rtol=1e-12)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_pyccel_kernels_refuse_mixed_marker_types(ndim):
    positions, values = _markers(ndim, (1,) * ndim, seed=15)
    pos32 = positions.astype(np.float32)
    alive = np.isfinite(pos32).all(axis=0)
    pos32 = _live(pos32, alive)
    args = _args(ndim, (1,) * ndim)
    for kind in ("quadratic", "spline"):
        name = f"gather_{kind}_{ndim}d"
        run = KERNELS[name].host_kernel.kernel
        if not run.available("pyccel"):
            skip = True
        else:
            skip = False
        if skip:
            pytest.skip(f"no pyccel version of {name}")
        field = _field(ndim)
        result = np.zeros((NCOMP, pos32.shape[1]))
        with pytest.raises(TypeError):
            run.get("pyccel")(
                pos32, field, result, *args, *((3,) if kind == "spline" else ())
            )
