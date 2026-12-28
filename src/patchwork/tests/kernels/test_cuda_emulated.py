"""The CUDA kernels' arithmetic, checked on the CPU without a GPU.

Each kernel body is compiled as C++ with the CUDA builtins stubbed and called
once per thread index, serially (atomics are then plain additions).  The
results are compared with patchwork's CPU kernels, including periodic axes and
markers outside the grid.  This checks the indexing and weights, not the
concurrency; the GPU tests in ``test_cuda_kernels.py`` cover a real launch.
Skipped without a C++ compiler.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest

import patchwork
from patchwork import LINEAR, QUADRATIC, BlockGrid
from patchwork.kernels.catalog import KERNELS

COMPILER = shutil.which("c++")
# the directory containing the patchwork package, for #include "patchwork/..."
SOURCE_ROOT = Path(patchwork.__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")

STUBS = r"""
#include <cmath>
#include <cstdio>
using std::floor;
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
struct dim3_ { unsigned x, y, z; };
static dim3_ threadIdx, blockDim, blockIdx, gridDim;
#define __shared__
inline void __syncthreads() {} // every emulated block has one thread
float block_field[12288];
double block_memory[6144];
static long long float_atomic_calls = 0;
inline double atomicAdd(double* p, double v) { double o = *p; *p += v; return o; }
inline float atomicAdd(float* p, float v) { ++float_atomic_calls; float o = *p; *p += v; return o; }
inline int atomicAdd(int* p, int v) { int o = *p; *p += v; return o; }
inline unsigned atomicAdd(unsigned* p, unsigned v) { unsigned o = *p; *p += v; return o; }
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) { unsigned long long o = *p; *p += v; return o; }
inline double __longlong_as_double(long long) { return 0; }
inline long long __double_as_longlong(double) { return 0; }
inline unsigned long long atomicCAS(unsigned long long* p, unsigned long long compare, unsigned long long v) { unsigned long long o = *p; if (o == compare) *p = v; return o; }
// warp operations: every emulated thread is a warp of its own (a group of one lane)
inline unsigned __match_any_sync(unsigned, unsigned long long) { return 1u << (threadIdx.x & 31); }
inline double __shfl_sync(unsigned, double v, int) { return v; }
inline double __shfl_xor_sync(unsigned, double v, int) { return v; }
inline float __shfl_sync(unsigned, float v, int) { return v; }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline int __ffs(unsigned v) { return __builtin_ffs((int)v); }
"""


#: The C type of each array dtype: masks are ``char`` arrays on the GPU.
C_TYPES = {"f": "double", "b": "char", "i": "long long"}


def _c_type(array):
    """The C type of ``array``'s elements (``int`` for int32, e.g. stencil row maps)."""
    if array.dtype == np.int32:
        return "int"
    if array.dtype == np.float32:
        return "float"
    return C_TYPES[array.dtype.kind]


def _c_array(name, values):
    values = np.asarray(values)
    if values.dtype.kind == "f":
        flat = ", ".join(
            "NAN" if np.isnan(v) else repr(float(v)) for v in np.ravel(values)
        )
    else:
        flat = ", ".join(str(int(v)) for v in np.ravel(values))
    return f"static {_c_type(values)} {name}[] = {{{flat}}};\n"


def _view(name, array, ndim):
    shape = ", ".join(str(n) for n in array.shape)
    strides = ", ".join(str(s // array.itemsize) for s in array.strides)
    c_type = _c_type(array)
    return (
        f"Array{ndim}D<{c_type}> {name}_view{{{name}, {{{shape}}}, {{{strides}}}}};\n"
    )


def _run(tmp_path, kernel, arrays, views, call, outputs, count_float_atomics=False):
    """Compile `kernel` with a main that calls it for each thread and prints `outputs`."""
    n_threads, call = call
    body = "".join(_c_array(name, a) for name, a in arrays.items())
    body += f"int main() {{ blockDim.x = 1; gridDim.x = {n_threads};\n"
    body += "".join(_view(name, arrays[name], ndim) for name, ndim in views.items())
    body += (
        f"for (long long t = 0; t < {n_threads}; ++t) "
        f"{{ blockIdx.x = (unsigned)t; {call}; }}\n"
    )
    body += "".join(
        f"for (long long i = 0; i < {arrays[name].size}; ++i) "
        f'printf("%.17g\\n", (double){name}[i]);\n'
        for name in outputs
    )
    if count_float_atomics:
        body += 'printf("COUNTER %lld\\n", float_atomic_calls);\n'
    body += "return 0; }\n"
    source = tmp_path / "kernel.cpp"
    exe = tmp_path / "kernel"
    source.write_text(STUBS + kernel.source.replace('extern "C"', "") + body)
    subprocess.run(
        [
            COMPILER,
            "-std=c++17",
            "-O1",
            f"-I{xp.cuda.cuda_include_dir()}",
            f"-I{SOURCE_ROOT}",  # patchwork/kernels/linear_cell.cuh
            str(source),
            "-o",
            str(exe),
        ],
        check=True,
    )
    printed = subprocess.run(
        [str(exe)], capture_output=True, text=True, check=True
    ).stdout
    counter = None
    if count_float_atomics:
        lines = printed.splitlines()
        assert lines[-1].startswith("COUNTER ")
        counter = int(lines[-1].split()[1])
        printed = "\n".join(lines[:-1])
    values = np.array([float(v) for v in printed.split()])
    results, start = [], 0
    for name in outputs:
        size = arrays[name].size
        results.append(values[start : start + size].reshape(arrays[name].shape))
        start += size
    if count_float_atomics:
        return results, counter
    return results


@pytest.mark.parametrize("periodic", [0, 1])
@pytest.mark.parametrize("nx", [5, 65, 256])
def test_1d_deposit_grid_stride_and_zero_weights(tmp_path, nx, periodic):
    """Blocks process multiple markers and skip invalid inactive positions."""
    from patchwork.kernels.scatter_linear_1d.scatter_linear_1d_numpy import (
        scatter_linear_1d,
    )

    rng = np.random.default_rng(12)
    positions = rng.uniform(-0.1, 1.1, 517)
    values = rng.normal(size=positions.size)
    values[::3] = 0.0
    positions[::3] = np.nan
    initial = rng.normal(size=nx)
    expected = initial.copy()
    active = values != 0.0
    scatter_linear_1d(
        positions[active], values[active], expected, 0.0, 1.0 / nx, nx, periodic
    )
    (actual,) = _run(
        tmp_path,
        KERNELS["scatter_linear_1d"].cuda_kernel,
        {"positions": positions, "values": values, "field": initial},
        {"positions": 1, "values": 1, "field": 1},
        (
            7,
            "scatter_linear_1d(positions_view, values_view, field_view, "
            f"0.0, {1.0 / nx!r}, {nx}, {periodic})",
        ),
        ["field"],
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert np.sum(actual - initial) == pytest.approx(np.sum(values))


def _grid_case(seed):
    rng = np.random.default_rng(seed)
    nx, ny, ncomp, n = 9, 7, 2, 300
    lower, spacing = np.array([0.0, -1.0]), np.array([0.25, 0.5])
    upper = lower + spacing * np.array([nx, ny])
    # component-major (2, N); some points outside the grid
    points = rng.uniform(lower - 0.3, upper + 0.3, (n, 2)).T.copy()
    return {
        "nx": nx,
        "ny": ny,
        "ncomp": ncomp,
        "n": n,
        "lower": lower,
        "spacing": spacing,
        "points": points,
        "values": rng.normal(size=(ncomp, n)),
        "field": rng.normal(size=(nx, ny, ncomp)),
    }


def _block(case, periodic):
    return BlockGrid.from_geometry(
        case["lower"], case["spacing"], (case["nx"], case["ny"]), periodic
    )


def _geometry_args(case, periodic):
    lo, sp = (float(v) for v in case["lower"]), (float(v) for v in case["spacing"])
    lo, sp = list(lo), list(sp)
    return (
        f"{lo[0]!r}, {lo[1]!r}, {sp[0]!r}, {sp[1]!r}, {case['nx']}, {case['ny']}, "
        f"{int(periodic[0])}, {int(periodic[1])}"
    )


@pytest.mark.parametrize(
    "periodic", [(False, False, False), (True, False, True), (True, True, True)]
)
def test_scatter_linear_3d_matches_cpu_kernel(tmp_path, periodic):
    rng = np.random.default_rng(7)
    n, shape, ncomp = 200, (5, 4, 6), 2
    lower, spacing = np.array([0.0, -1.0, 2.0]), np.array([0.25, 0.5, 0.1])
    upper = lower + spacing * np.array(shape)
    # component-major (3, N); some points outside the grid
    points = rng.uniform(lower - 0.2, upper + 0.2, (n, 3)).T.copy()
    values = rng.normal(size=(ncomp, n))
    expected = np.zeros((*shape, ncomp))
    with xp.kernels.use_host_kernel_implementation("numpy"):  # the CPU reference
        LINEAR.scatter_block(
            points,
            values,
            expected,
            BlockGrid.from_geometry(lower, spacing, shape, periodic),
        )
    arrays = {
        "positions": points,
        "values": values,
        "field": np.zeros((int(np.prod(shape)), ncomp)),
    }
    geometry = ", ".join(
        [repr(float(v)) for v in lower]
        + [repr(float(v)) for v in spacing]
        + [str(v) for v in shape]
        + [str(int(p)) for p in periodic]
    )
    call = (
        n,
        f"scatter_linear_3d(positions_view, values_view, field_view, {geometry})",
    )
    (result,) = _run(
        tmp_path,
        KERNELS["scatter_linear_3d"].cuda_kernel,
        arrays,
        {"positions": 2, "values": 2, "field": 2},
        call,
        ["field"],
    )
    np.testing.assert_allclose(
        result.reshape(expected.shape), expected, rtol=1e-12, atol=1e-12
    )
    assert np.isclose(result.sum(), values.sum())  # charge is conserved


PERIODIC = [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("periodic", PERIODIC)
def test_scatter_linear_2d_matches_cpu_kernel(tmp_path, periodic):
    case = _grid_case(1)
    expected = np.zeros_like(case["field"])
    LINEAR.scatter_block(
        case["points"], case["values"], expected, _block(case, periodic)
    )
    arrays = {
        "positions": case["points"],
        "values": case["values"],
        "field": np.zeros_like(case["field"]),
    }
    call = (
        case["n"],
        "scatter_linear_2d(positions_view, values_view, field_view, "
        + _geometry_args(case, periodic)
        + ")",
    )
    (result,) = _run(
        tmp_path,
        KERNELS["scatter_linear_2d"].cuda_kernel,
        arrays,
        {"positions": 2, "values": 2, "field": 3},
        call,
        ["field"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("periodic", PERIODIC)
def test_gather_linear_2d_matches_cpu_kernel(tmp_path, periodic):
    case = _grid_case(2)
    expected = np.zeros((case["ncomp"], case["n"]))  # (components, N)
    LINEAR.gather_block(case["points"], case["field"], expected, _block(case, periodic))
    arrays = {
        "positions": case["points"],
        "field": case["field"],
        "result": np.zeros_like(expected),
    }
    call = (
        case["n"],
        "gather_linear_2d(positions_view, field_view, result_view, "
        + _geometry_args(case, periodic)
        + ")",
    )
    (result,) = _run(
        tmp_path,
        KERNELS["gather_linear_2d"].cuda_kernel,
        arrays,
        {"positions": 2, "field": 3, "result": 2},
        call,
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)


def test_gather_linear_1d_matches_cpu_kernel(tmp_path):
    rng = np.random.default_rng(4)
    n, nx, ncomp = 250, 11, 2
    lower, dx = -0.5, 0.2
    points = rng.uniform(lower - 0.4, lower + nx * dx + 0.4, (1, n))  # some outside
    field = rng.normal(size=(nx, ncomp))
    expected = np.zeros((ncomp, n))  # (components, N)
    LINEAR.gather_block(
        points, field, expected, BlockGrid.from_geometry((lower,), (dx,), (nx,))
    )
    arrays = {"positions": points, "field": field, "result": np.zeros_like(expected)}
    call = (
        n,
        (
            f"gather_linear_1d(positions_view, field_view, result_view, {lower!r}, "
            f"{dx!r}, {nx}, 0)"
        ),
    )
    (result,) = _run(
        tmp_path,
        KERNELS["gather_linear_1d"].cuda_kernel,
        arrays,
        {"positions": 2, "field": 2, "result": 2},
        call,
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    "periodic", [(False, False, False), (True, False, True), (True, True, True)]
)
def test_gather_linear_3d_matches_cpu_kernel(tmp_path, periodic):
    rng = np.random.default_rng(6)
    n, shape, ncomp = 200, (5, 4, 6), 3
    lower, spacing = np.array([0.0, -1.0, 2.0]), np.array([0.25, 0.5, 0.1])
    upper = lower + spacing * np.array(shape)
    points = rng.uniform(lower - 0.2, upper + 0.2, (n, 3)).T.copy()  # (3, N)
    field = rng.normal(size=(*shape, ncomp))
    expected = np.zeros((ncomp, n))  # (components, N)
    LINEAR.gather_block(
        points,
        field,
        expected,
        BlockGrid.from_geometry(lower, spacing, shape, periodic),
    )
    flat = np.ascontiguousarray(field.reshape(-1, ncomp))
    arrays = {"positions": points, "field": flat, "result": np.zeros_like(expected)}
    geometry = ", ".join(
        [repr(float(v)) for v in lower]
        + [repr(float(v)) for v in spacing]
        + [str(v) for v in shape]
        + [str(int(p)) for p in periodic]
    )
    call = (n, f"gather_linear_3d(positions_view, field_view, result_view, {geometry})")
    (result,) = _run(
        tmp_path,
        KERNELS["gather_linear_3d"].cuda_kernel,
        arrays,
        {"positions": 2, "field": 2, "result": 2},
        call,
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)


QUADRATIC_CASES = [
    (1, (False,)),
    (1, (True,)),
    (2, (False, False)),
    (2, (True, False)),
    (2, (True, True)),
    (3, (False, False, False)),
    (3, (True, False, True)),
    (3, (True, True, True)),
]


def _quadratic_case(ndim, seed):
    """A grid of ``ndim`` axes, two components and markers partly outside it."""
    rng = np.random.default_rng(seed)
    shape, ncomp, n = (6, 5, 4)[:ndim], 2, 150
    lower = np.array([0.0, -1.0, 2.0])[:ndim]
    spacing = np.array([0.25, 0.5, 0.1])[:ndim]
    upper = lower + spacing * np.array(shape)
    points = rng.uniform(lower - 0.3, upper + 0.3, (n, ndim)).T.copy()  # (ndim, N)
    geometry = ", ".join(
        [repr(float(v)) for v in lower]
        + [repr(float(v)) for v in spacing]
        + [str(v) for v in shape]
    )
    return {
        "shape": shape,
        "ncomp": ncomp,
        "n": n,
        "lower": lower,
        "spacing": spacing,
        "points": points,
        "values": rng.normal(size=(ncomp, n)),
        "field": rng.normal(size=(*shape, ncomp)),
        "geometry": geometry,
    }


@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES)
def test_scatter_quadratic_matches_cpu_kernel(tmp_path, ndim, periodic):
    case = _quadratic_case(ndim, 8)
    case["values"][:, ::7] = 0.0
    case["points"][:, ::7] = np.nan  # dead markers may sit anywhere
    grid = BlockGrid.from_geometry(
        case["lower"], case["spacing"], case["shape"], periodic
    )
    expected = np.zeros_like(case["field"])
    with xp.kernels.use_host_kernel_implementation("numpy"):  # the CPU reference
        QUADRATIC.scatter_block(case["points"], case["values"], expected, grid)
    name = f"scatter_quadratic_{ndim}d"
    flags = ", ".join(str(int(p)) for p in periodic)
    call = (
        case["n"],
        f"{name}(positions_view, values_view, field_view, {case['geometry']}, {flags})",
    )
    (result,) = _run(
        tmp_path,
        KERNELS[name].cuda_kernel,
        {
            "positions": case["points"],
            "values": case["values"],
            "field": np.zeros_like(case["field"]),
        },
        {"positions": 2, "values": 2, "field": ndim + 1},
        call,
        ["field"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(  # all the charge is on the grid
        result.reshape(-1, case["ncomp"]).sum(axis=0), case["values"].sum(axis=1)
    )


@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES)
def test_gather_quadratic_matches_cpu_kernel(tmp_path, ndim, periodic):
    case = _quadratic_case(ndim, 9)
    grid = BlockGrid.from_geometry(
        case["lower"], case["spacing"], case["shape"], periodic
    )
    expected = np.zeros((case["ncomp"], case["n"]))  # (components, N)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        QUADRATIC.gather_block(case["points"], case["field"], expected, grid)
    name = f"gather_quadratic_{ndim}d"
    flags = ", ".join(str(int(p)) for p in periodic)
    call = (
        case["n"],
        f"{name}(positions_view, field_view, result_view, {case['geometry']}, {flags})",
    )
    (result,) = _run(
        tmp_path,
        KERNELS[name].cuda_kernel,
        {
            "positions": case["points"],
            "field": case["field"],
            "result": np.zeros_like(expected),
        },
        {"positions": 2, "field": ndim + 1, "result": 2},
        call,
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)


EDGE_CASES = [
    (ndim, periodic)
    for ndim in (1, 2, 3)
    for periodic in [(0,) * ndim, (1,) * ndim, (1, 0, 1)[:ndim]]
]


def _edge_case(ndim, periodic, seed):
    from patchwork import WHITNEY

    rng = np.random.default_rng(seed)
    shape = (5, 4, 3)[:ndim]
    lower = rng.uniform(-1.0, 1.0, ndim)
    spacing = rng.uniform(0.2, 0.6, ndim)
    grid = BlockGrid.from_geometry(lower, spacing, shape, periodic)
    upper = lower + spacing * (np.array(shape) - 1)
    start = rng.uniform(lower - 0.3, upper + 0.3, (60, ndim)).T.copy()
    end = start + rng.normal(0.0, 0.8, start.shape)
    charges = rng.normal(size=60)
    charges[::9] = 0.0
    start[:, ::9] = np.nan  # dead paths: skipped without reading the position
    geometry = ", ".join(
        [repr(float(v)) for v in lower]
        + [repr(float(v)) for v in spacing]
        + [str(v) for v in shape]
        + [str(int(p)) for p in periodic]
    )
    return WHITNEY, grid, shape, start, end, charges, geometry


@pytest.mark.parametrize(("ndim", "periodic"), EDGE_CASES)
def test_deposit_paths_matches_cpu_kernel(tmp_path, ndim, periodic):
    whitney, grid, shape, start, end, charges, geometry = _edge_case(ndim, periodic, 21)
    expected = np.zeros((*shape, ndim))
    with xp.kernels.use_host_kernel_implementation("numpy"):
        whitney.deposit_paths_block(start, end, charges, expected, grid)
    name = f"deposit_paths_{ndim}d"
    (result,) = _run(
        tmp_path,
        KERNELS[name].cuda_kernel,
        {
            "start": start,
            "end": end,
            "charges": charges,
            "edges": np.zeros((*shape, ndim)),
        },
        {"start": 2, "end": 2, "charges": 1, "edges": ndim + 1},
        (
            charges.size,
            f"{name}(start_view, end_view, charges_view, edges_view, {geometry})",
        ),
        ["edges"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(("ndim", "periodic"), EDGE_CASES)
def test_gather_edges_matches_cpu_kernel(tmp_path, ndim, periodic):
    whitney, grid, shape, _, points, _, geometry = _edge_case(ndim, periodic, 22)
    edges = np.random.default_rng(23).normal(size=(*shape, ndim))
    expected = np.zeros(points.shape)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        whitney.gather_block(points, edges, expected, grid)
    name = f"gather_edges_{ndim}d"
    (result,) = _run(
        tmp_path,
        KERNELS[name].cuda_kernel,
        {"positions": points, "edges": edges, "result": np.zeros(points.shape)},
        {"positions": 2, "edges": ndim + 1, "result": 2},
        (
            points.shape[1],
            f"{name}(positions_view, edges_view, result_view, {geometry})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("degree", [0, 3])
@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES[::2])
def test_spline_kernels_match_cpu_kernels(tmp_path, ndim, periodic, degree):
    case = _quadratic_case(ndim, 10 + degree)
    case["values"][:, ::7] = 0.0
    case["points"][:, ::7] = np.nan  # dead markers may sit anywhere
    grid = BlockGrid.from_geometry(
        case["lower"], case["spacing"], case["shape"], periodic
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    scatter = f"scatter_spline_{ndim}d"
    expected = np.zeros_like(case["field"])
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[scatter](
            case["points"], case["values"], expected, *grid.geometry, degree
        )
    (result,) = _run(
        tmp_path,
        KERNELS[scatter].cuda_kernel,
        {
            "positions": case["points"],
            "values": case["values"],
            "field": np.zeros_like(case["field"]),
        },
        {"positions": 2, "values": 2, "field": ndim + 1},
        (
            case["n"],
            f"{scatter}(positions_view, values_view, field_view, "
            f"{case['geometry']}, {flags}, {degree})",
        ),
        ["field"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    alive = ~np.isnan(case["points"][0])
    points = case["points"][:, alive].copy()
    gather = f"gather_spline_{ndim}d"
    expected = np.zeros((case["ncomp"], points.shape[1]))
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[gather](points, case["field"], expected, *grid.geometry, degree)
    (result,) = _run(
        tmp_path,
        KERNELS[gather].cuda_kernel,
        {
            "positions": points,
            "field": case["field"],
            "result": np.zeros_like(expected),
        },
        {"positions": 2, "field": ndim + 1, "result": 2},
        (
            points.shape[1],
            f"{gather}(positions_view, field_view, result_view, "
            f"{case['geometry']}, {flags}, {degree})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES[::2])
def test_spline_edge_kernels_match_cpu_kernels(tmp_path, ndim, periodic, degree):
    case = _quadratic_case(ndim, 20 + degree)
    rng = np.random.default_rng(degree)
    grid = BlockGrid.from_geometry(
        case["lower"], case["spacing"], case["shape"], periodic
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    start = case["points"]
    end = start + rng.normal(scale=3 * case["spacing"][:, None], size=start.shape)
    charges = case["values"][0].copy()
    charges[::7] = 0.0
    edges_shape = (*case["shape"], ndim)
    deposit = f"deposit_paths_spline_{ndim}d"
    expected = np.zeros(edges_shape)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[deposit](start, end, charges, expected, *grid.geometry, degree)
    (result,) = _run(
        tmp_path,
        KERNELS[deposit].cuda_kernel,
        {
            "start": start,
            "end": end,
            "charges": charges,
            "edges": np.zeros(edges_shape),
        },
        {"start": 2, "end": 2, "charges": 1, "edges": ndim + 1},
        (
            case["n"],
            f"{deposit}(start_view, end_view, charges_view, edges_view, "
            f"{case['geometry']}, {flags}, {degree})",
        ),
        ["edges"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    gather = f"gather_edges_spline_{ndim}d"
    edges = rng.normal(size=edges_shape)
    expected = np.zeros_like(start)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[gather](start, edges, expected, *grid.geometry, degree)
    (result,) = _run(
        tmp_path,
        KERNELS[gather].cuda_kernel,
        {"positions": start, "edges": edges, "result": np.zeros_like(start)},
        {"positions": 2, "edges": ndim + 1, "result": 2},
        (
            case["n"],
            f"{gather}(positions_view, edges_view, result_view, "
            f"{case['geometry']}, {flags}, {degree})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("degree", [1, 3])
@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES[::2])
def test_spline_form_kernels_match_cpu_kernels(tmp_path, ndim, periodic, degree):
    from patchwork.kernels.spline_forms import num_components

    case = _quadratic_case(ndim, 30 + degree)
    rng = np.random.default_rng(degree)
    grid = BlockGrid.from_geometry(
        case["lower"], case["spacing"], case["shape"], periodic
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    for form in range(1, ndim + 1):
        components = num_components(form, ndim)
        values = rng.normal(size=(components, case["n"]))
        values[:, ::7] = 0.0
        field_shape = (*case["shape"], components)
        scatter = f"scatter_forms_spline_{ndim}d"
        expected = np.zeros(field_shape)
        with xp.kernels.use_host_kernel_implementation("numpy"):
            KERNELS[scatter](
                case["points"], values, expected, *grid.geometry, degree, form
            )
        (result,) = _run(
            tmp_path,
            KERNELS[scatter].cuda_kernel,
            {
                "positions": case["points"],
                "values": values,
                "field": np.zeros(field_shape),
            },
            {"positions": 2, "values": 2, "field": ndim + 1},
            (
                case["n"],
                f"{scatter}(positions_view, values_view, field_view, "
                f"{case['geometry']}, {flags}, {degree}, {form})",
            ),
            ["field"],
        )
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
        gather = f"gather_forms_spline_{ndim}d"
        field = rng.normal(size=field_shape)
        expected = np.zeros_like(values)
        with xp.kernels.use_host_kernel_implementation("numpy"):
            KERNELS[gather](
                case["points"], field, expected, *grid.geometry, degree, form
            )
        (result,) = _run(
            tmp_path,
            KERNELS[gather].cuda_kernel,
            {
                "positions": case["points"],
                "field": field,
                "result": np.zeros_like(values),
            },
            {"positions": 2, "field": ndim + 1, "result": 2},
            (
                case["n"],
                f"{gather}(positions_view, field_view, result_view, "
                f"{case['geometry']}, {flags}, {degree}, {form})",
            ),
            ["result"],
        )
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_clamped_axes_in_the_cuda_spline_kernels(tmp_path, ndim, degree):
    """Boundary code 2 (clamped knots): node deposit and path deposit against NumPy."""
    case = _quadratic_case(ndim, 40 + degree)
    codes = (2, 1, 2)[:ndim]
    geometry = case["geometry"] + ", " + ", ".join(str(c) for c in codes)
    size = tuple(
        n + (degree - 1 if c == 2 else 0)
        for n, c in zip(case["shape"], codes, strict=True)
    )
    arguments = (*case["lower"], *case["spacing"], *case["shape"], *codes, degree)
    scatter = f"scatter_spline_{ndim}d"
    expected = np.zeros((*size, case["ncomp"]))
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[scatter](case["points"], case["values"], expected, *arguments)
    (result,) = _run(
        tmp_path,
        KERNELS[scatter].cuda_kernel,
        {
            "positions": case["points"],
            "values": case["values"],
            "field": np.zeros_like(expected),
        },
        {"positions": 2, "values": 2, "field": ndim + 1},
        (
            case["n"],
            f"{scatter}(positions_view, values_view, field_view, {geometry}, {degree})",
        ),
        ["field"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

    rng = np.random.default_rng(degree)
    end = case["points"] + rng.normal(
        scale=3 * case["spacing"][:, None], size=case["points"].shape
    )
    charges = case["values"][0].copy()
    deposit = f"deposit_paths_spline_{ndim}d"
    expected = np.zeros((*size, ndim))
    with xp.kernels.use_host_kernel_implementation("numpy"):
        KERNELS[deposit](case["points"], end, charges, expected, *arguments)
    (result,) = _run(
        tmp_path,
        KERNELS[deposit].cuda_kernel,
        {
            "start": case["points"],
            "end": end,
            "charges": charges,
            "edges": np.zeros_like(expected),
        },
        {"start": 2, "end": 2, "charges": 1, "edges": ndim + 1},
        (
            case["n"],
            f"{deposit}(start_view, end_view, charges_view, edges_view, "
            f"{geometry}, {degree})",
        ),
        ["edges"],
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("ndim", "periodic"),
    [
        (2, (0, 0)),
        (2, (1, 0)),
        (2, (1, 1)),
        (3, (0, 0, 0)),
        (3, (0, 1, 1)),
        (3, (1, 1, 1)),
    ],
)
def test_the_float32_linear_deposits_agree_with_the_pyccel_ones(
    tmp_path, ndim, periodic
):
    """The CUDA float instance (float arithmetic) against Pyccel's (double arithmetic)."""
    rng = np.random.default_rng(9)
    n, ncomp = 300, 2
    shape = (9, 7) if ndim == 2 else (5, 4, 6)
    lower = np.array([0.0, -1.0, 2.0])[:ndim]
    spacing = np.array([0.25, 0.5, 0.1])[:ndim]
    upper = lower + spacing * np.array(shape)
    points = np.ascontiguousarray(
        rng.uniform(lower - 0.3, upper + 0.3, (n, ndim)).T, dtype=np.float32
    )
    values = rng.normal(size=(ncomp, n)).astype(np.float32)
    values[:, ::5] = 0.0
    nodes = (int(np.prod(shape)), ncomp) if ndim == 3 else (*shape, ncomp)
    geometry = (
        *(float(v) for v in lower),
        *(float(v) for v in spacing),
        *shape,
        *(int(p) for p in periodic),
    )
    name = f"scatter_linear_{ndim}d"
    expected = np.zeros(nodes)
    KERNELS[name].host_kernel.kernel.get("pyccel")(points, values, expected, *geometry)
    arrays = {"positions": points, "values": values, "field": np.zeros(nodes)}
    call = (
        n,
        f"{name}(positions_view, values_view, field_view, "
        + ", ".join(repr(v) for v in geometry)
        + ")",
    )
    (result,) = _run(
        tmp_path,
        KERNELS[name].cuda_kernel,
        arrays,
        {"positions": 2, "values": 2, "field": len(nodes)},
        call,
        ["field"],
    )
    scale = np.abs(expected).max()
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5 * scale)
    assert not np.array_equal(result, expected)  # float arithmetic, not double


@pytest.mark.parametrize(
    ("ndim", "shape", "above"),
    [
        (2, (96, 64), (97, 64)),
        (3, (16, 16, 24), (16, 16, 25)),
    ],
)
def test_the_shared_memory_limit_uses_shared_at_12288_and_fallback_above(
    tmp_path, ndim, shape, above
):
    """Float32 deposits use float shared atomics at exactly 12288 values, not above."""
    rng = np.random.default_rng(11)
    n, ncomp = 50, 2
    lower = np.array([0.0, -1.0, 2.0])[:ndim]
    spacing = np.array([0.25, 0.5, 0.1])[:ndim]
    name = f"scatter_linear_{ndim}d"
    template = KERNELS[name].cuda_kernel
    assert "#define PATCHWORK_SHARED_FLOAT_VALUES 12288" in template.source
    for grid_shape, shared in ((shape, True), (above, False)):
        periodic = (1,) * ndim
        upper = lower + spacing * np.array(grid_shape)
        points = np.ascontiguousarray(
            rng.uniform(lower, upper, (n, ndim)).T, dtype=np.float32
        )
        values = rng.normal(size=(ncomp, n)).astype(np.float32)
        geometry = (
            *(float(v) for v in lower),
            *(float(v) for v in spacing),
            *grid_shape,
            *(int(p) for p in periodic),
        )
        nodes = (int(np.prod(grid_shape)), ncomp) if ndim == 3 else (*grid_shape, ncomp)
        assert ((int(np.prod(grid_shape)) * ncomp) == 12288) == shared
        expected = np.zeros(nodes)
        KERNELS[name].host_kernel.kernel.get("numpy")(
            points, values, expected, *geometry
        )
        arrays = {"positions": points, "values": values, "field": np.zeros(nodes)}
        call = (
            n,
            f"{name}(positions_view, values_view, field_view, "
            + ", ".join(repr(v) for v in geometry)
            + ")",
        )
        (result,), float_calls = _run(
            tmp_path,
            template,
            arrays,
            {"positions": 2, "values": 2, "field": 3 if ndim == 2 else 2},
            call,
            ["field"],
            count_float_atomics=True,
        )
        scale = np.abs(expected).max()
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-5 * scale)
        if shared:
            assert float_calls > 0
        else:
            assert float_calls == 0


def _scale_of(expected):
    return max(float(np.abs(expected).max()), 1.0)


def _live_columns(array, mask):
    """Return the selected columns in a fresh C-ordered array (natural strides)."""
    out = np.empty((array.shape[0], int(mask.sum())), dtype=array.dtype, order="C")
    out[...] = array[:, mask]
    return out


@pytest.mark.slow
@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES)
def test_the_float32_quadratic_kernels_agree_with_pyccel(tmp_path, ndim, periodic):
    case = _quadratic_case(ndim, 60)
    points = case["points"].astype(np.float32)
    values = case["values"].astype(np.float32)
    values[:, ::7] = 0.0
    points[:, ::7] = np.nan  # dead markers may sit anywhere
    geometry = ", ".join(
        [repr(float(v)) for v in case["lower"]]
        + [repr(float(v)) for v in case["spacing"]]
        + [str(v) for v in case["shape"]]
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    scatter = f"scatter_quadratic_{ndim}d"
    expected = np.zeros_like(case["field"])
    args = (
        *case["lower"],
        *case["spacing"],
        *case["shape"],
        *(int(p) for p in periodic),
    )
    KERNELS[scatter].host_kernel.kernel.get("pyccel")(points, values, expected, *args)
    (result,) = _run(
        tmp_path,
        KERNELS[scatter].cuda_kernel,
        {"positions": points, "values": values, "field": np.zeros_like(case["field"])},
        {"positions": 2, "values": 2, "field": ndim + 1},
        (
            case["n"],
            f"{scatter}(positions_view, values_view, field_view, {geometry}, {flags})",
        ),
        ["field"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    assert not np.array_equal(result, expected)  # float arithmetic, not double

    alive = ~np.isnan(points[0])
    points = _live_columns(points, alive)
    gather = f"gather_quadratic_{ndim}d"
    expected = np.zeros((case["ncomp"], points.shape[1]), dtype=np.float32)
    KERNELS[gather].host_kernel.kernel.get("pyccel")(
        points, case["field"], expected, *args
    )
    (result,) = _run(
        tmp_path,
        KERNELS[gather].cuda_kernel,
        {
            "positions": points,
            "field": case["field"],
            "result": np.zeros_like(expected),
        },
        {"positions": 2, "field": ndim + 1, "result": 2},
        (
            points.shape[1],
            f"{gather}(positions_view, field_view, result_view, {geometry}, {flags})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    assert not np.array_equal(result, expected)  # float arithmetic, not double


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES[::2])
def test_the_float32_spline_kernels_agree_with_pyccel(tmp_path, ndim, periodic, degree):
    case = _quadratic_case(ndim, 61 + degree)
    points = case["points"].astype(np.float32)
    values = case["values"].astype(np.float32)
    values[:, ::7] = 0.0
    points[:, ::7] = np.nan
    live = ~np.isnan(points[0])
    args = (
        *case["lower"],
        *case["spacing"],
        *case["shape"],
        *(int(p) for p in periodic),
        degree,
    )
    geometry = ", ".join(
        [repr(float(v)) for v in case["lower"]]
        + [repr(float(v)) for v in case["spacing"]]
        + [str(v) for v in case["shape"]]
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    scatter = f"scatter_spline_{ndim}d"
    expected = np.zeros_like(case["field"])
    KERNELS[scatter].host_kernel.kernel.get("pyccel")(points, values, expected, *args)
    (result,) = _run(
        tmp_path,
        KERNELS[scatter].cuda_kernel,
        {"positions": points, "values": values, "field": np.zeros_like(case["field"])},
        {"positions": 2, "values": 2, "field": ndim + 1},
        (
            case["n"],
            f"{scatter}(positions_view, values_view, field_view, {geometry}, "
            f"{flags}, {degree})",
        ),
        ["field"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    if degree > 0:  # degree 0 weights are 1, the arithmetic is exact in both
        assert not np.array_equal(result, expected)  # float arithmetic, not double

    points = _live_columns(points, live)
    gather = f"gather_spline_{ndim}d"
    expected = np.zeros((case["ncomp"], points.shape[1]), dtype=np.float32)
    KERNELS[gather].host_kernel.kernel.get("pyccel")(
        points, case["field"], expected, *args
    )
    (result,) = _run(
        tmp_path,
        KERNELS[gather].cuda_kernel,
        {
            "positions": points,
            "field": case["field"],
            "result": np.zeros_like(expected),
        },
        {"positions": 2, "field": ndim + 1, "result": 2},
        (
            points.shape[1],
            f"{gather}(positions_view, field_view, result_view, {geometry}, "
            f"{flags}, {degree})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    if degree > 0:  # degree 0 weights are 1, the arithmetic is exact in both
        assert not np.array_equal(result, expected)  # float arithmetic, not double


@pytest.mark.parametrize(("ndim", "periodic"), EDGE_CASES)
def test_the_float32_edge_kernels_agree_with_pyccel(tmp_path, ndim, periodic):
    whitney, grid, shape, start, end, charges, geometry = _edge_case(ndim, periodic, 62)
    start = start.astype(np.float32)
    end = end.astype(np.float32)
    charges = charges.astype(np.float32)
    lower = tuple(float(v) for v in grid.bounds.lower_bound)
    spacing = tuple(float(v) for v in grid.grid_spacing)
    args = (*lower, *spacing, *shape, *(int(p) for p in periodic))
    deposit = f"deposit_paths_{ndim}d"
    expected = np.zeros((*shape, ndim))
    KERNELS[deposit].host_kernel.kernel.get("pyccel")(
        start, end, charges, expected, *args
    )
    (result,) = _run(
        tmp_path,
        KERNELS[deposit].cuda_kernel,
        {
            "start": start,
            "end": end,
            "charges": charges,
            "edges": np.zeros((*shape, ndim)),
        },
        {"start": 2, "end": 2, "charges": 1, "edges": ndim + 1},
        (
            charges.size,
            f"{deposit}(start_view, end_view, charges_view, edges_view, {geometry})",
        ),
        ["edges"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    assert not np.array_equal(result, expected)  # float arithmetic, not double

    edges = np.random.default_rng(63).normal(size=(*shape, ndim))
    alive = np.isfinite(start).all(axis=0)
    start = _live_columns(start, alive)
    gather = f"gather_edges_{ndim}d"
    expected = np.zeros(start.shape, dtype=np.float32)
    KERNELS[gather].host_kernel.kernel.get("pyccel")(start, edges, expected, *args)
    (result,) = _run(
        tmp_path,
        KERNELS[gather].cuda_kernel,
        {"positions": start, "edges": edges, "result": np.zeros_like(expected)},
        {"positions": 2, "edges": ndim + 1, "result": 2},
        (
            start.shape[1],
            f"{gather}(positions_view, edges_view, result_view, {geometry})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    assert not np.array_equal(result, expected)  # float arithmetic, not double


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize(("ndim", "periodic"), QUADRATIC_CASES[::2])
def test_the_float32_spline_edge_kernels_agree_with_pyccel(
    tmp_path, ndim, periodic, degree
):
    case = _quadratic_case(ndim, 64 + degree)
    rng = np.random.default_rng(65 + degree)
    points = case["points"].astype(np.float32)
    end = points + (
        rng.normal(size=points.shape) * np.asarray(case["spacing"])[:, None]
    ).astype(np.float32)
    charges = case["values"][0].astype(np.float32)
    charges[::7] = 0.0
    args = (
        *case["lower"],
        *case["spacing"],
        *case["shape"],
        *(int(p) for p in periodic),
        degree,
    )
    geometry = ", ".join(
        [repr(float(v)) for v in case["lower"]]
        + [repr(float(v)) for v in case["spacing"]]
        + [str(v) for v in case["shape"]]
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    edges_shape = (*case["shape"], ndim)
    deposit = f"deposit_paths_spline_{ndim}d"
    expected = np.zeros(edges_shape)
    KERNELS[deposit].host_kernel.kernel.get("pyccel")(
        points, end, charges, expected, *args
    )
    (result,) = _run(
        tmp_path,
        KERNELS[deposit].cuda_kernel,
        {
            "start": points,
            "end": end,
            "charges": charges,
            "edges": np.zeros(edges_shape),
        },
        {"start": 2, "end": 2, "charges": 1, "edges": ndim + 1},
        (
            points.shape[1],
            f"{deposit}(start_view, end_view, charges_view, edges_view, "
            f"{geometry}, {flags}, {degree})",
        ),
        ["edges"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-4 * _scale_of(expected)
    )
    assert not np.array_equal(result, expected)  # float arithmetic, not double

    edges = rng.normal(size=edges_shape)
    gather = f"gather_edges_spline_{ndim}d"
    expected = np.zeros(points.shape, dtype=np.float32)
    KERNELS[gather].host_kernel.kernel.get("pyccel")(points, edges, expected, *args)
    (result,) = _run(
        tmp_path,
        KERNELS[gather].cuda_kernel,
        {"positions": points, "edges": edges, "result": np.zeros_like(expected)},
        {"positions": 2, "edges": ndim + 1, "result": 2},
        (
            points.shape[1],
            f"{gather}(positions_view, edges_view, result_view, "
            f"{geometry}, {flags}, {degree})",
        ),
        ["result"],
    )
    np.testing.assert_allclose(
        result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
    )
    if degree > 1:  # degree 1 gather rounds the same in float and double here
        assert not np.array_equal(result, expected)  # float arithmetic, not double


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize(
    ("ndim", "periodic"),
    [(1, (False,)), (2, (True, False)), (3, (True, True, True))],
)
def test_the_float32_form_kernels_agree_with_pyccel(tmp_path, ndim, periodic, degree):
    from patchwork.kernels.spline_forms import num_components

    case = _quadratic_case(ndim, 70 + degree)
    rng = np.random.default_rng(71 + degree)
    points = case["points"].astype(np.float32)
    args_geometry = (
        *case["lower"],
        *case["spacing"],
        *case["shape"],
        *(int(p) for p in periodic),
    )
    geometry = ", ".join(
        [repr(float(v)) for v in case["lower"]]
        + [repr(float(v)) for v in case["spacing"]]
        + [str(v) for v in case["shape"]]
    )
    flags = ", ".join(str(int(p)) for p in periodic)
    for form in range(1, ndim + 1):
        components = num_components(form, ndim)
        values = rng.normal(size=(components, points.shape[1])).astype(np.float32)
        values[:, ::7] = 0.0
        field = rng.normal(size=(*case["shape"], components))
        args = (*args_geometry, degree, form)
        scatter = f"scatter_forms_spline_{ndim}d"
        expected = np.zeros_like(field)
        KERNELS[scatter].host_kernel.kernel.get("pyccel")(
            points, values, expected, *args
        )
        (result,) = _run(
            tmp_path,
            KERNELS[scatter].cuda_kernel,
            {
                "positions": points,
                "values": values,
                "field": np.zeros_like(field),
            },
            {"positions": 2, "values": 2, "field": ndim + 1},
            (
                points.shape[1],
                f"{scatter}(positions_view, values_view, field_view, "
                f"{geometry}, {flags}, {degree}, {form})",
            ),
            ["field"],
        )
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
        )
        if degree > 1:
            assert not np.array_equal(result, expected)  # float arithmetic, not double
        gather = f"gather_forms_spline_{ndim}d"
        expected = np.zeros((components, points.shape[1]), dtype=np.float32)
        KERNELS[gather].host_kernel.kernel.get("pyccel")(points, field, expected, *args)
        (result,) = _run(
            tmp_path,
            KERNELS[gather].cuda_kernel,
            {
                "positions": points,
                "field": field,
                "result": np.zeros_like(expected),
            },
            {"positions": 2, "field": ndim + 1, "result": 2},
            (
                points.shape[1],
                f"{gather}(positions_view, field_view, result_view, "
                f"{geometry}, {flags}, {degree}, {form})",
            ),
            ["result"],
        )
        np.testing.assert_allclose(
            result, expected, rtol=0, atol=1e-5 * _scale_of(expected)
        )
        if degree > 1:
            assert not np.array_equal(result, expected)  # float arithmetic, not double
