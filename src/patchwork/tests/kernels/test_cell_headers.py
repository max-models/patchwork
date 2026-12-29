"""The headers of one cell for other packages: `linear_cell.hpp`, `whitney_cell.hpp` and the open cell."""

from __future__ import annotations

import ctypes
import itertools
import subprocess
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel, emulation_compiler

import patchwork
from patchwork.kernels.linear_cell import linear_cell
from patchwork.kernels.whitney_cell import edge_path_weight, edge_weight

pytestmark = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")

PROGRAM = """
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("no-trapping-math")
#endif
#include "patchwork/kernels/linear_cell.hpp"
#include "patchwork/kernels/whitney_cell.hpp"

template <typename Real, typename Index>
static void cells(const Real* x, int64_t count, double lower, double size, int64_t nodes,
                  int64_t periodic, int64_t* left, int64_t* right, Real* fraction) {
    const patchwork_linear::Axis<Real, Index> axis(lower, size, nodes, periodic);
    for (int64_t j = 0; j < count; ++j) {
        Index l, r;
        patchwork_linear::locate(x[j], axis, l, r, fraction[j]);
        left[j] = l;
        right[j] = r;
    }
}

#define CELLS(NAME, REAL, INDEX)                                                              \\
    extern "C" void NAME(const REAL* x, int64_t count, double lower, double size,             \\
                         int64_t nodes, int64_t periodic, int64_t* left, int64_t* right,      \\
                         REAL* fraction) {                                                    \\
        cells<REAL, INDEX>(x, count, lower, size, nodes, periodic, left, right, fraction);    \\
    }
CELLS(float32_int32, float, int32_t)
CELLS(float32_int64, float, int64_t)
CELLS(float64_int32, double, int32_t)
CELLS(float64_int64, double, int64_t)

extern "C" double weight(double u, int upper) { return patchwork_edge_weight(u, upper); }
extern "C" double path_weight(double u, double w, double du, double dw, int upper_u, int upper_w) {
    return patchwork_edge_path_weight(u, w, du, dw, upper_u, upper_w);
}
"""


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    """The functions of the headers, compiled as another package's C++ would be."""
    folder = tmp_path_factory.mktemp("headers")
    source, built = folder / "cells.cpp", folder / "cells.so"
    source.write_text(PROGRAM)
    include = Path(patchwork.__file__).parents[1]
    subprocess.run(
        [
            str(emulation_compiler()),
            *("-std=c++17", "-O2", "-Wall", "-Werror=unused", "-shared", "-fPIC"),
            *(f"-I{include}", str(source), "-o", str(built)),
        ],
        check=True,
    )
    return ctypes.CDLL(str(built))


def _pointer(array):
    return array.ctypes.data_as(ctypes.c_void_p)


@pytest.mark.parametrize("index", ["int32", "int64"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("nodes", [1, 2, 9])
def test_the_cells_of_an_axis_are_the_numpy_ones(
    library, nodes, periodic, dtype, index
):
    """Inside, on the nodes and the ends, beyond them, far away and NaN."""
    lower, size = -0.5, 0.25  # powers of two: the product with 1 / size is the quotient
    rel = np.concatenate(
        [
            np.random.default_rng(1).uniform(-2.5 * nodes, 3.5 * nodes, 500),
            np.arange(-nodes, 2.0 * nodes + 1),
            [-1e-9, nodes - 1e-9, 1e12, -1e12, np.nan],
        ]
    )
    x = (lower + size * rel).astype(dtype)
    left, right = np.empty((2, x.size), dtype=np.int64)
    fraction = np.empty(x.size, dtype=dtype)
    getattr(library, f"{np.dtype(dtype).name}_{index}")(
        _pointer(x),
        ctypes.c_int64(x.size),
        ctypes.c_double(lower),
        ctypes.c_double(size),
        ctypes.c_int64(nodes),
        ctypes.c_int64(periodic),
        *(_pointer(a) for a in (left, right, fraction)),
    )
    scaled = (x - dtype(lower)) * dtype(1.0 / size)
    expected = linear_cell(scaled, nodes, periodic)
    np.testing.assert_array_equal(left, expected[0])
    np.testing.assert_array_equal(right, expected[1])
    np.testing.assert_allclose(fraction, expected[2], atol=4 * np.finfo(dtype).eps)
    assert np.isnan(fraction[-1])
    assert left.max() == max(nodes - 2 + periodic, 0)


def test_the_edge_weights_are_the_numpy_ones(library):
    library.weight.restype = library.path_weight.restype = ctypes.c_double
    rng = np.random.default_rng(2)
    for u, w, du, dw in rng.random((20, 4)):
        numbers = [ctypes.c_double(value) for value in (u, w, du, dw)]
        for upper in (0, 1):
            assert library.weight(numbers[0], upper) == edge_weight(u, upper)
        total = 0.0
        for bits in itertools.product((0, 1), repeat=2):
            found = library.path_weight(*numbers, *bits)
            assert found == pytest.approx(edge_path_weight(u, w, du, dw, *bits))
            total += found
        assert total == pytest.approx(1.0)


OPEN = """
#include "cunumpy/array_view.cuh"
#include "patchwork/kernels/linear_cell.cuh"
template <typename Real>
__global__ void open_cells(Array1D<Real> rel, int num, Array1D<long long> left,
                           Array1D<Real> fraction) {
    const long long i = blockDim.x * (long long)blockIdx.x + threadIdx.x;
    if (i >= rel.shape[0]) return;
    int cell;
    patchwork_open_cell(rel(i), num, &cell, &fraction(i));
    left(i) = cell;
}"""


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_open_cell_keeps_the_fraction_beyond_the_ends(dtype):
    rel = np.array([-1.5, -0.0, 0.25, 3.0, 6.75, 7.0, 9.5, 1e15, -1e15], dtype=dtype)
    rel = np.append(rel, dtype(np.nan))
    left = np.empty(rel.size, dtype=np.int64)
    fraction = np.empty(rel.size, dtype=dtype)
    kernel = xp.kernels.CudaKernel(
        OPEN,
        "open_cells",
        template_args=(dtype,),
        include_dirs=xp.kernels.source_roots("patchwork"),
    )
    emulate_cuda_kernel(kernel, rel, 8, left, fraction, n_threads=rel.size)
    # as (int)floor(rel) clamped to [0, num - 2]; far away any end cell will do
    np.testing.assert_array_equal(left[:7], [0, 0, 0, 3, 6, 6, 6])
    assert set(left[7:9]) <= {0, 6} and left[9] == 0
    np.testing.assert_array_equal(fraction[:7], rel[:7] - left[:7])
    assert np.isnan(fraction[9])
