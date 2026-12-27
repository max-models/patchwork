"""The linear cell at the seam of a periodic axis, in every version of the kernels.

Round-off wraps a position just below 0 to the period itself: the marker is then at the end
of the last cell (fraction 1), so its weight is on node 0. The CUDA and Metal headers are
compiled as C++ and checked on the CPU, without a launch on a device.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import patchwork
from patchwork.kernels._metal_grid import CELL_HEADER
from patchwork.kernels.catalog import KERNELS
from patchwork.kernels.linear_cell import linear_cell

NUM = 8
COMPILER = shutil.which("c++")
CUDA_HEADER = Path(patchwork.__file__).parent / "kernels" / "linear_cell.cuh"

METAL_STUBS = """
#include <cmath>
#define thread
namespace metal {
inline float floor(float x) { return std::floor(x); }
inline float clamp(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
}
"""


def _seam(dtype) -> tuple[np.ndarray, np.ndarray]:
    """Positions at the seam (in cells) and the node that holds (almost) all their weight."""
    below = np.nextafter(dtype(NUM), dtype(0))
    points = [
        (-1e-17, 0),
        (-1e-9, 0),
        (-0.0, 0),
        (0.0, 0),
        (NUM, 0),
        (below, 0),
        (-NUM, 0),
        (2 * NUM, 0),
        (NUM - 1, NUM - 1),
        (-1, NUM - 1),
        (1, 1),
    ]
    rel, node = zip(*points, strict=True)
    return np.array(rel, dtype=dtype), np.array(node)


def _run_header(tmp_path, source: str, real: str, call: str, rel) -> np.ndarray:
    """Compile a `linear_cell` header as C++; return left, right and fraction per position."""
    program = tmp_path / "cell.cpp"
    program.write_text(
        source
        + f"""
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv) {{
    for (int a = 1; a < argc; ++a) {{
        int left, right;
        {real} fraction;
        patchwork_linear_cell(({real})std::strtod(argv[a], nullptr), {NUM}, 1, {call});
        std::printf("%d %d %.17g\\n", left, right, (double)fraction);
    }}
}}
"""
    )
    binary = tmp_path / "cell"
    subprocess.run([COMPILER, "-O1", "-o", binary, program], check=True)
    out = subprocess.run(
        [binary, *(repr(float(r)) for r in rel)],
        check=True,
        capture_output=True,
        text=True,
    )
    return np.array([line.split() for line in out.stdout.splitlines()], dtype=float).T


def _header(version: str) -> tuple[str, str, str]:
    """The source, the element type and the output arguments of a GPU header."""
    if version == "metal":
        return METAL_STUBS + CELL_HEADER, "float", "left, right, fraction"
    source = "#include <cmath>\n#define __device__\n#define __forceinline__ inline\n"
    real = version.split("-")[1]
    return source + CUDA_HEADER.read_text(), real, "&left, &right, &fraction"


def _check_cells(left, right, fraction, node):
    left, right = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
    assert np.all((left >= 0) & (left < NUM))
    np.testing.assert_array_equal(right, (left + 1) % NUM)
    weights = np.zeros((node.size, NUM))
    markers = np.arange(node.size)
    weights[markers, left] += 1.0 - fraction
    weights[markers, right] += fraction
    np.testing.assert_allclose(weights, np.eye(NUM)[node], atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numpy_cell(dtype):
    rel, node = _seam(dtype)
    left, right, fraction = linear_cell(rel, NUM, True)
    _check_cells(left, right, fraction, node)
    # the wrapped position is the end of the last cell, as in the Pyccel version
    assert (left[0], right[0], fraction[0]) == (NUM - 1, 0, 1.0)


@pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")
@pytest.mark.parametrize("version", ["cuda-double", "cuda-float", "metal"])
def test_gpu_headers(tmp_path, version):
    source, real, call = _header(version)
    rel, node = _seam(np.float64 if real == "double" else np.float32)
    left, right, fraction = _run_header(tmp_path, source, real, call, rel)
    _check_cells(left, right, fraction, node)
    assert (left[0], right[0], fraction[0]) == (NUM - 1, 0, 1.0)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_numpy_cell_of_a_nonfinite_position():
    """A node of the grid and a NaN weight: the gather returns NaN instead of raising."""
    left, right, fraction = linear_cell(np.array([np.nan, np.inf, -np.inf]), NUM, True)
    np.testing.assert_array_equal((left, right), ([0] * 3, [1] * 3))
    assert np.isnan(fraction).all()


def test_numpy_cell_beyond_a_float32_axis_with_more_cells_than_float32_counts():
    """2^24 + 3 cells round up to 2^24 + 4 in float32: still the last cell, not the next."""
    num = 2**24 + 5
    left, right, fraction = linear_cell(np.array([1e9], np.float32), num, False)
    assert (left[0], right[0], fraction[0]) == (num - 2, num - 1, 1.0)


@pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")
@pytest.mark.parametrize("version", ["cuda-double", "cuda-float", "metal"])
def test_gpu_headers_of_a_nonfinite_position(tmp_path, version):
    """The nodes stay on the grid; a CPU turns the NaN into the smallest integer."""
    source, real, call = _header(version)
    left, right, _ = _run_header(tmp_path, source, real, call, [np.nan, np.inf])
    np.testing.assert_array_equal((left, right), ([0, 0], [1, 1]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("implementation", ["numpy", "pyccel", "cpp"])
def test_deposit(implementation, dtype):
    host = KERNELS["scatter_linear_1d"].host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    rel, node = _seam(dtype)
    for r, k in zip(rel, node, strict=True):
        field = np.zeros(NUM)
        host.get(implementation)(
            np.array([r]), np.ones(1, dtype=dtype), field, 0.0, 1.0, NUM, 1
        )
        np.testing.assert_allclose(field, np.eye(NUM)[k], atol=1e-6, err_msg=f"{r}")


@pytest.mark.parametrize("ndim", [2, 3])
def test_numpy_deposits_as_pyccel(ndim):
    host = KERNELS[f"scatter_linear_{ndim}d"].host_kernel.kernel
    if not host.available("pyccel"):
        pytest.skip("no Pyccel version")
    rel, _ = _seam(np.float64)
    positions = np.stack([g.ravel() for g in np.meshgrid(*[rel] * ndim)])
    values = np.random.default_rng(1).random((1, positions.shape[1]))
    shape = (NUM, NUM, 1) if ndim == 2 else (NUM**3, 1)
    geometry = (*[0.0] * ndim, *[1.0] * ndim, *[NUM] * ndim, *[1] * ndim)
    fields = []
    for implementation in ("numpy", "pyccel"):
        fields.append(np.zeros(shape))
        host.get(implementation)(positions, values, fields[-1], *geometry)
    np.testing.assert_allclose(fields[0], fields[1], rtol=1e-13, atol=1e-13)
