"""The dense_apply kernel: every version gives the product, in both precisions."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork.kernels import dense_apply
from patchwork.kernels.dense_apply.dense_apply_numpy import (
    dense_apply as numpy_dense_apply,
)

#: Not symmetric, so a transposed product shows; columns below, at and above the 32 threads.
SHAPES = [(1, 1), (5, 7), (33, 32), (32, 33), (37, 289), (6, 0)]
TOLERANCE = {np.float32: 1e-5, np.float64: 1e-13}


def _case(rows: int, columns: int, real: type) -> tuple[np.ndarray, ...]:
    """A random matrix, a vector and their product in double precision."""
    rng = np.random.default_rng([rows, columns])
    matrix = rng.standard_normal((rows, columns)).astype(real)
    x = rng.standard_normal(columns).astype(real)
    return matrix, x, matrix.astype(float) @ x.astype(float)


@pytest.mark.parametrize("real", [np.float32, np.float64])
@pytest.mark.parametrize(("rows", "columns"), SHAPES)
@pytest.mark.parametrize("version", ["numpy", "cpp", "cuda"])
def test_dense_apply(version: str, rows: int, columns: int, real: type) -> None:
    if version != "numpy" and kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    matrix, x, expected = _case(rows, columns, real)
    out = np.full(rows, np.nan, dtype=real)
    if version == "numpy":
        numpy_dense_apply(matrix, x, out)
    elif version == "cpp":
        with xp.kernels.use_host_kernel_implementation("cpp"):
            assert dense_apply.kernel.selected() == "cpp"
            dense_apply.kernel(matrix, x, out)
    else:
        kernel_testing.emulate_cuda_kernel(
            dense_apply.kernel.cuda_kernel.instantiate(S=real),
            matrix, x, out, grid=rows, block=dense_apply.BLOCK,
        )  # fmt: skip
    scale = max(1.0, float(abs(expected).max()))
    np.testing.assert_allclose(out, expected, rtol=0, atol=TOLERANCE[real] * scale)


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_dense_apply_on_the_gpu(real: type) -> None:
    """The launch of ``kernel(...)`` on a real GPU, also replayed in a CUDA graph."""
    cupy = pytest.importorskip("cupy")
    if "fake" in cupy.__version__:
        pytest.skip("cunumpy's fake CuPy cannot compile CUDA kernels")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA device")
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("no CUDA device")
    for rows, columns in [*SHAPES[:-1], (1999, 1999)]:
        matrix, x, expected = _case(rows, columns, real)
        atol = TOLERANCE[real] * max(1.0, float(abs(expected).max()))
        arrays = cupy.asarray(matrix), cupy.asarray(x), cupy.full(rows, np.nan, real)
        with xp.kernels.use_device_kernel_implementation("cuda"):
            dense_apply.kernel(*arrays)
            graph = xp.cuda.capture_graph(dense_apply.kernel, *arrays)
        out = cupy.asnumpy(arrays[-1])
        np.testing.assert_allclose(out, expected, rtol=0, atol=atol)
        arrays[1][...] *= 2
        graph.launch()
        out = cupy.asnumpy(arrays[-1])
        np.testing.assert_allclose(out, 2 * expected, rtol=0, atol=2 * atol)
