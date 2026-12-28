"""The csr_combine and csr_chebyshev kernels: every version gives the definition."""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
import pytest
import scipy.sparse as sparse
from cunumpy import kernel_testing

from patchwork.kernels import csr_chebyshev, csr_combine
from patchwork.kernels.csr_chebyshev.csr_chebyshev_numpy import (
    csr_chebyshev as numpy_chebyshev,
)
from patchwork.kernels.csr_combine.csr_combine_numpy import csr_combine as numpy_combine

NUMPY = {csr_combine: numpy_combine, csr_chebyshev: numpy_chebyshev}


def _matrix(rows: int, columns: int) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """A random matrix with empty rows, dense and as 32-bit CSR arrays."""
    rng = np.random.default_rng([rows, columns])
    dense = rng.normal(size=(rows, columns)) * (rng.random((rows, columns)) < 0.3)
    dense[::4] = 0.0
    csr = sparse.csr_matrix(dense)
    return dense, (csr.indptr.astype(np.int32), csr.indices.astype(np.int32), csr.data)


def _run(version: str, module: Any, *arguments: Any) -> None:
    if version != "numpy" and kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    if version == "numpy":
        NUMPY[module](*arguments)
    elif version == "cpp":
        with xp.kernels.use_host_kernel_implementation("cpp"):
            assert module.kernel.selected() == "cpp"
            module.kernel(*arguments)
    elif arguments[-1].size:
        kernel_testing.emulate_cuda_kernel(
            module.kernel.cuda_kernel, *arguments, n_threads=arguments[-1].size
        )


@pytest.mark.parametrize("version", ["numpy", "cpp", "cuda"])
@pytest.mark.parametrize(("alpha", "beta"), [(1.0, -1.0), (0.0, 1.0), (-0.5, 2.0)])
@pytest.mark.parametrize(("rows", "columns"), [(23, 23), (9, 31), (31, 9), (0, 4)])
@pytest.mark.parametrize("in_place", [False, True])
def test_combine(
    version: str, alpha: float, beta: float, rows: int, columns: int, in_place: bool
) -> None:
    dense, csr = _matrix(rows, columns)
    rng = np.random.default_rng(1)
    b, x = rng.normal(size=rows), rng.normal(size=columns)
    expected = alpha * b + beta * (dense @ x)
    if alpha == 0.0:
        b[:] = np.nan  # not read
    out = b if in_place else np.full(rows, np.nan)
    _run(version, csr_combine, *csr, alpha, beta, b, x, out)
    assert np.allclose(out, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("version", ["numpy", "cpp", "cuda"])
@pytest.mark.parametrize("a", [0.0, 0.3])
@pytest.mark.parametrize("rows", [23, 1, 0])
def test_chebyshev(version: str, a: float, rows: int) -> None:
    dense, csr = _matrix(rows, rows)
    rng = np.random.default_rng(2)
    inverse, b, x, d = rng.normal(size=(4, rows))
    change = a * d + 0.7 * inverse * (b - dense @ x)
    if a == 0.0:
        d[:] = np.nan  # not read
    before, out = x.copy(), np.empty(rows)
    _run(version, csr_chebyshev, *csr, inverse, a, 0.7, b, x, d, out)
    assert np.allclose(d, change, rtol=0, atol=1e-13)
    assert np.allclose(out, before + change, rtol=0, atol=1e-13)
    assert np.array_equal(x, before)
