"""The uniform_row_sum kernel: the C++ and NumPy versions agree with the definition."""

from __future__ import annotations

import shutil

import cunumpy as xp
import numpy as np
import pytest

from patchwork.kernels.uniform_row_sum import kernel


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("rows", [0, 1, 4, 13])
@pytest.mark.parametrize("version", ["numpy", "cpp"])
def test_uniform_row_sum_gives_the_row_means(version, rows, width) -> None:
    if version == "cpp" and shutil.which("g++") is None:
        pytest.skip("no C++ compiler")
    rng = np.random.default_rng([rows, width])
    source = rng.normal(size=23)
    source[0], source[5] = np.nan, np.inf
    samples = rng.integers(0, source.size, (rows, width), dtype=np.int32)
    result = np.full(rows, np.nan)
    with xp.kernels.use_host_kernel_implementation(version):
        assert kernel.selected() == version
        kernel(source, samples, result)
    expected = source[samples].sum(axis=1) * (1.0 / width) if rows else np.zeros(0)
    np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-13, equal_nan=True)


def test_uniform_row_sum_without_a_compiled_kernel_uses_numpy() -> None:
    host = kernel.host_kernel.kernel
    assert host.available("numpy")
    with xp.kernels.use_host_kernel_implementation("numpy"):
        assert kernel.selected() == "numpy"
