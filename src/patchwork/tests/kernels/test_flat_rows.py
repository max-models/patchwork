"""The flat_rows kernel: the C++, NumPy and emulated CUDA versions agree."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork.kernels.flat_rows import kernel
from patchwork.kernels.flat_rows.flat_rows_numpy import flat_rows


def _case(
    copies: int, rows: int, width: int, shared: bool, components: int
) -> list[np.ndarray]:
    """A field whose first half is read and whose second half is written."""
    rng = np.random.default_rng([copies, rows, width])
    half = copies + rows + 8
    written = (half + rng.permutation(half)[: copies + rows]).astype(np.int32)
    values = rng.normal(size=2 * half * components)
    values[3], values[5] = np.nan, np.inf
    return [
        values,
        rng.integers(0, half, copies, dtype=np.int32),
        written[:copies],
        written[copies:],
        rng.integers(0, half, (rows, width), dtype=np.int32),
        rng.normal(size=(1 if shared else rows, width)),
    ]


def _expected(case: list[np.ndarray], source: np.ndarray) -> np.ndarray:
    """The definition, point by point, of one component."""
    values, copy_from, copy_to, target, samples, weights = case
    result = values.copy()
    for a, b in zip(copy_from, copy_to, strict=True):
        result[b] = values[a]
    for row, b in enumerate(target):
        weight = weights[row if weights.shape[0] > 1 else 0]
        result[b] = sum(source[samples[row]] * weight)
    return result


@pytest.mark.parametrize("components", [1, 3])
@pytest.mark.parametrize("version", ["numpy", "cpp", "cuda"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize(
    ("copies", "rows", "width"),
    [(9, 40, 4), (0, 17, 8), (12, 0, 4), (0, 0, 2), (3, 1, 1)],
)
def test_every_version_gives_the_definition(
    version: str, shared: bool, copies: int, rows: int, width: int, components: int
) -> None:
    if version != "numpy" and kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    for apart in (False, True):  # the source is the field itself, or another one
        case = _case(copies, rows, width, shared, components)
        result = case[0].copy()
        source = 2.0 * case[0] if apart else result
        expected = np.empty_like(result)
        for c in range(components):  # as a scalar field each
            part = slice(c, None, components)
            expected[part] = _expected([case[0][part], *case[1:]], source[part].copy())
        arguments = (result, source, *case[1:], components)
        if version == "numpy":
            flat_rows(*arguments)
        elif version == "cpp":
            with xp.kernels.use_host_kernel_implementation("cpp"):
                assert kernel.selected() == "cpp"
                kernel(*arguments)
        elif copies + rows:
            assert kernel.cuda_kernel is not None
            kernel_testing.emulate_cuda_kernel(
                kernel.cuda_kernel, *arguments, n_threads=(copies + rows) * components
            )
        np.testing.assert_allclose(result, expected, rtol=1e-13, atol=1e-14)
