"""The C++ version of scatter_linear_1d against the Pyccel one, on one and several threads."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from patchwork.kernels.scatter_linear_1d import kernel
from patchwork.tests.kernels._serial import run_serial_python

HOST = kernel.host_kernel.kernel
needs_cpp = pytest.mark.skipif(not HOST.available("cpp"), reason="no C++ compiler")


def _case(n, periodic, seed=0):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-2.5, 3.5, n)  # outside the grid, beyond a period
    positions[:5] = 1.0  # on the upper face
    values = rng.normal(size=n)
    values[::9] = 0.0
    positions[9] = np.nan  # a zero value deposits nothing, whatever its position
    num = 33
    return positions, values, num, (0.0, 1.0 / (num - 1 + periodic), num, periodic)


@needs_cpp
@pytest.mark.parametrize("periodic", [0, 1])
def test_the_cpp_version_gives_the_pyccel_field(periodic):
    positions, values, num, args = _case(5000, periodic)
    expected, got = np.full(num, 0.5), np.full(num, 0.5)
    HOST.get("pyccel")(positions, values, expected, *args)
    HOST.get("cpp")(positions, values, got, *args)
    # equal to round-off: the Pyccel build may contract multiply-adds, the C++ one does not
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)


@needs_cpp
def test_a_strided_field_runs_the_pyccel_version():
    positions, values, num, args = _case(5000, 1)
    storage = np.zeros((num, 2))
    kernel(positions, values, storage[:, 0], *args)
    expected = np.zeros(num)
    HOST.get("pyccel")(positions, values, expected, *args)
    np.testing.assert_array_equal(storage[:, 0], expected)
    assert not storage[:, 1].any()


@needs_cpp
def test_the_cpp_version_on_several_threads():
    code = textwrap.dedent(
        """
        import numpy as np
        from patchwork.tests.kernels.test_scatter_linear_1d_cpp import HOST, _case
        for periodic in (0, 1):
            positions, values, num, args = _case(60000, periodic)
            expected, got = np.zeros(num), np.zeros(num)
            HOST.get("pyccel")(positions, values, expected, *args)
            HOST.get("cpp")(positions, values, got, *args)
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-10)
        """
    )
    result = run_serial_python(code, env={"OMP_NUM_THREADS": "3"})
    assert result.returncode == 0, result.stderr
