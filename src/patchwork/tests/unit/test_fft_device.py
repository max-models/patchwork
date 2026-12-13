"""The FFT solver on a CuPy right-hand side: the answer of the host, on the device.

Run on the fake CuPy in a child process (cunumpy's emulation), and on a real GPU
where there is one.
"""

from __future__ import annotations

from cunumpy import kernel_testing

CHECK = """
import itertools

import cunumpy as xp
import numpy as np

from patchwork.solvers.backends import FFTSolver

xp.set_backend("cupy")
rng = np.random.default_rng(1)
for kinds in itertools.product(("dirichlet", "neumann", "periodic"), repeat=2):
    cells = (12, 10)
    shape = tuple(
        n - 1 if kind == "dirichlet" else n + 1 if kind == "neumann" else n
        for kind, n in zip(kinds, cells)
    )
    volumes = rng.random(int(np.prod(shape))) + 0.5
    solver = FFTSolver(shape, kinds, cells, (0.1, 0.2), volumes)
    solver._dense = None
    rhs = rng.random(int(np.prod(shape)))
    expected = solver.solve(rhs)
    got = solver.solve(xp.asarray(rhs))
    assert xp.is_gpu(got), kinds
    np.testing.assert_allclose(xp.to_numpy(got), expected, rtol=1e-10, atol=1e-12)
print("ok")
"""


def test_the_fft_solver_takes_a_device_right_hand_side() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(CHECK, timeout=900)
