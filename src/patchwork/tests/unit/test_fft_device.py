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

EXTENDED = """
import itertools

import cunumpy as xp
import numpy as np

from patchwork.solvers.backends import FFTSolver

xp.set_backend("cupy")
rng = np.random.default_rng(2)
all_cells = {1: (12,), 2: (12, 10), 3: (6, 10, 8)}
for ndim, cells in all_cells.items():
    for kinds in itertools.product(("dirichlet", "neumann", "periodic"), repeat=ndim):
        for spectral in (False, True) if "periodic" in kinds else (False,):
            shape = tuple(
                n + {"dirichlet": -1, "neumann": 1, "periodic": 0}[kind]
                for kind, n in zip(kinds, cells)
            )
            size = int(np.prod(shape))
            solver = FFTSolver(
                shape, kinds, cells, (0.1, 0.2, 0.3)[:ndim],
                rng.random(size) + 0.5, spectral=spectral,
            )
            solver._dense = None
            rhs = rng.random(size)
            expected = solver.solve(rhs)
            assert solver.extends
            box = solver.solve_box(xp.asarray(rhs))
            assert box.shape == shape
            by_box = xp.to_numpy(solver.solve(xp.asarray(rhs)))
            solver.EXTENSION_LIMIT = 0
            walls = sum(kind != "periodic" for kind in kinds)
            assert solver.extends == (walls <= 1)
            by_axis = xp.to_numpy(solver.solve(xp.asarray(rhs)))
            for got in (by_box, by_axis, xp.to_numpy(box).reshape(-1)):
                np.testing.assert_allclose(
                    got, expected, rtol=1e-10, atol=1e-11 * abs(expected).max(),
                    err_msg=str((kinds, spectral)),
                )
print("ok")
"""

PLAIN = """
import cunumpy as xp
import numpy as np

from patchwork import AMRHierarchy, Dirichlet, NodalPoisson

xp.set_backend("cupy")
mesh = AMRHierarchy(
    base_shape=(9, 8, 6), periodic=(False, True, True),
    bounds=((0.0, 1.0), (0.0, 2.0), (0.0, 1.5)),
)
faces = {"x_lower": Dirichlet(1.0), "x_upper": Dirichlet(lambda x, y, z: y + z)}
poisson = NodalPoisson(mesh, faces=faces, backend="fft")
load = poisson.load.tocsr()
weights = np.ascontiguousarray(load.data, dtype=float)
start, n = int(load.indices[0]), poisson.nodes.num_nodes
charge = np.random.default_rng(1).standard_normal(n)
for dtype, tolerance in ((np.float32, 1e-5), (np.float64, 1e-12)):
    for upper in (2.0, -3.0):  # another boundary value is taken by the next solve
        poisson.set_conditions(faces={**faces, "x_upper": Dirichlet(upper)})
        source = charge.astype(dtype)
        expected = poisson.solve_reduced(load @ source + poisson.constant)
        out = xp.zeros(n, dtype=dtype)
        assert poisson.solve_plain_into(out, xp.asarray(source), weights)
        assert out.dtype == dtype
        got = xp.to_numpy(out)
        assert abs(got - expected).max() < tolerance * abs(expected).max()
        whole = xp.to_numpy(poisson.solve(xp.asarray(source, dtype=float)))
        assert abs(whole - expected).max() < tolerance * abs(expected).max()

good = xp.zeros(n)
assert not poisson.solve_plain_into(xp.zeros(n, dtype=np.int32), good, weights)
assert not poisson.solve_plain_into(good, xp.zeros(n + 1), weights)
other = NodalPoisson(mesh, faces=faces, backend="multigrid")
assert not other.solve_plain_into(good, good, weights)
print("ok")
"""


def test_the_fft_solver_takes_a_device_right_hand_side() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(CHECK, timeout=900)


def test_the_extension_solves_as_the_host_for_every_kind_of_axis() -> None:
    """All axes at once and one after the other, in 1D to 3D, singular and spectral ones too."""
    kernel_testing.run_in_fake_cupy_subprocess(EXTENDED, timeout=900)


def test_the_plain_solve_on_the_device_gives_the_reduced_solution() -> None:
    """`solve_plain_into` and `solve` of CuPy arrays, after a change of the boundary values too."""
    kernel_testing.run_in_fake_cupy_subprocess(PLAIN, timeout=900)
