"""The NumPy version of the ``block_chebyshev`` kernel (see ``block_chebyshev_pyccel.py``)."""

import numpy as np

from patchwork.kernels.block_stencil.block_stencil_numpy import centers


def block_chebyshev(
    shape, ghost, shifts, coef, a, c, zero, keep, num_threads, b, x, d,
    out_ghost, out,
):  # fmt: skip
    """One step from ``x`` into ``out``."""
    center = centers(shape, ghost)
    residual = b.copy()
    if not zero:
        for q in range(shifts.shape[0]):
            residual -= coef[q] * x[center + shifts[q]]
    value = c * residual / coef[int(np.flatnonzero(shifts == 0)[0])]
    if a != 0.0:
        value = value + a * d
    if keep:
        d[...] = value
    place = centers(shape, out_ghost)
    out[place] = value if zero else x[center] + value
