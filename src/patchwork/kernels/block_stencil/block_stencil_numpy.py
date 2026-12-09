"""The NumPy version of the ``block_stencil`` kernel (see ``block_stencil_pyccel.py``)."""

import numpy as np


def centers(shape, ghost):
    """The place of every own node of the block in its box, in C order."""
    e = [int(shape[a]) + 2 * int(ghost[a]) for a in range(3)]
    i, j, k = np.meshgrid(*(np.arange(int(n)) for n in shape), indexing="ij")
    flat = ((i + ghost[0]) * e[1] + j + ghost[1]) * e[2] + k + ghost[2]
    return flat.ravel()


def block_stencil(shape, ghost, shifts, coef, x, b, residual, num_threads, out):
    """Write ``b - A x`` or ``A x`` to ``out``."""
    center = centers(shape, ghost)
    total = np.zeros(center.size)
    for q in range(shifts.shape[0]):
        total += coef[q] * x[center + shifts[q]]
    out[...] = b - total if residual else total
