"""The NumPy version of the ``block_prolong`` kernel (see ``block_prolong_pyccel.py``)."""

import itertools

import numpy as np

from patchwork.kernels.block_stencil.block_stencil_numpy import centers


def block_prolong(
    shape, cbox, left, right, weight, active, coarse, ghost, num_threads, x
):
    """Add ``active * P coarse`` to ``x``."""
    box = np.asarray(coarse).reshape(tuple(int(c) for c in cbox))
    total = np.zeros(tuple(int(n) for n in shape))
    sides = [
        [(left[a, : shape[a]], weight[a, : shape[a]]),
         (right[a, : shape[a]], 1.0 - weight[a, : shape[a]])]
        for a in range(3)
    ]  # fmt: skip
    for (c0, w0), (c1, w1), (c2, w2) in itertools.product(*sides):
        cells = box[np.ix_(c0, c1, c2)]
        total += w0[:, None, None] * w1[None, :, None] * w2[None, None, :] * cells
    x[centers(shape, ghost)] += active * total.ravel()
