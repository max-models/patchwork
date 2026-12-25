"""The NumPy version of cell_hierarchy_coeff."""

import numpy as np


def cell_hierarchy_coeff(diffusion, coeff, n, npatches, offsets) -> None:
    """Build the dense diffusion field of every physical patch."""
    n = int(n)
    npatches = int(npatches)
    dtype = coeff.dtype
    out = coeff.reshape((npatches, n, n))
    lo, hi = n // 4, 3 * n // 4
    for layer in range(npatches - 1, -1, -1):
        start = int(offsets[layer])
        if layer == npatches - 1:
            out[layer] = (
                diffusion[start : start + n * n]
                .reshape((n, n))
                .astype(dtype, copy=False)
            )
            continue
        mask = np.ones((n, n), dtype=bool)
        mask[lo:hi, lo:hi] = False
        values = diffusion[start : start + int(mask.sum())].astype(dtype, copy=False)
        block = np.zeros((n, n), dtype=dtype)
        block[mask] = values
        child = out[layer + 1]
        hole = child.reshape((hi - lo, 2, hi - lo, 2)).mean(axis=(1, 3))
        block[lo:hi, lo:hi] = hole.astype(dtype, copy=False)
        out[layer] = block
