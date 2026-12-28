"""The NumPy version of cell_transfer."""

import numpy as np


def _axis_tables(n, offset=0, uniform=False, signs=(-1.0, -1.0)):
    idx = np.arange(n)
    if uniform:
        nc = n // 2
        m = idx // 2
        even = (idx & 1) == 0
        x0 = np.where(even, m - 1, m)
        x1 = x0 + 1
        w0 = np.where(even, 0.25, 0.75)
        w1 = 1.0 - w0
        s0 = np.where(x0 < 0, signs[0], 1.0)
        s1 = np.where(x1 >= nc, signs[1], 1.0)
        x0 = np.clip(x0, 0, nc - 1)
        x1 = np.clip(x1, 0, nc - 1)
        return x0, x1, w0 * s0, w1 * s1
    # nested patch interpolation: child n cells from parent n cells at offset
    m = idx // 2
    even = (idx & 1) == 0
    x0 = np.where(even, offset + m - 1, offset + m)
    x1 = x0 + 1
    w0 = np.where(even, 0.25, 0.75)
    w1 = 1.0 - w0
    x0 = np.clip(x0, 0, n - 1)
    x1 = np.clip(x1, 0, n - 1)
    return x0, x1, w0, w1


def _interp(parent, ix0, ix1, iy0, iy1, wx0, wx1, wy0, wy1):
    out = (
        wx0[:, None] * wy0[None, :] * parent[np.ix_(ix0, iy0)]
        + wx1[:, None] * wy0[None, :] * parent[np.ix_(ix1, iy0)]
        + wx0[:, None] * wy1[None, :] * parent[np.ix_(ix0, iy1)]
        + wx1[:, None] * wy1[None, :] * parent[np.ix_(ix1, iy1)]
    )
    return out


def _scatter(parent, child, ix0, ix1, iy0, iy1, wx0, wx1, wy0, wy1):
    for xs, ys, weights in (
        (ix0, iy0, wx0[:, None] * wy0[None, :]),
        (ix1, iy0, wx1[:, None] * wy0[None, :]),
        (ix0, iy1, wx0[:, None] * wy1[None, :]),
        (ix1, iy1, wx1[:, None] * wy1[None, :]),
    ):
        ii, jj = np.broadcast_arrays(xs[:, None], ys[None, :])
        np.add.at(parent, (ii, jj), weights * child)


def cell_transfer(first, second, n_fine, n_patches_fine, mode, boundary_mask) -> None:
    """Transfer between levels (see cell_transfer_pyccel.py)."""
    n = int(n_fine)
    pf = int(n_patches_fine)
    dtype = second.dtype
    # beyond a side: minus the correction for a fixed value, the same for a fixed flux
    signs = [-1.0 if boundary_mask & bit else 1.0 for bit in (1, 2, 4, 8)]
    lo, hi = n // 4, 3 * n // 4
    ring = np.ones((n, n), dtype=bool)
    ring[lo:hi, lo:hi] = False
    if mode in (0, 4):
        add = mode == 4
        pf = int(n_patches_fine)
        pc = pf - 1
        coarse = first.reshape((pc, n, n))
        fine = second.reshape((pf, n, n))
        if not add:
            fine.fill(0)
        for layer in range(pc):
            if add:
                fine[layer][ring] += coarse[layer][ring]
            else:
                fine[layer][ring] = coarse[layer][ring]
        ix0, ix1, wx0, wx1 = _axis_tables(n, lo)
        iy0, iy1, wy0, wy1 = _axis_tables(n, lo)
        value = _interp(coarse[pc - 1], ix0, ix1, iy0, iy1, wx0, wx1, wy0, wy1).astype(
            dtype, copy=False
        )
        if add:
            fine[pf - 1] += value
        else:
            fine[pf - 1] = value
    elif mode == 1:
        pc = pf - 1
        fine = first.reshape((pf, n, n))
        coarse = second.reshape((pc, n, n))
        coarse.fill(0)
        for layer in range(pc):
            coarse[layer][ring] += fine[layer][ring]
        ix0, ix1, wx0, wx1 = _axis_tables(n, lo)
        iy0, iy1, wy0, wy1 = _axis_tables(n, lo)
        _scatter(
            coarse[pc - 1],
            fine[pf - 1],
            ix0,
            ix1,
            iy0,
            iy1,
            wx0,
            wx1,
            wy0,
            wy1,
        )
    elif mode in (2, 5):
        nci = n // 2
        coarse = first.reshape((nci, nci))
        fine = second.reshape((n, n))
        ix0, ix1, wx0, wx1 = _axis_tables(n, uniform=True, signs=signs[:2])
        iy0, iy1, wy0, wy1 = _axis_tables(n, uniform=True, signs=signs[2:])
        value = _interp(coarse, ix0, ix1, iy0, iy1, wx0, wx1, wy0, wy1).astype(
            dtype, copy=False
        )
        if mode == 5:
            fine += value
        else:
            fine[:] = value
    else:
        nci = n // 2
        fine = first.reshape((n, n))
        coarse = second.reshape((nci, nci))
        coarse.fill(0)
        ix0, ix1, wx0, wx1 = _axis_tables(n, uniform=True, signs=signs[:2])
        iy0, iy1, wy0, wy1 = _axis_tables(n, uniform=True, signs=signs[2:])
        _scatter(coarse, fine, ix0, ix1, iy0, iy1, wx0, wx1, wy0, wy1)
