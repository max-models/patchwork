"""The NumPy version of cell_level_setup."""

import numpy as np


def _mean(a, b, arithmetic, dtype):
    a = np.asarray(a, dtype=dtype)
    b = np.asarray(b, dtype=dtype)
    if arithmetic:
        return (a + b) * dtype.type(0.5)
    total = a + b
    safe = np.where(total > 0, total, dtype.type(1.0))
    return np.where(total > 0, dtype.type(2.0) * a * b / safe, dtype.type(0.0)).astype(
        dtype, copy=False
    )


def _ring_mask(n):
    mask = np.ones((n, n), dtype=bool)
    lo, hi = n // 4, 3 * n // 4
    mask[lo:hi, lo:hi] = False
    return mask


def cell_level_setup(
    coeff,
    sx,
    sy,
    diag,
    inv,
    n,
    npatches,
    vol0,
    reaction,
    arithmetic,
    symmetric,
    boundary_mask,
    compute_inv,
) -> None:
    """Assemble face coefficients and diagonals of one level."""
    n = int(n)
    npatches = int(npatches)
    dtype = diag.dtype
    c = coeff.reshape((npatches, n, n))
    sxv = sx.reshape((npatches, n, n))
    syv = sy.reshape((npatches, n, n))
    diagv = diag.reshape((npatches, n, n))
    invv = inv.reshape((npatches, n, n)) if compute_inv else None
    lo, hi = n // 4, 3 * n // 4
    ring = _ring_mask(n)
    vol = float(vol0)
    for layer in range(npatches):
        last = layer == npatches - 1 or npatches == 1
        active = np.ones((n, n), dtype=bool) if last else ring
        a = c[layer]
        sxv[layer].fill(0)
        syv[layer].fill(0)
        if n > 1:
            face_x = active[:-1, :] & active[1:, :]
            face_y = active[:, :-1] & active[:, 1:]
            sxv[layer][:-1, :] = np.where(
                face_x,
                _mean(a[:-1, :], a[1:, :], arithmetic, dtype),
                dtype.type(0.0),
            )
            syv[layer][:, :-1] = np.where(
                face_y,
                _mean(a[:, :-1], a[:, 1:], arithmetic, dtype),
                dtype.type(0.0),
            )
        if compute_inv == 2:
            vol *= 0.25
            continue
        d = np.zeros((n, n), dtype=dtype)
        if n > 1:
            d[1:, :] += sxv[layer][:-1, :]
            d += sxv[layer]
            d[:, 1:] += syv[layer][:, :-1]
            d += syv[layer]
        d += dtype.type(reaction * vol)
        if layer == 0:
            if boundary_mask & 1:
                d[0, :] += dtype.type(2.0) * a[0, :]
            if boundary_mask & 2:
                d[-1, :] += dtype.type(2.0) * a[-1, :]
            if boundary_mask & 4:
                d[:, 0] += dtype.type(2.0) * a[:, 0]
            if boundary_mask & 8:
                d[:, -1] += dtype.type(2.0) * a[:, -1]
        d[~active] = dtype.type(1.0)
        diagv[layer] = d
        vol *= 0.25
    if compute_inv == 2:
        return
    if npatches > 1:
        t = np.arange(n)
        m = t >> 1
        lower = (t & 1) == 0
        cj = lo + m
        ci = lo + m
        zero = np.zeros(n, dtype=np.intp)
        n1 = np.full(n, n - 1, dtype=np.intp)
        lo1 = np.full(n, lo - 1, dtype=np.intp)
        hi0 = np.full(n, hi, dtype=np.intp)

        def apply_side(fi, fj, cci, ccj, bidx, aidx, level):
            af = c[level + 1][fi, fj]
            ac = c[level][cci, ccj]
            S = _mean(af, ac, arithmetic, dtype)
            if symmetric:
                Ssym = dtype.type(2.0 / 3.0) * S
                wc = dtype.type(15.0 / 16.0)
                wb = np.where(lower, dtype.type(5.0 / 32.0), dtype.type(-3.0 / 32.0))
                wa = np.where(lower, dtype.type(-3.0 / 32.0), dtype.type(5.0 / 32.0))
                np.add.at(diagv[level + 1], (fi, fj), Ssym)
                np.add.at(diagv[level], (cci, ccj), Ssym * wc * wc)
                np.add.at(diagv[level], bidx, Ssym * wb * wb)
                np.add.at(diagv[level], aidx, Ssym * wa * wa)
            else:
                np.add.at(diagv[level + 1], (fi, fj), dtype.type(1.0 / 3.0) * S)
                np.add.at(diagv[level], (cci, ccj), dtype.type(0.5) * S)

        for layer in range(npatches - 1):
            apply_side(zero, t, lo1, cj, (lo1, cj - 1), (lo1, cj + 1), layer)
            apply_side(n1, t, hi0, cj, (hi0, cj - 1), (hi0, cj + 1), layer)
            apply_side(t, zero, ci, lo1, (ci - 1, lo1), (ci + 1, lo1), layer)
            apply_side(t, n1, ci, hi0, (ci - 1, hi0), (ci + 1, hi0), layer)
    if not compute_inv:
        return
    assert invv is not None
    nonzero = diagv != 0
    invv[:] = np.where(
        nonzero,
        dtype.type(1.0) / np.where(nonzero, diagv, dtype.type(1.0)),
        dtype.type(0.0),
    )
