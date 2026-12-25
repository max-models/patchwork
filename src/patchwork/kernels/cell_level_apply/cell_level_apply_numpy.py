"""The NumPy version of cell_level_apply."""

import numpy as np


def _mean(a, b, arithmetic, dtype):
    if arithmetic:
        return (a + b) * dtype.type(0.5)
    total = a + b
    safe = np.where(total > 0, total, dtype.type(1.0))
    return np.where(total > 0, dtype.type(2.0) * a * b / safe, dtype.type(0.0)).astype(
        dtype, copy=False
    )


def _cf_faces(n):
    lo, hi = n // 4, 3 * n // 4
    t = np.arange(n)
    m = t >> 1
    lower = (t & 1) == 0
    cj = lo + m
    ci = lo + m
    zero = np.zeros(n, dtype=np.intp)
    one = np.ones(n, dtype=np.intp)
    n1 = np.full(n, n - 1, dtype=np.intp)
    n2 = np.full(n, n - 2, dtype=np.intp)
    lo1 = np.full(n, lo - 1, dtype=np.intp)
    hi0 = np.full(n, hi, dtype=np.intp)
    return [
        (zero, t, one, t, lo1, cj, (lo1, cj - 1), (lo1, cj + 1)),
        (n1, t, n2, t, hi0, cj, (hi0, cj - 1), (hi0, cj + 1)),
        (t, zero, t, one, ci, lo1, (ci - 1, lo1), (ci + 1, lo1)),
        (t, n1, t, n2, ci, hi0, (ci - 1, hi0), (ci + 1, hi0)),
    ], lower


def cell_level_apply(
    coeff,
    sx,
    sy,
    diag,
    inv,
    x,
    b,
    out,
    n,
    npatches,
    arithmetic,
    symmetric,
    mode,
    omega,
) -> None:
    """Apply the level operator (see cell_level_apply_pyccel.py)."""
    n = int(n)
    npatches = int(npatches)
    before = out.copy()
    if int(mode) == 3:
        np.divide(b, diag, out=out)
        out *= out.dtype.type(omega)
        npatches_i = npatches
        full = out.reshape((npatches_i, n, n))
        lo, hi = n // 4, 3 * n // 4
        for layer in range(npatches_i - 1):
            full[layer, lo:hi, lo:hi] = before.reshape((npatches_i, n, n))[
                layer, lo:hi, lo:hi
            ]
        return
    dtype = out.dtype
    sxv = sx.reshape((npatches, n, n))
    syv = sy.reshape((npatches, n, n))
    d = diag.reshape((npatches, n, n))
    X = x.reshape((npatches, n, n))
    B = b.reshape((npatches, n, n))
    view_out = out.reshape((npatches, n, n))
    np.multiply(d, X, out=view_out)
    if n > 1:
        view_out[:, :-1, :] -= sxv[:, :-1, :] * X[:, 1:, :]
        view_out[:, 1:, :] -= sxv[:, :-1, :] * X[:, :-1, :]
        view_out[:, :, :-1] -= syv[:, :, :-1] * X[:, :, 1:]
        view_out[:, :, 1:] -= syv[:, :, :-1] * X[:, :, :-1]
    if npatches > 1:
        sides, lower = _cf_faces(n)
        xflat = x.ravel()
        cflat = coeff

        def ids(off, i, j):
            return off + i * n + j

        pos = 0
        for layer in range(npatches - 1):
            off_f = (layer + 1) * n * n
            off_c = layer * n * n
            for tt in range(n):
                for fi, fj, ii, ij, cci, ccj, below, above in sides:
                    af = cflat[2 * pos]
                    ac = cflat[2 * pos + 1]
                    pos += 1
                    S = _mean(af, ac, arithmetic, dtype)
                    fi_i, fj_i = fi[tt], fj[tt]
                    ii_i, ij_i = ii[tt], ij[tt]
                    cci_i, ccj_i = cci[tt], ccj[tt]
                    bi, bj = below[0][tt], below[1][tt]
                    ai, aj = above[0][tt], above[1][tt]
                    xf = xflat[ids(off_f, fi_i, fj_i)]
                    xc = xflat[ids(off_c, cci_i, ccj_i)]
                    xb = xflat[ids(off_c, bi, bj)]
                    xa = xflat[ids(off_c, ai, aj)]
                    ii_id = ids(off_f, ii_i, ij_i)
                    f_ids = ids(off_f, fi_i, fj_i)
                    c_ids = ids(off_c, cci_i, ccj_i)
                    b_ids = ids(off_c, bi, bj)
                    a_ids = ids(off_c, ai, aj)
                    is_lower = bool(lower[tt])
                    if symmetric:
                        Ssym = dtype.type(2.0 / 3.0) * S
                        wc = dtype.type(15.0 / 16.0)
                        wb = (
                            dtype.type(5.0 / 32.0)
                            if is_lower
                            else dtype.type(-3.0 / 32.0)
                        )
                        wa = (
                            dtype.type(-3.0 / 32.0)
                            if is_lower
                            else dtype.type(5.0 / 32.0)
                        )
                        diff = xf - wc * xc - wb * xb - wa * xa
                        tval = Ssym * diff
                        out[f_ids] += tval - Ssym * xf
                        out[c_ids] -= wc * tval + Ssym * wc * wc * xc
                        out[b_ids] -= wb * tval + Ssym * wb * wb * xb
                        out[a_ids] -= wa * tval + Ssym * wa * wa * xa
                    else:
                        wb = (
                            dtype.type(1.0 / 12.0)
                            if is_lower
                            else dtype.type(-1.0 / 20.0)
                        )
                        wa = (
                            dtype.type(-1.0 / 20.0)
                            if is_lower
                            else dtype.type(1.0 / 12.0)
                        )
                        fl = S * (
                            dtype.type(-0.2) * xflat[ii_id]
                            - dtype.type(1.0 / 3.0) * xf
                            + dtype.type(0.5) * xc
                            + wb * xb
                            + wa * xa
                        )
                        out[f_ids] -= fl + dtype.type(1.0 / 3.0) * S * xf
                        out[c_ids] += fl - dtype.type(0.5) * S * xc
    if int(mode) == 1:
        np.subtract(B, view_out, out=view_out)
    elif int(mode) == 2:
        resid = B - view_out
        view_out[:] = X + dtype.type(omega) * resid / diag.reshape((npatches, n, n))
    if npatches > 1:
        lo, hi = n // 4, 3 * n // 4
        old = before.reshape((npatches, n, n))
        for layer in range(npatches - 1):
            view_out[layer, lo:hi, lo:hi] = old[layer, lo:hi, lo:hi]
