"""The NumPy version of the compiled structured cell Krylov solver."""

from typing import Any

import numpy as np
from scipy.linalg import get_blas_funcs

from patchwork.kernels.cell_level_apply.cell_level_apply_numpy import (
    cell_level_apply as _apply,
)
from patchwork.kernels.cell_transfer.cell_transfer_numpy import (
    cell_transfer as _transfer,
)


def coarsest_solve(factor, cells, band, b):
    """The solution on the coarsest level, from its dense inverse or its banded factor.

    With ``band`` cells below the diagonal, row ``j`` of ``factor`` holds ``1 / D_j`` and
    the entries of column ``j`` of ``L`` below its unit diagonal, for the matrix ``L D L^T``.
    """
    if not band:
        return factor.reshape((cells, cells)) @ b
    columns = factor.reshape((cells, band + 1)).T  # as BLAS stores a lower band
    solve: Any = get_blas_funcs("tbsv", (factor,))
    x = solve(band, columns, b.astype(factor.dtype), lower=1, diag=1)
    return solve(band, columns, x * columns[0], lower=1, diag=1, trans=1)


def cell_solve(
    data,
    meta,
    outer_sx,
    outer_sy,
    outer_cf,
    outer_side,
    b,
    x,
    r,
    p,
    v,
    z,
    t,
    stats,
    m,
    n,
    npatches,
    nlevels,
    arithmetic,
    symmetric,
    max_iterations,
    rtol,
    omega,
    smoothing_steps,
    extra_smoothing,
    reaction,
    vol0,
    boundary_mask,
) -> None:
    """Solve by BiCGStab with the packed structured V-cycle (see cell_solve_pyccel.py)."""
    m = int(m)
    n = int(n)
    npatches = int(npatches)
    nl = int(nlevels)
    members = {
        "sx": 4,
        "sy": 5,
        "diag": 6,
        "inv": 7,
        "cf": 8,
        "buf0": 9,
        "buf1": 10,
        "rhs": 11,
        "coarse_inv": 12,
    }
    views = []
    mr = np.asarray(meta).reshape((nl, 16))
    for layer in range(nl):
        lv = {}
        for key, col in members.items():
            off = int(mr[layer, col])
            if key == "cf":
                P = int(mr[layer, 2])
                size = 0 if P < 2 else int(mr[layer, 1]) * 8 * (P - 1)
            elif key == "coarse_inv":
                cells, band = int(mr[layer, 13]), int(mr[layer, 14])
                size = cells * (band + 1 if band else cells)
            else:
                size = int(mr[layer, 3])
            lv[key] = data[off : off + size] if size else data[:0]
        lv["kind"] = int(mr[layer, 0])
        lv["n"] = int(mr[layer, 1])
        lv["P"] = int(mr[layer, 2])
        lv["dense"] = int(mr[layer, 3])
        lv["band"] = int(mr[layer, 14])
        views.append(lv)
    x = np.asarray(x)
    x.fill(0.0)

    def apply_level(lv, xx, bb, out, mode, om):
        _apply(
            lv["cf"],
            lv["sx"],
            lv["sy"],
            lv["diag"],
            lv["inv"],
            xx,
            bb,
            out,
            lv["n"],
            lv["P"],
            int(arithmetic),
            int(symmetric),
            int(mode),
            float(om),
        )

    def vcycle(idx, bb):
        lv = views[idx]
        if idx + 1 == nl:
            out = lv["buf0"]
            out[:] = coarsest_solve(lv["coarse_inv"], lv["dense"], lv["band"], bb)
            return out
        xx = lv["buf0"]
        work = lv["buf1"]
        extra = 1 if (int(extra_smoothing) and idx >= 2 and smoothing_steps > 0) else 0
        nu = int(smoothing_steps) + extra
        if nu >= 1:
            apply_level(lv, bb, bb, xx, 3, omega)
            for _ in range(1, nu):
                apply_level(lv, xx, bb, work, 2, omega)
                xx, work = work, xx
        else:
            xx.fill(0.0)
        apply_level(lv, xx, bb, work, 1, omega)
        child = views[idx + 1]
        child_b = child["rhs"]
        if child["kind"] == 0:
            _transfer(work, child_b, lv["n"], lv["P"], 1, boundary_mask)
        else:
            _transfer(work, child_b, lv["n"], 1, 3, boundary_mask)
        child_x = vcycle(idx + 1, child_b)
        if child["kind"] == 0:
            _transfer(child_x, xx, lv["n"], lv["P"], 4, boundary_mask)
        else:
            _transfer(child_x, xx, lv["n"], 1, 5, boundary_mask)
        apply_level(lv, xx, bb, work, 2, omega)
        for _ in range(extra):
            apply_level(lv, work, bb, xx, 2, omega)
            xx, work = work, xx
        return work

    def outer_apply(inp, out):
        # Reconstruct the base diagonal on the fly and add the full CF terms.
        dtype = out.dtype
        X = inp.reshape((npatches, n, n))
        view_out = out.reshape((npatches, n, n))
        SX = outer_sx.reshape((npatches, n, n))
        SY = outer_sy.reshape((npatches, n, n))
        vol = float(vol0)
        for layer in range(npatches):
            rv = dtype.type(reaction * vol)
            sxl = SX[layer]
            syl = SY[layer]
            d = np.full((n, n), rv, dtype=dtype)
            d[1:, :] += sxl[:-1, :]
            d += sxl
            d[:, 1:] += syl[:, :-1]
            d += syl
            if layer == 0:
                if boundary_mask & 1:
                    d[0, :] += dtype.type(2.0) * outer_side[:n]
                if boundary_mask & 2:
                    d[-1, :] += dtype.type(2.0) * outer_side[n : 2 * n]
                if boundary_mask & 4:
                    d[:, 0] += dtype.type(2.0) * outer_side[2 * n : 3 * n]
                if boundary_mask & 8:
                    d[:, -1] += dtype.type(2.0) * outer_side[3 * n : 4 * n]
            xl = X[layer]
            o = d * xl
            if n > 1:
                o[:-1, :] -= sxl[:-1, :] * xl[1:, :]
                o[1:, :] -= sxl[:-1, :] * xl[:-1, :]
                o[:, :-1] -= syl[:, :-1] * xl[:, 1:]
                o[:, 1:] -= syl[:, :-1] * xl[:, :-1]
            view_out[layer] = o
            vol *= 0.25
        xflat = inp.ravel()
        lo, hi = n // 4, 3 * n // 4
        pos = 0
        for layer in range(npatches - 1):
            off_f = (layer + 1) * n * n
            off_c = layer * n * n
            for tt in range(n):
                m = tt // 2
                cj = lo + m
                ci = lo + m
                lower = (tt % 2) == 0
                faces = (
                    (0, tt, 1, tt, lo - 1, cj, (lo - 1, cj - 1), (lo - 1, cj + 1)),
                    (n - 1, tt, n - 2, tt, hi, cj, (hi, cj - 1), (hi, cj + 1)),
                    (tt, 0, tt, 1, ci, lo - 1, (ci - 1, lo - 1), (ci + 1, lo - 1)),
                    (tt, n - 1, tt, n - 2, ci, hi, (ci - 1, hi), (ci + 1, hi)),
                )
                for fi, fj, ii, ij, cci, ccj, below, above in faces:
                    af = outer_cf[2 * pos]
                    ac = outer_cf[2 * pos + 1]
                    pos += 1
                    if arithmetic:
                        S = dtype.type(0.5) * (af + ac)
                    elif af + ac > 0:
                        S = dtype.type(2.0) * af * ac / (af + ac)
                    else:
                        S = dtype.type(0.0)
                    fi_, fj_, ii_, ij_ = fi, fj, ii, ij
                    cci_, ccj_ = cci, ccj
                    f_id = off_f + fi_ * n + fj_
                    i_id = off_f + ii_ * n + ij_
                    c_id = off_c + cci_ * n + ccj_
                    b_id = off_c + below[0] * n + below[1]
                    a_id = off_c + above[0] * n + above[1]
                    if symmetric:
                        Ssym = dtype.type(2.0 / 3.0) * S
                        wc = dtype.type(15.0 / 16.0)
                        wb = (
                            dtype.type(5.0 / 32.0) if lower else dtype.type(-3.0 / 32.0)
                        )
                        wa = (
                            dtype.type(-3.0 / 32.0) if lower else dtype.type(5.0 / 32.0)
                        )
                        diff = (
                            xflat[f_id]
                            - wc * xflat[c_id]
                            - wb * xflat[b_id]
                            - wa * xflat[a_id]
                        )
                        t = Ssym * diff
                        out[f_id] += t
                        out[c_id] -= wc * t
                        out[b_id] -= wb * t
                        out[a_id] -= wa * t
                    else:
                        wb = (
                            dtype.type(1.0 / 12.0) if lower else dtype.type(-1.0 / 20.0)
                        )
                        wa = (
                            dtype.type(-1.0 / 20.0) if lower else dtype.type(1.0 / 12.0)
                        )
                        fl = S * (
                            dtype.type(-0.2) * xflat[i_id]
                            - dtype.type(1.0 / 3.0) * xflat[f_id]
                            + dtype.type(0.5) * xflat[c_id]
                            + wb * xflat[b_id]
                            + wa * xflat[a_id]
                        )
                        out[f_id] -= fl
                        out[c_id] += fl

    b_f = np.empty(m, dtype=np.asarray(data).dtype)

    def precondition(source, target):
        b_f[:] = source
        result = vcycle(0, b_f)
        target[:] = result

    bnorm = float(np.linalg.norm(b))
    stats[:] = 0.0
    stats[1] = 1.0
    if bnorm == 0.0:
        stats[1] = 0.0
        stats[2] = 1.0
        return
    r[:] = b
    rho = alpha = om = 1.0
    iterations = 0
    last_rel = 1.0
    converged = False
    failed = stalled = False
    restarted_at = np.inf
    while iterations < int(max_iterations):
        iterations += 1
        rho_new = float(np.dot(b, r))
        if not np.isfinite(rho_new) or rho_new == 0.0:
            failed = True
            break
        if iterations == 1:
            p[:] = r
        else:
            if om == 0.0 or not np.isfinite(om):
                failed = True
                break
            beta = (rho_new / rho) * (alpha / om)
            if not np.isfinite(beta):
                failed = True
                break
            p[:] = r + beta * (p - om * v)
        precondition(p, z)
        outer_apply(z, v)
        denom = float(np.dot(b, v))
        if denom == 0.0 or not np.isfinite(denom):
            failed = True
            break
        alpha = rho_new / denom
        x[:] += alpha * z
        r[:] -= alpha * v
        precondition(r, z)
        outer_apply(z, t)
        tt = float(np.dot(t, t))
        if tt == 0.0 or not np.isfinite(tt):
            failed = True
            break
        om = float(np.dot(t, r)) / tt
        if not np.isfinite(om):
            failed = True
            break
        x[:] += om * z
        r[:] -= om * t
        rho = rho_new
        if om == 0.0:
            failed = True
            break
        rnorm = float(np.linalg.norm(r))
        if rnorm <= rtol * bnorm:
            outer_apply(x, t)
            t[:] = b - t
            rel = float(np.linalg.norm(t)) / bnorm
            last_rel = rel
            if rel <= rtol:
                converged = True
                break
            if rel > 0.5 * restarted_at:
                stalled = True
                break
            restarted_at = rel
            r[:] = t
            p[:] = 0.0
            v[:] = 0.0
            rho = alpha = om = 1.0
    if not converged and not stalled:
        outer_apply(x, t)
        t[:] = b - t
        last_rel = float(np.linalg.norm(t)) / bnorm
    stats[0] = float(iterations)
    stats[1] = last_rel
    stats[2] = 1.0 if converged else 0.0
    stats[3] = 1.0 if failed else 2.0 if stalled else 0.0
