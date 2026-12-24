"""Spike prototype: cut-cell diffusion with volume fractions and small-cell redistribution.

Standalone NumPy/SciPy (no production patchwork changes).  Builds
1D and 2D cell-centred finite-volume diffusion operators with fluid volume
fractions ``theta`` and face apertures, applies AMReX EB's flux redistribution
formula (``amrex_flux_redistribute`` in
``Src/EB/AMReX_EB_FluxRedistribute.cpp``) to the explicit divergence, and
records conservation, conditioning, convergence and explicit-stability limits
for sliver fractions 1e-6..1e-12 and a body touching a domain face.

Run: ``uv run python prototypes/cutcell_subcycling/cutcell_diffusion.py``
Prints one JSON line.
"""

from __future__ import annotations

import json
import time

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def build_1d(n: int, theta_last: float):
    """1D fluid [0, (n-1+theta)h], body to the right (Dirichlet both ends)."""
    h = 1.0 / n
    theta = np.ones(n)
    theta[-1] = theta_last
    volume = theta * h
    # cell centroids: full cells at centers, last (cut) at its fluid centroid
    x = (np.arange(n) + 0.5) * h
    x[-1] = (n - 1 + 0.5 * theta_last) * h
    r = np.zeros((n, n))
    # left Dirichlet at x = 0
    g_left = 1.0 / (x[0] - 0.0)
    r[0, 0] += g_left
    # interior faces (full aperture)
    for i in range(n - 1):
        d = x[i + 1] - x[i]
        g = 1.0 / d
        r[i, i] += g
        r[i + 1, i + 1] += g
        r[i, i + 1] -= g
        r[i + 1, i] -= g
    # embedded Dirichlet at x_b = (n-1+theta)h, distance from cut centroid
    x_b = (n - 1 + theta_last) * h
    d_b = x_b - x[-1]
    g_b = 1.0 / d_b
    r[-1, -1] += g_b
    neighbours = [
        [j for j in (i - 1, i + 1) if 0 <= j < n and theta[j] > 0.0] for i in range(n)
    ]
    return r, volume, theta, x, x_b, g_left, g_b, neighbours


def redistributed_rate(divc, theta, neighbours):
    """AMReX EB flux redistribution on a divergence/rate per full-cell volume.

    ``divc`` is the raw rate; ``vfrac`` is ``theta``; the weights are one
    (``use_wts_in_divnc=False``).  Returns ``divc + optmp`` exactly as
    ``amrex_flux_redistribute`` computes in step 2 and step 3.
    """
    divc = np.asarray(divc, dtype=float)
    n = divc.size
    optmp = np.zeros(n)
    cut = (theta > 0.0) & (theta < 1.0)
    delm = np.zeros(n)
    for i in np.flatnonzero(cut):
        nb = neighbours[i]
        if not nb:
            continue
        vtot = sum(theta[j] for j in nb)
        divnc = sum(theta[j] * divc[j] for j in nb) / vtot
        optmp[i] = (1.0 - theta[i]) * (divnc - divc[i])
        delm[i] = -theta[i] * optmp[i]
    for i in np.flatnonzero(cut):
        nb = neighbours[i]
        if not nb:
            continue
        vtot = sum(theta[j] for j in nb)
        for j in nb:
            optmp[j] += delm[i] / vtot
    return divc + optmp


def build_2d_rect(n: int, bx: float, ylo: float, yhi: float):
    """2D unit square with the body [0,bx] x [ylo,yhi] (touches left face)."""
    h = 1.0 / n
    xs = np.arange(n + 1) * h
    ys = np.arange(n + 1) * h
    # exact body area and first moments inside each cell
    body_area = np.zeros((n, n))
    body_cx = np.zeros((n, n))
    body_cy = np.zeros((n, n))
    for i in range(n):
        x0 = xs[i]
        x1 = min(xs[i + 1], bx)
        ox = max(0.0, x1 - x0)
        if ox <= 0.0:
            continue
        for j in range(n):
            y0 = max(ys[j], ylo)
            y1 = min(ys[j + 1], yhi)
            oy = max(0.0, y1 - y0)
            if oy <= 0.0:
                continue
            body_area[i, j] = ox * oy
            # moments of rectangle [xs[i],x1] x [y0,y1]
            body_cx[i, j] = 0.5 * (xs[i] + x1) * ox * oy
            body_cy[i, j] = 0.5 * (y0 + y1) * ox * oy
    cell_area = h * h
    theta = 1.0 - body_area / cell_area
    theta = np.where(theta < 1.0e-15, 0.0, np.clip(theta, 0.0, 1.0))
    # fluid centroid of every cell: (cell moment - body moment) / fluid area
    cx = (np.arange(n) + 0.5) * h
    cy = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    fluid_cx = X.copy()
    fluid_cy = Y.copy()
    fluid = theta > 0.0
    fluid_cx[fluid] = (X[fluid] * cell_area - body_cx[fluid]) / (
        theta[fluid] * cell_area
    )
    fluid_cy[fluid] = (Y[fluid] * cell_area - body_cy[fluid]) / (
        theta[fluid] * cell_area
    )
    # face apertures (open length) between adjacent fluid cells
    # vertical face at x = xs[i+1], y in [ys[j], ys[j+1]]
    apx = np.zeros((n + 1, n))
    for i in range(n + 1):
        fx = xs[i]
        for j in range(n):
            if fx < bx:
                covered = max(0.0, min(ys[j + 1], yhi) - max(ys[j], ylo))
            else:
                covered = 0.0
            apx[i, j] = max(0.0, h - covered)
    apy = np.zeros((n, n + 1))
    for j in range(n + 1):
        fy = ys[j]
        for i in range(n):
            if ylo <= fy <= yhi:
                covered = max(0.0, min(xs[i + 1], bx) - xs[i])
            else:
                covered = 0.0
            apy[i, j] = max(0.0, h - covered)
    # embedded boundary length inside each cut cell (vertical at bx, horizontal at ylo/yhi)
    lb = np.zeros((n, n))
    for i in range(n):
        if xs[i] < bx < xs[i + 1]:
            for j in range(n):
                ov = max(0.0, min(ys[j + 1], yhi) - max(ys[j], ylo))
                lb[i, j] += ov
    for j in range(n):
        for ywall in (ylo, yhi):
            if ys[j] < ywall < ys[j + 1]:
                for i in range(n):
                    ov = max(0.0, min(xs[i + 1], bx) - xs[i])
                    lb[i, j] += ov
    # face conductances and 8-neighbour connectivity (all touching fluid cells)
    nbrs: list[list[int]] = [[] for _ in range(n * n)]
    # build sparse operator over fluid cells only, with outer Dirichlet (0)
    idx = -np.ones((n, n), dtype=int)
    cells = [(i, j) for i in range(n) for j in range(n) if theta[i, j] > 0.0]
    for k, (i, j) in enumerate(cells):
        idx[i, j] = k
    m = len(cells)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    diag = np.zeros(m)
    # edges between fluid cells
    for i in range(n + 1):
        for j in range(n):
            if not (0 < i < n):
                continue  # domain boundary faces handled below
            if apx[i, j] <= 0.0:
                continue
            i0, i1 = i - 1, i
            if theta[i0, j] <= 0.0 or theta[i1, j] <= 0.0:
                continue
            d = abs(fluid_cx[i1, j] - fluid_cx[i0, j])
            if d <= 1e-15:
                d = h
            g = apx[i, j] / d
            a, b = int(idx[i0, j]), int(idx[i1, j])
            diag[a] += g
            diag[b] += g
            rows += [a, b]
            cols += [b, a]
            vals += [-g, -g]
    for i in range(n):
        for j in range(n + 1):
            if not (0 < j < n):
                continue
            if apy[i, j] <= 0.0:
                continue
            j0, j1 = j - 1, j
            if theta[i, j0] <= 0.0 or theta[i, j1] <= 0.0:
                continue
            d = abs(fluid_cy[i, j1] - fluid_cy[i, j0])
            if d <= 1e-15:
                d = h
            g = apy[i, j] / d
            a, b = int(idx[i, j0]), int(idx[i, j1])
            diag[a] += g
            diag[b] += g
            rows += [a, b]
            cols += [b, a]
            vals += [-g, -g]
    # outer domain boundary Dirichlet u = 0 on the four walls (open length)
    for i in range(n):
        for j in range(n):
            if theta[i, j] <= 0.0:
                continue
            a = int(idx[i, j])
            # left wall x=0: face at xs[0], open length apy? vertical wall length open = h - body overlap at x=0
            # open length of left/right face = apx at x=0 or n
            for face_i, face_x0 in ((0, xs[0]), (n, xs[n])):
                if i == (0 if face_i == 0 else n - 1):
                    open_len = apx[face_i, j]
                    if open_len > 0.0:
                        d = abs(fluid_cx[i, j] - face_x0)
                        if d <= 1e-15:
                            d = 0.5 * h
                        diag[a] += open_len / d
            for face_j, face_y0 in ((0, ys[0]), (n, ys[n])):
                if j == (0 if face_j == 0 else n - 1):
                    open_len = apy[i, face_j]
                    if open_len > 0.0:
                        d = abs(fluid_cy[i, j] - face_y0)
                        if d <= 1e-15:
                            d = 0.5 * h
                        diag[a] += open_len / d
            # embedded boundary Dirichlet: distance approx V/(2 Lb) for a strip
            if lb[i, j] > 0.0:
                db = theta[i, j] * h * h / (2.0 * lb[i, j])
                diag[a] += lb[i, j] / db
    rows += list(range(m))
    cols += list(range(m))
    vals += list(diag)
    L = sp.csr_matrix((vals, (rows, cols)), shape=(m, m))
    volume2d = theta * h * h
    volumes = np.array([volume2d[i, j] for i, j in cells])
    # 8-neighbour connectivity for flux redistribution
    for i, j in cells:
        a = int(idx[i, j])
        nb = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n and theta[ii, jj] > 0.0:
                    nb.append(int(idx[ii, jj]))
        nbrs[a] = nb
    return L, volumes, theta.ravel(), idx, (fluid_cx, fluid_cy), cells, lb, nbrs


def spectral_dt_1d(L, volume):
    """Largest stable explicit dt and eigenvalue of the 1D diffusion operator."""
    """Largest stable explicit dt for u_new = u - dt * L u / volume."""
    lam_max = float(np.max(sla.eigvalsh(L.toarray(), np.diag(volume))))
    return 2.0 / lam_max, lam_max


def redistribution_update_matrix(L, volume, theta, neighbours):
    """Matrix A such that u_new = u + dt * A u with flux redistribution."""
    inv_v = 1.0 / volume
    raw = -(L.toarray() * inv_v[:, None])  # divc = -L u / V
    cols = []
    for c in range(L.shape[0]):
        divc = raw[:, c]
        rate = redistributed_rate(divc, theta, neighbours)
        cols.append(rate)
    return np.column_stack(cols)


def main() -> int:
    """Run the 1D/2D cut-cell diffusion and redistribution measurements."""
    report = {"prototype": "cut_cell_diffusion", "one_rank_cpu": True}
    # 1D steady and conditioning
    rows_1d = []
    for n in (16, 32, 64):
        errs = []
        for theta in (1.0, 1.0e-1, 1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12):
            r, volume, th, x, xb, g_left, g_b, nbrs = build_1d(n, theta)
            L = sp.csr_matrix(r)
            f = 1.0
            b = volume * f
            u = spla.spsolve(L, b)
            exact = 0.5 * x * (xb - x)
            err = float(np.max(np.abs(u - exact)))
            res = float(np.linalg.norm(L @ u - b) / np.linalg.norm(b))
            # mass-source balance: sum(Lu) should equal boundary flux (g*u at Dirichlet ends)
            balance = float(
                abs(np.sum(L @ u) - (g_left * u[0] + g_b * u[-1]))
                / max(abs(np.sum(L @ u)), 1e-300)
            )
            arr = L.toarray()
            cond = float(np.linalg.cond(arr))
            d = 1.0 / np.sqrt(np.diag(arr))
            scaled = arr * d[:, None] * d[None, :]
            cond_scaled = float(np.linalg.cond(scaled))
            if n == 32:
                rows_1d.append(
                    {
                        "theta": theta,
                        "cond": cond,
                        "cond_jacobi_scaled": cond_scaled,
                        "residual": res,
                        "max_error": err,
                        "balance": balance,
                    }
                )
            errs.append(err)
        if n == 32:
            report["1d_sliver"] = rows_1d
    # 1D convergence at fixed theta = 0.37 (body starts inside last cell)
    conv = []
    for n in (16, 32, 64, 128):
        theta = 0.37
        r, volume, th, x, xb, g_left, g_b, nbrs = build_1d(n, theta)
        L = sp.csr_matrix(r)
        b = volume * 1.0
        u = spla.spsolve(L, b)
        exact = 0.5 * x * (xb - x)
        conv.append(
            {
                "n": n,
                "theta": theta,
                "max_error": float(np.max(np.abs(u - exact))),
                "l2_error": float(
                    np.sqrt(np.sum(volume * (u - exact) ** 2) / np.sum(volume))
                ),
            }
        )
    orders = [
        float(np.log2(conv[i]["max_error"] / conv[i + 1]["max_error"]))
        for i in range(len(conv) - 1)
    ]
    report["1d_convergence"] = {"levels": conv, "max_order": orders}

    # Merged-cell reference: fold the last cut cell into its full neighbour.
    merged = []
    for n in (16, 32, 64):
        for theta in (1.0, 1.0e-1, 1.0e-6, 1.0e-12):
            # active cells: full cells 0..n-2, last one merged with cut cell n-1
            h = 1.0 / n
            xb = (n - 1 + theta) * h
            m = n - 1
            centres = (np.arange(m) + 0.5) * h
            volumes = np.full(m, h)
            # merged last cell covers [(n-1.5)h, xb] fluid length (1+theta)h
            volumes[-1] = (1.0 + theta) * h
            centres[-1] = 0.5 * ((n - 1.5) * h + xb)
            A = np.zeros((m, m))
            g_left = 1.0 / (centres[0] - 0.0)
            A[0, 0] += g_left
            for i in range(m - 1):
                g = 1.0 / (centres[i + 1] - centres[i])
                A[i, i] += g
                A[i + 1, i + 1] += g
                A[i, i + 1] -= g
                A[i + 1, i] -= g
            gb = 1.0 / (xb - centres[-1])
            A[-1, -1] += gb
            b = volumes * 1.0
            u = np.linalg.solve(A, b)
            exact = 0.5 * centres * (xb - centres)
            merged.append(
                {
                    "n": n,
                    "theta": theta,
                    "cond": float(np.linalg.cond(A)),
                    "max_error": float(np.max(np.abs(u - exact))),
                    "residual": float(np.linalg.norm(A @ u - b) / np.linalg.norm(b)),
                }
            )
    report["1d_merged_reference"] = merged

    # 1D explicit stability with and without redistribution
    stab = []
    for theta in (1.0, 1.0e-1, 1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12):
        n = 16
        r, volume, th, x, xb, g_left, g_b, nbrs = build_1d(n, theta)
        L = sp.csr_matrix(r)
        dt_raw, lam = spectral_dt_1d(L, volume)
        A = redistribution_update_matrix(L, volume, th, nbrs)
        eig = np.linalg.eigvals(A)
        # stable explicit dt from the explicit flux-redistributed operator
        lam_red = float(np.max(-np.real(eig)))
        dt_red = 2.0 / lam_red if lam_red > 0 else float("inf")
        # conservation of redistribution correction: volume^T (F(div)-div)=0
        raw = -(L.toarray() / volume[:, None])
        F = np.column_stack([redistributed_rate(raw[:, c], th, nbrs) for c in range(n)])
        corr = F - raw
        leak = float(np.max(np.abs(volume @ corr)))
        stab.append(
            {
                "theta": theta,
                "dt_raw": dt_raw,
                "dt_redistributed": dt_red,
                "gain": dt_red / dt_raw,
                "mass_leak_at_roundoff": leak,
            }
        )
    report["1d_explicit_stability"] = stab

    # 2D rectangle body touching lower-left corner and left/bottom domain faces
    nest = []
    for n in (8, 16, 32):
        t0 = time.perf_counter()
        L2, vol, th, idx, cent, cells, lb, nbrs = build_2d_rect(n, 0.4, 0.0, 0.4)
        t_build = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = vol * 1.0
        u = spla.spsolve(L2, b)
        t_solve = time.perf_counter() - t0
        res = float(np.linalg.norm(L2 @ u - b) / np.linalg.norm(b))
        cond = float(np.linalg.cond(L2.toarray())) if L2.shape[0] <= 260 else None
        nest.append(
            {
                "n": n,
                "fluid_cells": int(L2.shape[0]),
                "cut_cells": int(np.sum((th > 0) & (th < 1))),
                "body_cells": int(np.sum(th == 0)),
                "build_s": t_build,
                "solve_s": t_solve,
                "residual": res,
                "cond": cond,
                "min_theta": float(np.min(th[(th > 0) & (th < 1)], initial=1.0)),
            }
        )
    report["2d_corner_body"] = nest

    # 2D sliver column: body [0, bx] x [0.25, 0.75], bx=(k+1-eps)h
    slivers = []
    for n in (16, 32):
        k = n // 2 - 1
        rows = []
        for eps_theta in (1.0e-1, 1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12):
            bx = (k + 1.0 - eps_theta) / n
            L2, vol, th, idx, cent, cells, lb, nbrs = build_2d_rect(n, bx, 0.26, 0.74)
            rows.append(
                {
                    "n": n,
                    "theta": eps_theta,
                    "bx": bx,
                    "cells": int(L2.shape[0]),
                    "residual": float(
                        np.linalg.norm(L2 @ spla.spsolve(L2, vol) - vol)
                        / np.linalg.norm(vol)
                    ),
                    "cond": float(np.linalg.cond(L2.toarray()))
                    if L2.shape[0] <= 260
                    else None,
                    "cond_jacobi_scaled": (
                        float(
                            np.linalg.cond(
                                (
                                    lambda arr: (
                                        arr
                                        * (1.0 / np.sqrt(np.diag(arr)))[:, None]
                                        * (1.0 / np.sqrt(np.diag(arr)))[None, :]
                                    )
                                )(L2.toarray())
                            )
                        )
                        if L2.shape[0] <= 260
                        else None
                    ),
                }
            )
        slivers.extend(rows)
    report["2d_sliver"] = slivers
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
