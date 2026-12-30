"""The NumPy version of the ``core_disc_map`` kernel: point and Jacobian of the core disc."""

import numpy as np


def core_disc_map(
    positions: "float[:,:]",
    values: "float[:,:]",
    jacobian: "float[:,:]",
    core: float,
    half_side: float,
    radius: float,
) -> None:
    """Write the point ``(2, N)`` and Jacobian ``(4, N)`` of the core-disc map."""
    positions = np.asarray(positions, dtype=float)
    c, a, big = float(core), float(half_side), float(radius)
    size = int(positions.shape[1])
    if size == 0:
        return
    u = 2.0 * positions[0] - 1.0
    v = 2.0 * positions[1] - 1.0
    x = np.asarray(values)[0]
    y = np.asarray(values)[1]
    x.fill(0.0)
    y.fill(0.0)
    jac = np.asarray(jacobian).reshape(2, 2, size)
    jac.fill(0.0)
    inside = (np.abs(u) <= c) & (np.abs(v) <= c)
    scale = a / c
    x[inside], y[inside] = scale * u[inside], scale * v[inside]
    jac[0, 0, inside] = jac[1, 1, inside] = 2.0 * scale
    done = inside.copy()
    quarter = 0.25 * np.pi
    theta = quarter * c
    tolerance = 1.0e-12
    k = big / np.sqrt(2.0)
    corners = (
        (a, -a),
        (k, -k),
        (k, k),
        (big * np.cos(theta), big * np.sin(theta)),
    )
    (c00x, c00y), (c10x, c10y), (c01x, c01y), (c11x, c11y) = corners
    for turn in range(4):
        cq, sq = np.cos(-turn * 0.5 * np.pi), np.sin(-turn * 0.5 * np.pi)
        ur, vr = cq * u - sq * v, sq * u + cq * v
        block = (
            ~done
            & (ur >= c - tolerance)
            & (ur <= 1.0 + tolerance)
            & (vr >= -c - tolerance)
            & (vr <= 1.0 + tolerance)
        )
        if not block.any():
            continue
        ub, vb = ur[block], vr[block]
        s = (ub - c) / (1.0 - c)
        t = (vb + c) / (1.0 + c)
        weight = np.clip((vb - c) / (1.0 - c), 0.0, None)
        below = vb <= c
        left_x = np.where(below, a, a + weight * (k - a))
        left_y = np.where(below, a * vb / c, a + weight * (k - a))
        left_dx = np.where(below, 0.0, (k - a) / (1.0 - c))
        left_dy = np.where(below, a / c, (k - a) / (1.0 - c))
        wb = (ub - c) / (1.0 - c)
        bottom_x, bottom_y = a + wb * (k - a), -a + wb * (a - k)
        bottom_dx, bottom_dy = (k - a) / (1.0 - c), (a - k) / (1.0 - c)
        phi_r = -quarter + (theta + quarter) * (vb + c) / (1.0 + c)
        right_x, right_y = big * np.cos(phi_r), big * np.sin(phi_r)
        rate_r = (theta + quarter) / (1.0 + c)
        right_dx, right_dy = -right_y * rate_r, right_x * rate_r
        phi_t = quarter - quarter * (ub - c)
        top_x, top_y = big * np.cos(phi_t), big * np.sin(phi_t)
        top_dx, top_dy = top_y * quarter, -top_x * quarter
        one_s, one_t = 1.0 - s, 1.0 - t
        bilinear_x = (
            one_s * one_t * c00x + s * one_t * c10x + one_s * t * c01x + s * t * c11x
        )
        bilinear_y = (
            one_s * one_t * c00y + s * one_t * c10y + one_s * t * c01y + s * t * c11y
        )
        sx = -one_t * c00x + one_t * c10x - t * c01x + t * c11x
        sy = -one_t * c00y + one_t * c10y - t * c01y + t * c11y
        tx = -one_s * c00x - s * c10x + one_s * c01x + s * c11x
        ty = -one_s * c00y - s * c10y + one_s * c01y + s * c11y
        px = one_s * left_x + s * right_x + one_t * bottom_x + t * top_x - bilinear_x
        py = one_s * left_y + s * right_y + one_t * bottom_y + t * top_y - bilinear_y
        fux = (right_x - left_x - sx) / (1.0 - c) + one_t * bottom_dx + t * top_dx
        fuy = (right_y - left_y - sy) / (1.0 - c) + one_t * bottom_dy + t * top_dy
        fvx = one_s * left_dx + s * right_dx + (top_x - bottom_x - tx) / (1.0 + c)
        fvy = one_s * left_dy + s * right_dy + (top_y - bottom_y - ty) / (1.0 + c)
        back_c, back_s = cq, -sq
        x[block] = back_c * px - back_s * py
        y[block] = back_s * px + back_c * py
        right = np.array([[fux, fvx], [fuy, fvy]])
        rotate = np.array([[back_c, -back_s], [back_s, back_c]])
        forward = np.array([[cq, -sq], [sq, cq]])
        jac[:, :, block] = 2.0 * np.einsum("ij,jk...,kl->il...", rotate, right, forward)
        done |= block
