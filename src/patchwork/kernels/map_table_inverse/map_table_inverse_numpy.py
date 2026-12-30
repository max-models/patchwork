"""The NumPy version of the ``map_table_inverse`` kernel."""

import numpy as np


def _evaluate_jacobian(table, positions, nx, ny, inverse_hx, inverse_hy):
    """The 2 x 2 Jacobian in cell coordinates at positions ``(2, N)``."""
    table = np.asarray(table, dtype=float).reshape(nx, ny, 4, 4, 2)
    count = positions.shape[1]
    jacobian = np.empty((4, count))
    chunk = 65536
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        raw_x = positions[0, start:stop] * inverse_hx
        raw_y = positions[1, start:stop] * inverse_hy
        ix = np.clip(
            np.floor(np.where(np.isfinite(raw_x), raw_x, 0.0)).astype(np.int64),
            0,
            nx - 1,
        )
        iy = np.clip(
            np.floor(np.where(np.isfinite(raw_y), raw_y, 0.0)).astype(np.int64),
            0,
            ny - 1,
        )
        s = raw_x - ix
        t = raw_y - iy
        c = table[ix, iy]
        for axis in range(2):
            q = c[:, :, :, axis]
            q0, q1, q2, q3 = q[:, :, 0], q[:, :, 1], q[:, :, 2], q[:, :, 3]
            r = q0 + t[:, None] * (q1 + t[:, None] * (q2 + t[:, None] * q3))
            d = q1 + t[:, None] * (2.0 * q2 + t[:, None] * (3.0 * q3))
            jacobian[2 * axis, start:stop] = r[:, 1] + s * (
                2.0 * r[:, 2] + s * (3.0 * r[:, 3])
            )
            jacobian[2 * axis + 1, start:stop] = d[:, 0] + s * (
                d[:, 1] + s * (d[:, 2] + s * d[:, 3])
            )
    return jacobian


def map_table_inverse(
    table: "float[:]",
    guess: "float[:]",
    positions: "float[:,:]",
    logical: "float[:,:]",
    failed: "int32[:]",  # noqa: F821 -- a Pyccel type
    nx: int,
    ny: int,
    lower_x: float,
    lower_y: float,
    inverse_hx: float,
    inverse_hy: float,
    lookup_lower_x: float,
    lookup_lower_y: float,
    lookup_inverse_x: float,
    lookup_inverse_y: float,
    lookup_size: int,
    periodic_x: int,
    periodic_y: int,
    max_steps: int,
    into_box: int,
    upper_x: float,
    upper_y: float,
) -> None:
    """Invert the table at the physical positions into logical, reporting failures.

    With ``into_box`` the points are clipped to the box, and those that failed or are not
    finite count as failed and lie at its lower corner.
    """
    x = np.asarray(positions[0], dtype=float)
    y = np.asarray(positions[1], dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    nan = (x - x) + (y - y)  # NaN where x or y is non-finite
    logical[0] = nan
    logical[1] = nan
    failed[:] = 0
    if into_box:
        logical[0], logical[1] = lower_x, lower_y
        failed[~finite] = 1
    if not finite.any():
        return
    chosen = np.flatnonzero(finite)
    gx = np.floor((x[chosen] - lookup_lower_x) * lookup_inverse_x).astype(np.int64)
    gy = np.floor((y[chosen] - lookup_lower_y) * lookup_inverse_y).astype(np.int64)
    gx = np.clip(gx, 0, lookup_size - 1)
    gy = np.clip(gy, 0, lookup_size - 1)
    entry = gx * lookup_size + gy
    guess = np.asarray(guess, dtype=float)
    s = guess[2 * entry].copy()
    t = guess[2 * entry + 1].copy()
    active = np.ones(chosen.size, dtype=bool)
    for _ in range(int(max_steps)):
        if not active.any():
            break
        if periodic_x:
            s[active] = s[active] - nx * np.floor(s[active] / nx)
        if periodic_y:
            t[active] = t[active] - ny * np.floor(t[active] / ny)
        here = np.flatnonzero(active)
        sx = s[here]
        sy = t[here]
        jacobian = _evaluate_jacobian(
            table,
            np.stack([sx, sy]),
            nx,
            ny,
            1.0,
            1.0,
        )
        raw_x = sx
        raw_y = sy
        ix = np.clip(np.floor(raw_x).astype(np.int64), 0, nx - 1)
        iy = np.clip(np.floor(raw_y).astype(np.int64), 0, ny - 1)
        # evaluate F from the same table
        table4 = np.asarray(table, dtype=float).reshape(nx, ny, 4, 4, 2)
        c = table4[ix, iy]
        s_local = raw_x - ix
        t_local = raw_y - iy
        value = np.empty((2, here.size))
        for axis in range(2):
            q = c[:, :, :, axis]
            r = q[:, :, 0] + t_local[:, None] * (
                q[:, :, 1]
                + t_local[:, None] * (q[:, :, 2] + t_local[:, None] * q[:, :, 3])
            )
            value[axis] = r[:, 0] + s_local * (
                r[:, 1] + s_local * (r[:, 2] + s_local * r[:, 3])
            )
        rx = value[0] - x[chosen[here]]
        ry = value[1] - y[chosen[here]]
        determinant = jacobian[0] * jacobian[3] - jacobian[1] * jacobian[2]
        ds = (jacobian[3] * rx - jacobian[1] * ry) / determinant
        dt = (jacobian[0] * ry - jacobian[2] * rx) / determinant
        s[here] -= ds
        t[here] -= dt
        converged = np.abs(ds) + np.abs(dt) < 1e-11
        active[here[converged]] = False
    if periodic_x:
        s = s - nx * np.floor(s / nx)
        s = np.where(s < 0.0, 0.0, s)
    if periodic_y:
        t = t - ny * np.floor(t / ny)
        t = np.where(t < 0.0, 0.0, t)
    logical[0, chosen] = lower_x + s / inverse_hx
    logical[1, chosen] = lower_y + t / inverse_hy
    failed[chosen[active]] = 1
    if into_box:
        for values, lower, upper in zip(
            logical, (lower_x, lower_y), (upper_x, upper_y), strict=True
        ):
            values[failed != 0] = lower
            np.clip(values, lower, upper, out=values)
