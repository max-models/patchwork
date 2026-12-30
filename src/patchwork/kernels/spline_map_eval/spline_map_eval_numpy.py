"""The NumPy version of the ``spline_map_eval`` kernel."""

import numpy as np


def spline_map_eval(
    coefficients: "float[:]",
    x_spans: "float[:]",
    lookup: "int[:]",
    positions: "float[:,:]",
    values: "float[:,:]",
    jacobian: "float[:,:]",
    nx: int,
    ny: int,
    nspans: int,
    bins: int,
    need_jacobian: int,
    lower_x: float,
    upper_x: float,
    inverse_bin: float,
    angle_inverse_h: float,
    period: float,
    inverse_period: float,
    center_x: float,
    center_y: float,
) -> None:
    """Evaluate F and DF of a cubic tensor-product B-spline map."""
    coefficients = np.asarray(coefficients, dtype=float)
    x_spans = np.asarray(x_spans, dtype=float).reshape(int(nspans), 18)
    lookup = np.asarray(lookup, dtype=np.int64)
    positions = np.asarray(positions, dtype=float)
    values = np.asarray(values, dtype=float)
    jacobian = np.asarray(jacobian, dtype=float)
    count = int(positions.shape[1])
    if count == 0:
        return
    x, y = positions[0], positions[1]
    finite = (x > -1.0e300) & (x < 1.0e300) & (y > -1.0e300) & (y < 1.0e300)
    safe_x = np.where(finite, x, float(lower_x))
    safe_y = np.where(finite, y, 0.0)
    held = np.clip(safe_x, float(lower_x), float(upper_x))
    in_domain = (held > lower_x) & (held < upper_x)
    index = np.floor((held - lower_x) * inverse_bin).astype(np.int64)
    index = np.clip(index, 0, int(bins) - 1)
    extreme = np.where(held <= lower_x, 0, int(nspans) - 1)
    span_index = np.where(in_domain, lookup[index], extreme)
    # advance if a bin holds several spans
    for _ in range(int(nspans)):
        ahead = (span_index + 1 < int(nspans)) & (
            x_spans[np.minimum(span_index + 1, int(nspans) - 1), 0] <= held
        )
        if not np.any(ahead & in_domain):
            break
        span_index = np.where(ahead & in_domain, span_index + 1, span_index)
    span = x_spans[span_index]
    inverse_h = span[:, 1]
    rx = (held - span[:, 0]) * inverse_h
    need = bool(need_jacobian)
    wx = np.empty((count, 4))
    dwx = np.empty((count, 4)) if need else None
    for i in range(4):
        c = span[:, 2 + 4 * i : 2 + 4 * (i + 1)]
        wx[:, i] = ((c[:, 3] * rx + c[:, 2]) * rx + c[:, 1]) * rx + c[:, 0]
        if need:
            dwx[:, i] = (
                (3.0 * c[:, 3] * rx + 2.0 * c[:, 2]) * rx + c[:, 1]
            ) * inverse_h
    num_angle = float(ny) - 3.0
    wrapped = safe_y - period * np.floor(safe_y * inverse_period)
    wrapped = np.where((safe_y >= 0.0) & (safe_y < period), safe_y, wrapped)
    wrapped = np.where(wrapped >= period, 0.0, wrapped)
    wrapped = np.where(wrapped < 0.0, wrapped + period, wrapped)
    first_angle = np.floor(wrapped * angle_inverse_h)
    first_angle = np.clip(first_angle, 0.0, num_angle - 1.0).astype(np.int64)
    ry = wrapped * angle_inverse_h - first_angle
    ey = 1.0 - ry
    ry2, ey2 = ry * ry, ey * ey
    wy = np.stack(
        [
            ey2 * ey / 6.0,
            (3.0 * ry2 * ry - 6.0 * ry2 + 4.0) / 6.0,
            (3.0 * ey2 * ey - 6.0 * ey2 + 4.0) / 6.0,
            ry2 * ry / 6.0,
        ],
        axis=1,
    )
    dwy = None
    if need:
        dwy = np.stack(
            [
                -0.5 * ey2 * angle_inverse_h,
                (1.5 * ry2 - 2.0 * ry) * angle_inverse_h,
                (2.0 * ey - 1.5 * ey2) * angle_inverse_h,
                0.5 * ry2 * angle_inverse_h,
            ],
            axis=1,
        )
    c = coefficients.reshape(int(nx), int(ny), 2)
    value = np.zeros((count, 2))
    along_x = np.zeros((count, 2)) if need else None
    along_y = np.zeros((count, 2)) if need else None
    for i in range(4):
        for j in range(4):
            cxy = c[span_index + i, first_angle + j]
            value += (wx[:, i] * wy[:, j])[:, None] * cxy
            if need:
                along_x += (dwx[:, i] * wy[:, j])[:, None] * cxy
                along_y += (wx[:, i] * dwy[:, j])[:, None] * cxy
    factor = safe_x / held
    outside = (safe_x != held)[:, None]
    scaled_value = np.stack(
        [
            center_x + (value[:, 0] - center_x) * factor,
            center_y + (value[:, 1] - center_y) * factor,
        ],
        axis=1,
    )
    value = np.where(finite[:, None], np.where(outside, scaled_value, value), np.nan)
    values[0] = value[:, 0]
    values[1] = value[:, 1]
    if need:
        along_x = np.where(finite[:, None], along_x, np.nan)
        along_y = np.where(finite[:, None], along_y, np.nan)
        jacobian[0] = along_x[:, 0]
        jacobian[1] = along_y[:, 0]
        jacobian[2] = along_x[:, 1]
        jacobian[3] = along_y[:, 1]
