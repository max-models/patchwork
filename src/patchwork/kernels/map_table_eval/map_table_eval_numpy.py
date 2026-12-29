"""The NumPy version of the ``map_table_eval`` kernel."""

import numpy as np


def _cell_coordinates(values, lower, inverse_h, cells, periodic):
    """The cell index and local coordinate in cells, clamped to the table."""
    raw = (np.asarray(values, dtype=float) - lower) * inverse_h
    finite = np.isfinite(raw)
    safe = np.where(finite, raw, 0.0)
    if periodic:
        safe = safe - cells * np.floor(safe / cells)
        safe = np.clip(safe, 0.0, float(cells))
    index = np.floor(safe).astype(np.int64)
    index = np.clip(index, 0, cells - 1)
    local = np.where(finite, safe - index, raw)
    return index, local


def _evaluate(
    table,
    positions,
    values,
    jacobian,
    nx,
    ny,
    lower_x,
    lower_y,
    inverse_hx,
    inverse_hy,
    periodic_x,
    periodic_y,
):
    """Evaluate the table into ``values`` and ``jacobian``; ``values`` may be None."""
    positions = np.asarray(positions)
    count = positions.shape[1]
    table = np.asarray(table, dtype=float).reshape(nx, ny, 4, 4, 2)
    if values is not None:
        values = np.asarray(values)
    jacobian = np.asarray(jacobian)
    chunk = 65536
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        ix, s = _cell_coordinates(
            positions[0, start:stop], lower_x, inverse_hx, nx, bool(periodic_x)
        )
        iy, t = _cell_coordinates(
            positions[1, start:stop], lower_y, inverse_hy, ny, bool(periodic_y)
        )
        c = table[ix, iy]
        for axis in range(2):
            q = c[:, :, :, axis]
            q0, q1, q2, q3 = q[:, :, 0], q[:, :, 1], q[:, :, 2], q[:, :, 3]
            r = q0 + t[:, None] * (q1 + t[:, None] * (q2 + t[:, None] * q3))
            d = q1 + t[:, None] * (2.0 * q2 + t[:, None] * (3.0 * q3))
            if values is not None:
                values[axis, start:stop] = r[:, 0] + s * (
                    r[:, 1] + s * (r[:, 2] + s * r[:, 3])
                )
            jacobian[2 * axis, start:stop] = (
                r[:, 1] + s * (2.0 * r[:, 2] + s * (3.0 * r[:, 3]))
            ) * inverse_hx
            jacobian[2 * axis + 1, start:stop] = (
                d[:, 0] + s * (d[:, 1] + s * (d[:, 2] + s * d[:, 3]))
            ) * inverse_hy


def map_table_eval(
    table: "float[:]",
    positions: "float[:,:]",
    values: "float[:,:]",
    jacobian: "float[:,:]",
    nx: int,
    ny: int,
    lower_x: float,
    lower_y: float,
    inverse_hx: float,
    inverse_hy: float,
    periodic_x: int,
    periodic_y: int,
) -> None:
    """Evaluate F and DF of the table at the logical positions."""
    _evaluate(
        table,
        positions,
        values,
        jacobian,
        nx,
        ny,
        lower_x,
        lower_y,
        inverse_hx,
        inverse_hy,
        periodic_x,
        periodic_y,
    )
