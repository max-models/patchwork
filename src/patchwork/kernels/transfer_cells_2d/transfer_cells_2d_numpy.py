"""The NumPy version of ``transfer_cells_2d`` (see ``transfer_cells_2d_cpp.cpp``)."""

import numpy as np


def _overlapping(
    boxes: np.ndarray, ids: np.ndarray, x0: int, x1: int, y0: int, y1: int
):
    """The patches of ``ids`` whose boxes overlap the rectangle ``[x0, x1) x [y0, y1)``."""
    if ids.size == 0:
        return ids
    chosen = boxes[ids]
    mask = (
        (chosen[:, 0] < x1)
        & (chosen[:, 1] > x0)
        & (chosen[:, 2] < y1)
        & (chosen[:, 3] > y0)
    )
    return ids[mask]


def _block(
    data: np.ndarray, offsets: np.ndarray, p: int, hx: int, hy: int, nx: int, ny: int
) -> np.ndarray:
    """The patch's own and halo points, shaped ``(nx + 2 hx, ny + 2 hy)``."""
    stride = ny + 2 * hy
    start = int(offsets[p])
    size = (nx + 2 * hx) * stride
    return data[start : start + size].reshape(nx + 2 * hx, stride)


def _floor_clamped(at: float, count: int) -> int:
    """``floor(at)`` clamped to the interior of ``count`` coarse cells, as in C++."""
    low = int(np.floor(at))
    if count >= 2:
        low = min(max(low, 0), count - 2)
    return low


def _coordinates(box0: int, n: int, ratio: int, count: int, origin: int):
    """The coarse indices relative to ``origin`` and the linear weights of ``n`` fine cells."""
    at = (box0 + np.arange(n, dtype=np.float64) + 0.5) / ratio - 0.5
    low = np.floor(at)
    if count >= 2:
        low = np.clip(low, 0, count - 2)
    fraction = at - low
    return low.astype(np.int64) - origin, 1.0 - fraction, fraction


def transfer_cells_2d(
    old_data,
    new_data,
    old_boxes,
    old_levels,
    old_offsets,
    old_hx: int,
    old_hy: int,
    new_boxes,
    new_levels,
    new_offsets,
    new_hx: int,
    new_hy: int,
    base_x: int,
    base_y: int,
    ratios,
) -> None:
    """Move the field; see ``transfer_cells_2d_cpp.cpp``."""
    old_data = np.asarray(old_data)
    new_data = np.asarray(new_data)
    old_boxes = np.asarray(old_boxes, dtype=np.int64)
    old_levels = np.asarray(old_levels, dtype=np.int64)
    old_offsets = np.asarray(old_offsets, dtype=np.int64)
    new_boxes = np.asarray(new_boxes, dtype=np.int64)
    new_levels = np.asarray(new_levels, dtype=np.int64)
    new_offsets = np.asarray(new_offsets, dtype=np.int64)
    old_hx, old_hy = int(old_hx), int(old_hy)
    new_hx, new_hy = int(new_hx), int(new_hy)
    base_x, base_y = int(base_x), int(base_y)
    ratios = np.asarray(ratios, dtype=np.int64)
    if new_levels.shape[0] == 0:
        return
    top = int(new_levels.max())
    old_by_level = [np.flatnonzero(old_levels == level) for level in range(top + 1)]
    new_by_level = [np.flatnonzero(new_levels == level) for level in range(top + 1)]
    shape_x = [base_x] * (top + 1)
    shape_y = [base_y] * (top + 1)
    for level in range(1, top + 1):
        shape_x[level] = shape_x[level - 1] * int(ratios[level, 0])
        shape_y[level] = shape_y[level - 1] * int(ratios[level, 1])

    for level in range(top + 1):
        old_ids = old_by_level[level]
        below_ids = new_by_level[level - 1] if level else np.empty(0, dtype=np.int64)
        for p in new_by_level[level].tolist():
            x0, x1, y0, y1 = (int(v) for v in new_boxes[p])
            nx, ny = x1 - x0, y1 - y0
            block = _block(new_data, new_offsets, p, new_hx, new_hy, nx, ny)
            own = block[new_hx : new_hx + nx, new_hy : new_hy + ny]
            # copy every point held by an old patch of the same level
            covered = np.zeros((nx, ny), dtype=bool)
            covered_area = 0
            for q in _overlapping(old_boxes, old_ids, x0, x1, y0, y1).tolist():
                ox0, ox1, oy0, oy1 = (int(v) for v in old_boxes[q])
                px0, px1 = max(x0, ox0), min(x1, ox1)
                py0, py1 = max(y0, oy0), min(y1, oy1)
                covered_area += (px1 - px0) * (py1 - py0)
                old_block = _block(
                    old_data, old_offsets, q, old_hx, old_hy, ox1 - ox0, oy1 - oy0
                )
                own[px0 - x0 : px1 - x0, py0 - y0 : py1 - y0] = old_block[
                    old_hx + px0 - ox0 : old_hx + px1 - ox0,
                    old_hy + py0 - oy0 : old_hy + py1 - oy0,
                ]
                covered[px0 - x0 : px1 - x0, py0 - y0 : py1 - y0] = True
            if level == 0 or covered_area >= nx * ny:
                continue
            # dense buffer of the coarse points around this new patch
            rx, ry = int(ratios[level, 0]), int(ratios[level, 1])
            cx_count, cy_count = shape_x[level - 1], shape_y[level - 1]
            tx0 = _floor_clamped((x0 + 0.5) / rx - 0.5, cx_count)
            tx1 = _floor_clamped((x1 - 0.5) / rx - 0.5, cx_count) + 2
            ty0 = _floor_clamped((y0 + 0.5) / ry - 0.5, cy_count)
            ty1 = _floor_clamped((y1 - 0.5) / ry - 0.5, cy_count) + 2
            tw, th = tx1 - tx0, ty1 - ty0
            temp = np.zeros((tw, th), dtype=np.float64)
            valid = np.zeros((tw, th), dtype=bool)
            for q in _overlapping(new_boxes, below_ids, tx0, tx1, ty0, ty1).tolist():
                qx0, qx1, qy0, qy1 = (int(v) for v in new_boxes[q])
                px0, px1 = max(qx0, tx0), min(qx1, tx1)
                py0, py1 = max(qy0, ty0), min(qy1, ty1)
                if px0 >= px1 or py0 >= py1:
                    continue
                coarse = _block(
                    new_data, new_offsets, q, new_hx, new_hy, qx1 - qx0, qy1 - qy0
                )
                src = coarse[
                    new_hx + px0 - qx0 : new_hx + px1 - qx0,
                    new_hy + py0 - qy0 : new_hy + py1 - qy0,
                ]
                temp[px0 - tx0 : px1 - tx0, py0 - ty0 : py1 - ty0] = src
                valid[px0 - tx0 : px1 - tx0, py0 - ty0 : py1 - ty0] = True
            ix, wx0, wx1 = _coordinates(x0, nx, rx, cx_count, tx0)
            iy, wy0, wy1 = _coordinates(y0, ny, ry, cy_count, ty0)
            ixj = ix[:, None]
            iyj = iy[None, :]
            t00 = temp[ixj, iyj]
            t01 = temp[ixj, iyj + 1]
            t10 = temp[ixj + 1, iyj]
            t11 = temp[ixj + 1, iyj + 1]
            if valid.all():
                a = wy0[None, :] * t00 + wy1[None, :] * t01
                b = wy0[None, :] * t10 + wy1[None, :] * t11
                interp = wx0[:, None] * a + wx1[:, None] * b
            else:
                v00 = valid[ixj, iyj]
                v01 = valid[ixj, iyj + 1]
                v10 = valid[ixj + 1, iyj]
                v11 = valid[ixj + 1, iyj + 1]
                w00 = wx0[:, None] * wy0[None, :]
                w01 = wx0[:, None] * wy1[None, :]
                w10 = wx1[:, None] * wy0[None, :]
                w11 = wx1[:, None] * wy1[None, :]
                total = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
                value = (
                    w00 * v00 * t00
                    + w01 * v01 * t01
                    + w10 * v10 * t10
                    + w11 * v11 * t11
                )
                with np.errstate(divide="ignore", invalid="ignore"):
                    interp = np.where(total > 0.0, value / total, 0.0)
            fill = ~covered
            own[fill] = interp[fill]
