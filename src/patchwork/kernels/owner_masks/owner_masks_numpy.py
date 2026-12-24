"""The NumPy version of the ``owner_masks`` kernel (see ``owner_masks_pyccel.py``)."""

import numpy as np


def owner_masks(
    x,
    y,
    z,
    ndim,
    lower,
    upper,
    periodic,
    finest_spacing,
    finest_cells,
    block_shift,
    owner_map,
    rank,
    owned,
) -> None:
    """Write whether the owner of every point is ``rank`` to ``owned``."""
    count = x.shape[0]
    inside = np.ones(count, dtype=bool)
    fine = [np.zeros(count, dtype=np.int64) for _ in range(3)]
    for axis, values in enumerate((x, y, z)[:ndim]):
        values = np.asarray(values, dtype=float)
        low, high = lower[axis], upper[axis]
        length = high - low
        if periodic[axis] == 1:
            out = ~((values >= low) & (values < high))
            if out.any():
                with np.errstate(invalid="ignore", over="ignore"):
                    shifted = values[out] - low
                    whole = np.floor(shifted / length)
                    whole = np.where(whole * length > shifted, whole - 1.0, whole)
                    values = np.array(values, copy=True)
                    values[out] = low + (shifted - length * whole)
        good = (values >= low) & (values <= high)
        inside &= good
        if good.any():
            raw = ((values[good] - low) / finest_spacing[axis]).astype(np.int64)
            fine[axis][good] = np.minimum(raw, finest_cells[axis] - 1)
    owned[:] = False
    if not inside.any():
        return
    map_y = np.int64(max(int(finest_cells[1] >> block_shift), 1))
    map_z = np.int64(max(int(finest_cells[2] >> block_shift), 1))
    chosen = np.flatnonzero(inside)
    at = (
        (fine[0][chosen] >> block_shift) * map_y + (fine[1][chosen] >> block_shift)
    ) * map_z + (fine[2][chosen] >> block_shift)
    owner = np.asarray(owner_map, dtype=np.int32)[at]
    owned[chosen] = (owner >= 0) & (owner == np.int32(rank))
