"""The owner rank of markers from the finest patch and its rank block.

The Pyccel version (CPU) of the ``owner_points`` kernel; the C, NumPy and CUDA
versions next to this file take the same arguments. The result is the owning rank of each marker's cell, or ``-1`` outside the domain,
in a gap, or for a non-finite position. ``owner_map`` holds the owner rank of every
block of ``2**block_shift`` finest cells (-1 where none owns the block); its blocks
are as large as all patch and rank-block boundaries allow, so one lookup finds the
owner.
A 1D or 2D hierarchy passes its own axes; the missing axes have one cell.

With OpenMP the markers are split over the threads (every marker is independent).
"""

import numpy as np


def owner_points(
    x: "float[:]",
    y: "float[:]",
    z: "float[:]",
    ndim: int,
    lower: "float[:]",
    upper: "float[:]",
    periodic: "int[:]",
    finest_spacing: "float[:]",
    finest_cells: "int[:]",
    block_shift: int,
    owner_map: "int32[:]",  # noqa: F821 -- a Pyccel type
    owners: "int32[:]",  # noqa: F821 -- a Pyccel type
) -> None:
    """Write the owner rank of every point to ``owners`` (see the module)."""
    count = x.shape[0]
    # fmt: off
    #$ omp parallel for private(value, low, high, length, shifted, quotient, whole, fine_x, fine_y, fine_z, inside, map_y, map_z)
    # fmt: on
    for point in range(count):
        fine_x = 0
        fine_y = 0
        fine_z = 0
        inside = True
        value = x[point]
        low = lower[0]
        high = upper[0]
        length = high - low
        if periodic[0] == 1 and not (value >= low and value < high):
            shifted = value - low
            quotient = shifted / length
            whole = np.floor(quotient)
            if whole * length > shifted:
                whole = whole - 1.0
            value = low + (shifted - length * whole)
        if not (value >= low and value <= high):
            inside = False
        else:
            fine_x = int((value - low) / finest_spacing[0])
            if fine_x > finest_cells[0] - 1:
                fine_x = finest_cells[0] - 1
        if inside and ndim > 1:
            value = y[point]
            low = lower[1]
            high = upper[1]
            length = high - low
            if periodic[1] == 1 and not (value >= low and value < high):
                shifted = value - low
                quotient = shifted / length
                whole = np.floor(quotient)
                if whole * length > shifted:
                    whole = whole - 1.0
                value = low + (shifted - length * whole)
            if not (value >= low and value <= high):
                inside = False
            else:
                fine_y = int((value - low) / finest_spacing[1])
                if fine_y > finest_cells[1] - 1:
                    fine_y = finest_cells[1] - 1
        if inside and ndim > 2:
            value = z[point]
            low = lower[2]
            high = upper[2]
            length = high - low
            if periodic[2] == 1 and not (value >= low and value < high):
                shifted = value - low
                quotient = shifted / length
                whole = np.floor(quotient)
                if whole * length > shifted:
                    whole = whole - 1.0
                value = low + (shifted - length * whole)
            if not (value >= low and value <= high):
                inside = False
            else:
                fine_z = int((value - low) / finest_spacing[2])
                if fine_z > finest_cells[2] - 1:
                    fine_z = finest_cells[2] - 1
        if inside:
            map_y = finest_cells[1] >> block_shift
            if map_y < 1:
                map_y = 1
            map_z = finest_cells[2] >> block_shift
            if map_z < 1:
                map_z = 1
            owners[point] = owner_map[
                ((fine_x >> block_shift) * map_y + (fine_y >> block_shift)) * map_z
                + (fine_z >> block_shift)
            ]
        else:
            owners[point] = -1
