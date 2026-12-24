"""The compiled cell key of markers: finest patch and finest-lattice cell in one integer.

The Pyccel version (CPU) of the ``cell_keys`` kernel; the C, NumPy and CUDA
versions next to this file take the same arguments. A marker's key is
``(((patch * cells[0] + fine[0]) * cells[1] + fine[1]) * cells[2] + fine[2])``
with the finest-lattice cell ``fine`` and ``-1`` outside the domain (or
non-finite). ``key_map`` holds the finest patch of every block of
``2**block_shift`` finest cells (-1 in a gap or outside every patch); its blocks
are as large as all patch boundaries allow, so one lookup finds the patch.
A 1D or 2D hierarchy passes its own axes; the missing axes have one cell.

With OpenMP the markers are split over the threads (every marker is independent).
"""

import numpy as np


def cell_keys(
    points: "float[:,:]",
    lower: "float[:]",
    upper: "float[:]",
    periodic: "int[:]",
    finest_spacing: "float[:]",
    finest_cells: "int[:]",
    block_shift: int,
    key_map: "int32[:]",  # noqa: F821 -- a Pyccel type
    keys: "int[:]",
) -> None:
    """Write the cell key of every point to ``keys`` (see the module)."""
    count = points.shape[1]
    ndim = points.shape[0]
    # fmt: off
    #$ omp parallel for private(axis, value, low, high, length, shifted, quotient, whole, fine, fine_x, fine_y, fine_z, inside, owner)
    # fmt: on
    for point in range(count):
        fine_x = 0
        fine_y = 0
        fine_z = 0
        inside = True
        for axis in range(ndim):
            value = points[axis, point]
            low = lower[axis]
            high = upper[axis]
            length = high - low
            if periodic[axis] == 1 and not (value >= low and value < high):
                shifted = value - low
                quotient = shifted / length
                whole = np.floor(quotient)
                if whole * length > shifted:
                    whole = whole - 1.0
                value = low + (shifted - length * whole)
            if not (value >= low and value <= high):
                inside = False
                break
            fine = int((value - low) / finest_spacing[axis])
            if fine > finest_cells[axis] - 1:
                fine = finest_cells[axis] - 1
            if axis == 0:
                fine_x = fine
            elif axis == 1:
                fine_y = fine
            else:
                fine_z = fine
        owner = -1
        if inside:
            map_y = finest_cells[1] >> block_shift
            if map_y < 1:
                map_y = 1
            map_z = finest_cells[2] >> block_shift
            if map_z < 1:
                map_z = 1
            owner = key_map[
                ((fine_x >> block_shift) * map_y + (fine_y >> block_shift)) * map_z
                + (fine_z >> block_shift)
            ]
        if owner >= 0:
            keys[point] = (
                (owner * finest_cells[0] + fine_x) * finest_cells[1] + fine_y
            ) * finest_cells[2] + fine_z
        else:
            keys[point] = -1
