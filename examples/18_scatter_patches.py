"""Fused deposit and gather

The ``scatter_patches_1d``, ``scatter_patches_2d`` and ``scatter_patches_3d`` kernels
deposit the linear (cloud-in-cell) weights of markers into the flat node arrays of many
patches at once; ``gather_patches_*`` is their transpose, reading the same flat fields at
the markers. A finest-lattice map gives the local patch of every cell, and each patch
stores its node block end to end with its halo. This 2D example has two patches with a gap
between them and shows that the deposited charge is exact and deposit and gather are adjoint
to round-off.
"""

import numpy as np

from patchwork.kernels.catalog import KERNELS

cells = np.array([8, 6], dtype=np.int64)
boxes = [(0, 2), (4, 8)]  # cells 2..3 are a gap
origin = np.zeros(2)
spacing = np.array([1.0, 1.0])

patch_map = np.full(tuple(int(c) for c in cells), -1, dtype=np.int32)
patch_base = np.zeros(len(boxes), dtype=np.int64)
patch_strides = np.zeros((len(boxes), 2), dtype=np.int64)
patch_shift = np.zeros(len(boxes), dtype=np.int32)
patch_inv_span = np.ones(len(boxes))
offset = 0
for index, (lo, hi) in enumerate(boxes):
    patch_map[lo:hi, :] = index
    shape = (hi - lo + 2, int(cells[1]) + 2)  # one halo node on each side
    strides = np.array([shape[1], 1], dtype=np.int64)
    patch_strides[index] = strides
    # the storage starts at node (lo - 1, -1)
    patch_base[index] = offset - ((np.array([lo - 1, -1]) * strides).sum())
    offset += int(np.prod(shape))

rng = np.random.default_rng(4)
count = 2000
x = np.where(
    rng.random(count) < 0.5, rng.uniform(0, 2, count), rng.uniform(4, 8, count)
)
y = rng.uniform(0, 6, count)
points = np.ascontiguousarray(np.array([x, y]))
values = rng.normal(size=count)
field = np.zeros(offset)
status = np.zeros(1, dtype=np.int64)
KERNELS["scatter_patches_2d"](
    points,
    values,
    origin,
    spacing,
    cells,
    np.zeros(2, dtype=np.int64),
    0,
    patch_map.reshape(-1),
    patch_base,
    patch_strides,
    patch_shift,
    patch_inv_span,
    field,
    status,
)
print(
    f"markers: {count}, deposited charge: {field.sum():.12f}, expected: {values.sum():.12f}"
)
print(f"difference: {abs(field.sum() - values.sum()):.3e}, status: {status[0]}")

gathered = np.zeros(count)
KERNELS["gather_patches_2d"](
    points,
    origin,
    spacing,
    cells,
    np.zeros(2, dtype=np.int64),
    0,
    patch_map.reshape(-1),
    patch_base,
    patch_strides,
    patch_shift,
    patch_inv_span,
    field,
    gathered,
    status,
)
left = float(np.dot(values, gathered))
right = float(np.dot(field, field))
print(f"q . gather(field): {left:.12f}, field . field: {right:.12f}")
print(f"adjoint difference: {abs(left - right):.3e}")
