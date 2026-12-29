"""The NumPy version of ``push_on_patches``: patchwork's NumPy kernels one after the other."""

from typing import TypeVar

import numpy as np

from patchwork.kernels.catalog import KERNELS

S = TypeVar("S", "float32", "float64")  # noqa: F821


def push_on_patches(
    points: "S[:,:]",  # noqa: F722, F821
    charges: "S[:]",  # noqa: F722, F821
    origin: "float[:]",  # noqa: F722, F821
    spacing: "float[:]",  # noqa: F722, F821
    cells: "int[:]",  # noqa: F722, F821
    periodic: "int[:]",  # noqa: F722, F821
    map_shift: int,
    patch_map: "int32[:]",  # noqa: F722, F821
    patch_base: "int[:]",  # noqa: F722, F821
    patch_strides: "int[:,:]",  # noqa: F722, F821
    patch_shift: "int32[:]",  # noqa: F722, F821
    patch_inv_span: "float[:]",  # noqa: F722, F821
    field: "float[:]",  # noqa: F722, F821
    step: float,
    gathered: "float[:]",  # noqa: F722, F821
    density: "float[:]",  # noqa: F722, F821
    status: "int[:]",  # noqa: F722, F821
) -> None:
    """Gather ``field`` at each marker, move it by ``step`` times that along x, deposit it.

    ``status`` counts the markers on another rank before and after the move.
    """
    mesh = (origin, spacing, cells, periodic, map_shift, patch_map)
    mesh += (patch_base, patch_strides, patch_shift, patch_inv_span)
    ndim = points.shape[0]
    versions = [
        KERNELS[f"{kind}_patches_{ndim}d"].host_kernel.kernel.get("numpy")
        for kind in ("gather", "scatter")
    ]
    found = np.zeros(1, dtype=np.int64)
    versions[0](points, *mesh, field, gathered, found)
    status[0] += found[0]
    points[0] = points[0].astype(float) + step * gathered
    found[:] = 0
    versions[1](points, charges, *mesh, density, found)
    status[1] += found[0]
