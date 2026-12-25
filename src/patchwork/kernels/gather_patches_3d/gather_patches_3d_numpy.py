"""The NumPy version of the ``gather_patches_3d`` kernel."""

from __future__ import annotations

import numpy as np

from patchwork.kernels._patches_numpy import gather_patches


def gather_patches_3d(
    points: np.ndarray,
    origin: np.ndarray,
    spacing: np.ndarray,
    cells: np.ndarray,
    periodic: np.ndarray,
    map_shift: int,
    patch_map: np.ndarray,
    patch_base: np.ndarray,
    patch_strides: np.ndarray,
    patch_shift: np.ndarray,
    patch_inv_span: np.ndarray,
    field: np.ndarray,
    result: np.ndarray,
    status: np.ndarray,
) -> None:
    """Gather the field at the markers into ``result``."""
    gather_patches(
        3,
        points,
        origin,
        spacing,
        cells,
        periodic,
        map_shift,
        patch_map,
        patch_base,
        patch_strides,
        patch_shift,
        patch_inv_span,
        field,
        result,
        status,
    )
