"""The NumPy version of the ``scatter_patches_spline_2d`` kernel."""

from __future__ import annotations

import numpy as np

from patchwork.kernels._patches_spline_numpy import scatter_patches_spline


def scatter_patches_spline_2d(
    points: np.ndarray,
    values: np.ndarray,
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
    patch_first: np.ndarray,
    patch_count: np.ndarray,
    degree: int,
    field: np.ndarray,
    status: np.ndarray,
) -> None:
    """Add the charges of the markers to ``field``."""
    scatter_patches_spline(
        2,
        points,
        values,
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
        patch_first,
        patch_count,
        degree,
        field,
        status,
    )
