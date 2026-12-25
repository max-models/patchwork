"""The NumPy version of the ``scatter_line_1d`` kernel, run when Pyccel is unavailable.

Same arguments and weights as ``scatter_line_1d_pyccel.py``, vectorized over the markers.
"""

from __future__ import annotations

import numpy as np

from patchwork.kernels.line_cell import line_cell


def scatter_line_1d(
    positions: np.ndarray,
    values: np.ndarray,
    field: np.ndarray,
    points: np.ndarray,
    buckets: np.ndarray,
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Deposit scalar marker values onto ``field`` with linear weights."""
    # zero-weight markers (dead ones left in storage) deposit nothing, whatever
    # their position, as in the compiled version
    deposit = values != 0.0
    left, right, fraction, _ = line_cell(positions[deposit], points, bool(periodic))
    values = values[deposit].astype(float)
    size = field.shape[0]
    field += np.bincount(left, weights=(1.0 - fraction) * values, minlength=size)
    field += np.bincount(right, weights=fraction * values, minlength=size)
