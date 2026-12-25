"""The NumPy version of the ``gather_line_1d`` kernel, run when Pyccel is unavailable.

Same arguments and weights as ``gather_line_1d_pyccel.py``, vectorized over the markers.
"""

from __future__ import annotations

import numpy as np

from patchwork.kernels.line_cell import line_cell


def gather_line_1d(
    positions: np.ndarray,
    field: np.ndarray,
    result: np.ndarray,
    points: np.ndarray,
    buckets: np.ndarray,
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Interpolate ``field`` (nodes, components) at the markers into ``result``."""
    left, right, fraction, _ = line_cell(positions[0], points, bool(periodic))
    result[...] = (1.0 - fraction) * field[left].T + fraction * field[right].T
