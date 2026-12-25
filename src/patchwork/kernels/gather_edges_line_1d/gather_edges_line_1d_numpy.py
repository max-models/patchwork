"""The NumPy version of the ``gather_edges_line_1d`` kernel, run when Pyccel is unavailable.

Same arguments and arithmetic as ``gather_edges_line_1d_pyccel.py``, vectorized over
the markers.
"""

from __future__ import annotations

import numpy as np

from patchwork.kernels.line_cell import line_cell


def gather_edges_line_1d(
    positions: np.ndarray,
    edges: np.ndarray,
    result: np.ndarray,
    points: np.ndarray,
    buckets: np.ndarray,
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Write the field of ``edges`` (nodes, 1) at ``positions`` into ``result`` (1, N)."""
    cell, _, fraction, _ = line_cell(positions[0], points, bool(periodic))
    field = edges[cell, 0] / (points[cell + 1] - points[cell])
    result[0] = np.where(np.isnan(fraction), fraction, field)
