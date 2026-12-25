"""The NumPy version of the ``deposit_paths_line_1d`` kernel, run when Pyccel is unavailable.

Same arguments and arithmetic as ``deposit_paths_line_1d_pyccel.py``, vectorized over
the paths.
"""

from __future__ import annotations

import numpy as np

from patchwork.kernels.line_cell import line_cell


def deposit_paths_line_1d(
    start: np.ndarray,
    end: np.ndarray,
    charges: np.ndarray,
    edges: np.ndarray,
    points: np.ndarray,
    buckets: np.ndarray,
    inverse_bucket: float,
    periodic: int,
) -> None:
    """Add the current of the paths from ``start`` to ``end`` (1, N) to ``edges`` (nodes, 1)."""
    a, b, q = start[0].astype(float), end[0].astype(float), charges.astype(float)
    with np.errstate(over="ignore", invalid="ignore"):
        keep = (q != 0.0) & (a != b)
        keep &= np.abs((a - points[0]) * inverse_bucket) < 1.0e300
        keep &= np.abs((b - points[0]) * inverse_bucket) < 1.0e300
    a, b, q = a[keep], b[keep], q[keep]
    num_cells = points.shape[0] - 1
    first, _, fa, turns_a = line_cell(a, points, bool(periodic))
    last, _, fb, turns_b = line_cell(b, points, bool(periodic))
    turns, crossed = turns_b - turns_a, last - first
    # whole turns apart from the path of fewer than num_cells crossings that is left
    more, less = (turns > 0.0) & (crossed < 0), (turns < 0.0) & (crossed > 0)
    crossed = crossed + num_cells * (more.astype(int) - less.astype(int))
    turns = turns - more + less
    edges[:num_cells, 0] += np.sum(q[turns != 0.0] * turns[turns != 0.0])
    same, right, left = crossed == 0, crossed > 0, crossed < 0
    np.add.at(edges[:, 0], first[same], (q * (fb - fa))[same])
    np.add.at(edges[:, 0], first[right], (q * (1.0 - fa))[right])
    np.add.at(edges[:, 0], last[right], (q * fb)[right])
    np.add.at(edges[:, 0], first[left], (-q * fa)[left])
    np.add.at(edges[:, 0], last[left], (-q * (1.0 - fb))[left])
    # the cells between the first and the last one, crossed as a whole
    between = np.maximum(np.abs(crossed) - 1, 0)
    path = np.repeat(np.arange(q.size), between)
    step = np.arange(path.size) - np.repeat(np.cumsum(between) - between, between) + 1
    sign = np.sign(crossed)[path]
    np.add.at(edges[:, 0], (first[path] + sign * step) % num_cells, sign * q[path])
