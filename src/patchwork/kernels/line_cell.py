"""The cell of positions on a line of sorted nodes, vectorized: the NumPy ``line_cell.cuh``.

Shared by the NumPy versions of the line kernels. The same cells and weights as the
Pyccel (``line_cell_pyccel.py``) and CUDA versions, found with `numpy.searchsorted`
instead of the bucket table of `patchwork.LineGrid`.
"""

from __future__ import annotations

import numpy as np
from methodcard import method


@method(
    equations={
        "cell": r"x_k \le x < x_{k+1}, \qquad f = \frac{x - x_k}{x_{k+1} - x_k} \in [0, 1]",
        "weights": r"W_k = 1 - f, \quad W_{k+1} = f, \qquad \rho_k \mathrel{+}= \sum_i W_k(x_i)\, q_i",
        "edges": r"E(x) = \frac{e_k}{x_{k+1} - x_k}, \qquad j_k \mathrel{+}= q \int_{x_0}^{x_1} \frac{\mathbf 1_{[x_k, x_{k+1}]}}{x_{k+1} - x_k}\, dx",
        "continuity": r"j_{k-1} - j_k = \rho_k(x_1) - \rho_k(x_0)",
        "bucket": r"b = \lfloor (x - x_0)\, N_b / L \rfloor, \qquad k \in [K_b, K_{b+1}]",
    },
    assumptions=(
        "sorted nodes with any spacing; the weights on equally spaced nodes are those of LINEAR and WHITNEY",
        "a position on a node is in the cell to its right, on the last node of a bounded line in the last cell",
        "beyond the end of a bounded line all the weight is on the end node; on a periodic line positions are wrapped, the ends of a path keep the number of periods between them",
        "the cell comes from a table of $N_b$ equal buckets over the length $L$, with a binary search where a bucket holds several cells",
        "a path adds the difference of the weights in its first and last cell and its whole charge to every cell between, so the continuity equation holds to round-off",
    ),
    references=(
        "[Birdsall and Langdon, Plasma Physics via Computer Simulation (1991), ch. 8](https://doi.org/10.1201/9781315275048)",
        "[Chen, Chacón and Barnes, J. Comput. Phys. 230, 7018 (2011)](https://doi.org/10.1016/j.jcp.2011.05.031)",
    ),
)
def line_cell(
    x: np.ndarray, points: np.ndarray, periodic: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(left, right, fraction, turns)`` of the positions ``x``.

    ``points`` are the ``num_cells + 1`` cell boundaries (`patchwork.LineGrid`). ``left``
    is also the number of the cell; on a periodic line the right node of the last cell
    is node 0. ``fraction`` is the weight of the right node and ``turns`` the number of
    whole periods the position was away from the line (0 if bounded). A NaN is in cell 0
    with a NaN fraction, an infinite position on a periodic line too.
    """
    x = np.asarray(x, dtype=float)
    num_cells = points.shape[0] - 1
    lower, upper = points[0], points[-1]
    turns = np.zeros(x.shape)
    if periodic:
        outside = ~((x >= lower) & (x < upper))
        with np.errstate(invalid="ignore"):
            turns[outside] = np.floor((x[outside] - lower) / (upper - lower))
            x = np.where(outside, x - (upper - lower) * turns, x)
    left = np.clip(np.searchsorted(points, x, side="right") - 1, 0, num_cells - 1)
    left[np.isnan(x)] = 0  # searchsorted puts them last
    start, end = points[left], points[left + 1]
    with np.errstate(invalid="ignore"):
        fraction = np.clip((x - start) / (end - start), 0.0, 1.0)
    right = left + 1
    if periodic:
        right[right == num_cells] = 0
    return left, right, fraction, turns
