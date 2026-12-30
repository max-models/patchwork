"""The NumPy version of the ``jacobian_solve`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def jacobian_solve(
    jacobian: np.ndarray,
    determinant: np.ndarray,
    components: np.ndarray,
    result: np.ndarray,
) -> None:
    """Solve ``J result = components`` at every point of the flattened grid.

    ``jacobian`` is ``(d, d, m, q)``, ``determinant`` ``(m, q)`` and ``components``
    and ``result`` ``(d, m, q)``: the logical vector of a physical vector, ``d = 1, 2, 3``.
    """
    ndim = jacobian.shape[0]
    count = determinant.size
    jac = jacobian.reshape(ndim, ndim, count)
    given = components.reshape(ndim, count)
    found = result.reshape(ndim, count)
    if ndim == 1:
        found[0] = given[0] / jac[0, 0]
        return
    if ndim == 2:
        a, b = jac[0, 0], jac[0, 1]
        c, d = jac[1, 0], jac[1, 1]
        first, second = given
        found[0] = (d * first - b * second) / determinant.reshape(count)
        found[1] = (a * second - c * first) / determinant.reshape(count)
        return
    a, b, c = jac[0, 0], jac[0, 1], jac[0, 2]
    d, e, f = jac[1, 0], jac[1, 1], jac[1, 2]
    g, h, i = jac[2, 0], jac[2, 1], jac[2, 2]
    first, second, third = given
    inverse = 1.0 / determinant.reshape(count)
    found[0] = (
        (e * i - f * h) * first + (c * h - b * i) * second + (b * f - c * e) * third
    ) * inverse
    found[1] = (
        (f * g - d * i) * first + (a * i - c * g) * second + (c * d - a * f) * third
    ) * inverse
    found[2] = (
        (d * h - e * g) * first + (b * g - a * h) * second + (a * e - b * d) * third
    ) * inverse
