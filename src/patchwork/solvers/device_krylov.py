"""Restarted GMRES on the device, for the unsymmetric operators of `patchwork.solvers`.

SciPy's GMRES orthogonalizes with one dot product after the other, each of which would be
read back to the host. Here the whole basis is one matrix: a new vector is orthogonalized by
two passes of classical Gram--Schmidt (as stable as the modified one), and its coefficients
and norm come back in one read per iteration.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import cunumpy as xp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

#: The basis vectors that are allocated at first; their number doubles when they are used up.
FIRST_VECTORS = 16
#: A new direction this much smaller than the vector it came from is rounding error.
BREAKDOWN = 1.0e-15


class Basis:
    """The Krylov vectors as rows of one device matrix that grows, kept between solves."""

    def __init__(self) -> None:
        """No memory yet."""
        self.vectors: Any = None

    def rows(self, module: Any, count: int, size: int) -> Any:
        """The matrix with room for at least ``count`` vectors, the old ones kept."""
        old = self.vectors
        if old is None or old.shape[1] != size:
            self.vectors = module.empty((max(count, FIRST_VECTORS), size))
        elif old.shape[0] < count:
            self.vectors = module.empty((max(count, 2 * old.shape[0]), size))
            self.vectors[: old.shape[0]] = old
        return self.vectors


def gmres_cycle(
    product: Callable[[Any], Any],
    residual: Any,
    size: float,
    target: float,
    restart: int,
    basis: Basis,
    report: Callable[[float], None],
) -> Any:
    r"""The combination of at most ``restart`` Krylov vectors that minimizes the residual.

    ``product`` is the preconditioned operator $A M$, ``size`` the norm of ``residual``.
    It ends once the residual estimate is ``target`` or less; ``report`` gets the estimate
    after every iteration. Returns ``y`` with $\|r - A M y\|$ smallest, or ``None`` if
    a value is not finite.
    """
    module = xp.get_array_module(residual)
    vectors = basis.rows(module, 2, residual.size)
    module.multiply(residual, 1.0 / size, out=vectors[0])
    triangle = np.zeros((restart, restart))
    rotations: list[tuple[float, float]] = []
    right = [size]
    for k in range(restart):
        vectors = basis.rows(module, k + 2, residual.size)
        image = product(vectors[k])
        known = vectors[: k + 1]
        before = module.linalg.norm(image)
        first = known @ image
        image = image - first @ known
        second = known @ image
        image -= second @ known
        numbers = xp.to_numpy(
            module.concatenate(
                [first + second, module.stack([module.linalg.norm(image), before])]
            )
        )
        if not np.isfinite(numbers).all():
            return None
        column, length, scale = numbers[: k + 1].copy(), numbers[-2], numbers[-1]
        for i, (c, s) in enumerate(rotations):
            column[i], column[i + 1] = (
                c * column[i] + s * column[i + 1],
                c * column[i + 1] - s * column[i],
            )
        broken = length <= BREAKDOWN * scale
        if broken:
            length = 0.0
        diagonal = math.hypot(column[k], length)
        if diagonal == 0.0:  # a singular operator: this direction gives nothing
            break
        c, s = column[k] / diagonal, length / diagonal
        rotations.append((c, s))
        column[k] = diagonal
        triangle[: k + 1, k] = column
        right.append(-s * right[k])
        right[k] *= c
        report(abs(right[k + 1]))
        if abs(right[k + 1]) <= target or broken:
            break
        module.multiply(image, 1.0 / length, out=vectors[k + 1])
    count = len(rotations)
    if not count:
        return module.zeros_like(residual)
    weights = np.linalg.solve(triangle[:count, :count], np.array(right[:count]))
    return xp.to_cupy(weights) @ vectors[:count]
