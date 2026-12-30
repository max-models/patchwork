r"""A starting guess for an iterative solve from the solutions of the last ones.

In a time loop the same operator is solved for a source that changes little from step to
step. `SolutionHistory` keeps the last few solutions $x_i$ with their images $A x_i$ and
starts a solve for $b$ from the combination $\sum_i c_i x_i$ with the smallest residual
(Fischer, Comput. Methods Appl. Mech. Eng. 163, 193 (1998), who takes the smallest energy
norm of the error instead). The Krylov method then solves only for what is left. A smooth
source is predicted well, to about the extrapolation error of its last values; the noise of
particles is not, as the last steps do not hold it. A new operator on the same unknowns (a
reaction or coefficient change) keeps the solutions and replaces the images by the new
operator's (`retarget`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cunumpy as xp
import numpy as np

#: The smallest eigenvalue of the (scaled) Gram matrix that counts: the images of a slow
#: source are nearly dependent, and what is below holds only round-off.
SMALLEST_EIGENVALUE = 1.0e-13


class SolutionHistory:
    """The last ``size`` solutions of one operator and the right-hand sides they solve.

    The vectors are a rank's own values, on the host or on a GPU; ``total`` sums an array
    over the ranks (default: one rank). Empty with ``size=0``, which keeps nothing.
    """

    def __init__(
        self, size: int, total: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> None:
        """Keep up to ``size`` solutions (the option ``warm_start`` of the backends)."""
        if int(size) != size or size < 0:
            raise ValueError(
                f"warm_start must be a number of solutions >= 0, got {size!r}"
            )
        self.size = int(size)
        self._total = total or (lambda values: values)
        # one row per solution, in any order: the oldest is written over
        self._solutions: Any = None
        self._images: Any = None
        self._gram = np.zeros((self.size, self.size))
        self._added = 0

    def clear(self) -> None:
        """Forget the solutions: the operator has changed."""
        self._added = 0

    def retarget(self, product: Callable[[Any], Any]) -> None:
        """Replace the images of the kept solutions by ``product(x)`` of a new operator.

        The solutions stay valid when the unknowns keep their meaning (a reaction or a
        coefficient changed, not the mesh); the projected start is then a combination of
        those solutions with the residual of the new operator. Solutions not in NumPy,
        or whose images do not have their shape or are not finite, are forgotten.
        """
        count = len(self)
        if not count:
            return
        if xp.is_gpu(self._solutions):
            self.clear()
            return
        images = np.asarray(
            [np.asarray(product(x), dtype=float) for x in self._solutions[:count]]
        )
        if images.shape != self._images[:count].shape or not np.all(
            np.isfinite(images)
        ):
            self.clear()
            return
        self._images[:count] = images
        self._gram[:count, :count] = images @ images.T

    def copied(self) -> SolutionHistory:
        """A history of its own for a copy of the solver, with the same solutions."""
        new = SolutionHistory(self.size, self._total)
        if len(self):
            new._solutions, new._images = self._solutions.copy(), self._images.copy()
            new._gram, new._added = self._gram.copy(), self._added
        return new

    def _products(self, vector: Any) -> np.ndarray:
        """The scalar products of the kept images with ``vector``, over the ranks."""
        local = xp.to_numpy(self._images[: len(self)] @ vector)
        return np.asarray(self._total(np.asarray(local, dtype=float)), dtype=float)

    def add(self, x: Any, b: Any) -> None:
        """Keep copies of the solution ``x`` and its right-hand side ``b``."""
        if not self.size:
            return
        module = xp.get_array_module(b)
        if (
            self._images is None
            or xp.get_array_module(self._images) is not module
            or self._images.shape[1:] != b.shape
        ):
            self._solutions = module.zeros((self.size, *b.shape))
            self._images = module.zeros((self.size, *b.shape))
            self._added = 0
        place = self._added % self.size
        self._solutions[place] = x
        self._images[place] = b
        self._added += 1
        row = self._products(b)
        self._gram[place, : row.size] = self._gram[: row.size, place] = row

    def start(self, b: Any) -> Any | None:
        """The combination of the kept solutions with the smallest residual for ``b``.

        ``None`` if none is kept, or none of the array module of ``b``.
        """
        count = len(self)
        if not count or xp.get_array_module(self._images) is not (
            module := xp.get_array_module(b)
        ):
            return None
        gram = self._gram[:count, :count]
        lengths = np.sqrt(np.diag(gram))
        if not np.all(np.isfinite(lengths)) or not np.all(lengths > 0.0):
            return None
        values, vectors = np.linalg.eigh(gram / np.outer(lengths, lengths))
        kept = values > SMALLEST_EIGENVALUE * values[-1]
        inverse = (vectors[:, kept] / values[kept]) @ vectors[:, kept].T
        inverse /= np.outer(lengths, lengths)
        weights = np.zeros(count)
        residual = b
        # the second pass takes back the round-off of the first: the normal equations
        # square the condition number
        for _ in range(2):
            change = inverse @ self._products(residual)
            weights += change
            residual = residual - module.asarray(change) @ self._images[:count]
        return module.asarray(weights) @ self._solutions[:count]

    def solve(
        self,
        b: Any,
        norm: float,
        rtol: float,
        product: Callable[[Any], Any],
        krylov: Callable[[Any, float], Any],
    ) -> Any:
        """The solution for ``b`` of norm ``norm``, from the best guess the history has.

        ``krylov(r, size)`` solves for ``r`` of norm ``size`` from zero, to the residual
        ``rtol * norm``. It is not called when the guess is that good already. The
        solution is kept with ``b`` as its image, which it is to ``rtol``.
        """
        if not self.size:
            return krylov(b, norm)
        guess = self.start(b)
        if guess is None:
            x = krylov(b, norm)
        else:
            residual = b - product(guess)
            square = np.asarray([float(residual @ residual)])
            size = float(np.sqrt(self._total(square)[0]))
            if size <= rtol * norm:
                x = guess
            elif size < norm:
                x = guess + krylov(residual, size)
            else:  # no better than zero, or not finite
                x = krylov(b, norm)
        self.add(x, b)
        return x

    def __len__(self) -> int:
        """The number of solutions kept now."""
        return min(self._added, self.size)
