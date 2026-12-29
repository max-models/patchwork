"""The NumPy version of the ``stencil_cycle`` kernel, with its arguments explained."""

import numpy as np

from patchwork.kernels._stencil_numpy import NUM_ARGUMENTS, System


def _smooth(system, x, b, steps, lower, upper) -> np.ndarray:
    """``steps`` Chebyshev iterations on ``A x = b`` from ``x``."""
    theta, delta = 0.5 * (upper + lower), 0.5 * (upper - lower)
    sigma = theta / delta
    rho = 1.0 / sigma
    inverse = system.inverse_diagonal().astype(x.dtype)
    image, step = np.zeros_like(x), np.zeros_like(x)
    for k in range(steps):
        system.image(x, image)
        keep, scale = 0.0, 1.0 / theta
        if k:
            following = 1.0 / (2.0 * sigma - rho)
            keep, scale = following * rho, 2.0 * following / delta
            rho = following
        step = (keep * step + scale * inverse * (b - image)).astype(x.dtype)
        x = x + step
    return x


def stencil_cycle(*arguments) -> None:
    """The way down (``up`` 0) or up (1) of a V-cycle with Chebyshev smoothing.

    The mesh (`patchwork.kernels._stencil_numpy`), then ``up``, ``steps``, ``lower``,
    ``upper``, ``xs``, ``bs``, ``step`` and ``rest``. ``xs`` and ``bs`` hold the solution and
    the right-hand side of every system, ``step`` and ``rest`` are work space of the finest
    one's size. The way down smooths ``A x = b`` from zero with ``steps`` steps on the interval
    ``[lower, upper]`` of the Jacobi-preconditioned operator, on every system but the last,
    and restricts the residual to the next one's ``bs``. The way up starts from the last
    system's ``xs``, interpolates it to the one above and smooths again.
    """
    mesh = arguments[:NUM_ARGUMENTS]
    up, steps, lower, upper, xs, bs, _, _ = arguments[NUM_ARGUMENTS:]
    systems = [System(mesh, number) for number in range(mesh[3].shape[0])]
    pairs = list(zip(systems[:-1], systems[1:], strict=True))
    for fine, coarse in reversed(pairs) if up else pairs:
        x, b = xs[fine.begin : fine.end], bs[fine.begin : fine.end]
        below = slice(coarse.begin, coarse.end)
        if up:
            fine.prolong(xs[below], coarse, x)
            x[:] = _smooth(fine, x, b, steps, lower, upper)
            continue
        x[:] = _smooth(fine, np.zeros_like(x), b, steps, lower, upper)
        rest = np.zeros_like(x)
        fine.image(x, rest)
        live = np.concatenate(fine.live)
        rest[live] = b[live] - rest[live]
        fine.restrict(rest, coarse, bs[below])
