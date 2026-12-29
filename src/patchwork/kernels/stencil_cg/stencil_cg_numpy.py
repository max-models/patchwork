"""The NumPy version of the ``stencil_cg`` kernel, with its arguments explained."""

import numpy as np

from patchwork.kernels._stencil_numpy import NUM_ARGUMENTS, System


def stencil_cg(*arguments) -> None:
    """One step of conjugate gradients on the finest system.

    The mesh (`patchwork.kernels._stencil_numpy`), then ``scale``, ``z``, ``direction``,
    ``image``, ``x``, ``residual`` and ``sums``. ``z * scale`` is the preconditioned residual.
    ``direction``, ``x`` and ``residual`` are updated in place, ``image`` gets the operator on
    the direction. ``sums[0]`` holds ``residual @ z * scale`` of the step before (0 before the
    first) and gets this step's, ``sums[1]`` gets ``direction @ image`` and ``sums[2]`` the
    square of the new residual's norm. A step that breaks down leaves NaN there, without a
    warning. ``residual`` and ``image`` are zero off the unknowns.
    """
    mesh = arguments[:NUM_ARGUMENTS]
    scale, z, direction, image, x, residual, sums = arguments[NUM_ARGUMENTS:]
    system = System(mesh, 0)
    z = scale * z.astype(float)
    before, rz = float(sums[0]), residual @ z
    with np.errstate(all="ignore"):
        direction[:] = z + (rz / before if before != 0.0 else 0.0) * direction
        system.image(direction, image)
        product = direction @ image
        alpha = np.divide(rz, product)
        x += alpha * direction
        residual -= alpha * image
        sums[:] = rz, product, residual @ residual
