"""The NumPy version of the ``csr_cg_step`` kernel, with its arguments explained."""

import numpy as np
import scipy.sparse as sparse


def csr_cg_step(
    ptr, idx, val, num_threads, z, direction, image, x, residual, sums
) -> None:
    """One step of conjugate gradients from the preconditioned residual ``z``.

    ``ptr``, ``idx`` and ``val`` are the CSR operator. ``direction``, ``x`` and
    ``residual`` are updated in place, ``image`` gets the operator times the direction.
    ``sums[0]`` holds ``residual @ z`` of the step before (0 before the first) and gets
    this step's, ``sums[1]`` gets ``direction @ image`` and ``sums[2]`` the square of the
    new residual's norm. A step that breaks down leaves NaN there, without a warning.
    ``num_threads`` is not used here; the C++ version adds its sums thread by thread, so
    their rounding depends on it.
    """
    matrix = sparse.csr_matrix((val, idx, ptr), shape=(x.shape[0], x.shape[0]))
    before, rz = float(sums[0]), residual @ z
    with np.errstate(all="ignore"):
        direction[:] = z + (rz / before if before != 0.0 else 0.0) * direction
        image[:] = matrix @ direction
        product = direction @ image
        alpha = np.divide(rz, product)
        x += alpha * direction
        residual -= alpha * image
        sums[:] = rz, product, residual @ residual
