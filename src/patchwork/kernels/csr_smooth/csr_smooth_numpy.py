"""The NumPy version of the ``csr_smooth`` kernel, with its arguments explained."""

import numpy as np
import scipy.sparse as sparse


def csr_smooth(
    ptr, idx, val, inverse_diagonal, keep, scale, from_zero, num_threads, b, step, x
) -> None:
    """``step = keep step + scale D^-1 (b - A x)``, then ``x += step``: a Chebyshev step.

    ``ptr``, ``idx`` and ``val`` are a rank's rows of the CSR operator, ``x`` holds the
    values of these rows and then the ghosts, which stay as they are. With ``keep = 0`` the
    old ``step`` is not read; with ``from_zero`` the old ``x`` counts as zero, ghosts
    included, and neither it nor the matrix is read. ``num_threads`` is not used here.
    """
    rows = b.shape[0]
    if from_zero:
        step[:] = scale * inverse_diagonal * b
        x[:rows] = step
        return
    matrix = sparse.csr_matrix((val, idx, ptr), shape=(rows, x.shape[0]))
    change = scale * inverse_diagonal * (b - matrix @ np.asarray(x))
    step[:] = change if keep == 0.0 else keep * step + change
    x[:rows] += step
