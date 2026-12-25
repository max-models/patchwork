"""The NumPy version of the ``csr_relax`` kernel (see ``csr_relax_pyccel.py``)."""

import numpy as np
import scipy.sparse as sparse


def csr_relax(ptr, idx, val, low, high, num_threads, b, x):
    """Solve the rows ``[low, high)`` of ``A x = b`` for their own unknowns."""
    start, stop = int(ptr[low]), int(ptr[high])
    pointers = np.asarray(ptr[low : high + 1]) - start
    matrix = sparse.csr_matrix(
        (val[start:stop], idx[start:stop], pointers), shape=(high - low, x.shape[0])
    )
    diagonal = matrix.diagonal(low)
    x[low:high] += (b[low:high] - matrix @ np.asarray(x)) / diagonal
