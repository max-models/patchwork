"""The NumPy version of the ``csr_apply`` kernel (see ``csr_apply_pyccel.py``)."""

import numpy as np
import scipy.sparse as sparse


def csr_apply(ptr, idx, val, keep, scale, num_threads, x, out):
    """Set ``out`` to ``keep * out + scale * A x``."""
    matrix = sparse.csr_matrix((val, idx, ptr), shape=(out.shape[0], x.shape[0]))
    product = scale * (matrix @ np.asarray(x))
    out[:] = product if keep == 0.0 else keep * out + product
