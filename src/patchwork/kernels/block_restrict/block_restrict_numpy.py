"""The NumPy version of the ``block_restrict`` kernel (see ``block_restrict_pyccel.py``)."""

import numpy as np
import scipy.sparse as sparse


def _axis(start, fine, share, cells, nodes):
    """The 1D transposed interpolation of one axis: ``cells x nodes``."""
    pointers = np.asarray(start[: cells + 1])
    count = int(pointers[-1])
    return sparse.csr_matrix(
        (share[:count], fine[:count], pointers), shape=(cells, nodes)
    )


def block_restrict(
    shape, cbox, start, fine, share, left, right, weight, active, r, num_threads, coarse
):
    """Write the parts of ``P^T (active r)`` to the cells of ``coarse``."""
    values = (active * r).reshape(tuple(int(n) for n in shape))
    for a in range(3):
        axis = _axis(start[a], fine[a], share[a], int(cbox[a]), int(shape[a])).toarray()
        values = np.moveaxis(np.tensordot(axis, values, axes=([1], [a])), 0, a)
    coarse[...] = values.ravel()
