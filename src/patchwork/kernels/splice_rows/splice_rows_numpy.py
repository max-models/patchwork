"""The NumPy version of the ``splice_rows`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def splice_rows(
    old_indptr: np.ndarray,
    old_indices: np.ndarray,
    old_data: np.ndarray,
    fresh_indptr: np.ndarray,
    fresh_indices: np.ndarray,
    fresh_data: np.ndarray,
    source: np.ndarray,
    columns: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
) -> None:
    """Write row ``source[i]`` of the old matrix, or the next fresh row, as row ``i``.

    ``source`` is -1 for a fresh row (in order), ``columns`` the new number of every old
    column; ``indices`` and ``data`` have room for the entries of both matrices, the
    first ``indptr[-1]`` are the result.
    """
    rows, more = old_indptr.size - 1, fresh_indptr.size - 1
    renumbered = columns.astype(old_indices.dtype)[old_indices]
    # the columns only have to be wide enough for SciPy, which does not look at them
    stacked = sparse.csr_matrix(
        (
            np.concatenate((old_data, fresh_data)),
            np.concatenate((renumbered, fresh_indices)),
            np.concatenate((old_indptr, old_indptr[-1] + fresh_indptr[1:])),
        ),
        shape=(rows + more, max(columns.size, 1) + fresh_data.size + data.size),
    )
    take = source.copy()
    take[source < 0] = rows + np.arange(more)
    result = stacked[take]
    indptr[:] = result.indptr
    indices[: result.indices.size] = result.indices
    data[: result.data.size] = result.data
