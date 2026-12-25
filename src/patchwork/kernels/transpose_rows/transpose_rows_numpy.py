"""The NumPy version of the ``transpose_rows`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def transpose_rows(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    place: np.ndarray,
    out_indptr: np.ndarray,
    out_indices: np.ndarray,
    out_data: np.ndarray,
) -> None:
    """Write the columns ``c`` with ``place[c] >= 0`` as the rows ``place[c]``.

    ``out_indices`` and ``out_data`` have room for every entry of the matrix; the
    first ``out_indptr[-1]`` are the result, by row, then by column.
    """
    entries = np.flatnonzero(place[indices] >= 0)
    rows = place[indices[entries]].astype(np.intp)  # what `bincount` takes
    order = np.argsort(rows, kind="stable")
    entries = entries[order]
    out_indptr[0] = 0
    out_indptr[1:] = np.cumsum(np.bincount(rows, minlength=out_indptr.size - 1))
    out_indices[: entries.size] = np.searchsorted(indptr, entries, side="right") - 1
    out_data[: entries.size] = data[entries]
