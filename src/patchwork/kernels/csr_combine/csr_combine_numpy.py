"""The NumPy version of the ``csr_combine`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def csr_combine(
    ptr: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
    alpha: float,
    beta: float,
    b: np.ndarray,
    x: np.ndarray,
    out: np.ndarray,
) -> None:
    """``out = alpha b + beta A x``, ``A`` in CSR form with 32-bit ``ptr`` and ``idx``.

    ``b`` may be ``out`` itself; ``x`` may not. With ``alpha = 0`` ``b`` is not read.
    """
    rows = np.repeat(np.arange(out.size), np.diff(ptr))
    total = beta * np.bincount(rows, weights=val * x[idx], minlength=out.size)
    out[:] = total if alpha == 0.0 else alpha * b + total
