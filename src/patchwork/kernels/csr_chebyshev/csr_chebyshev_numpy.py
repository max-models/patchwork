"""The NumPy version of the ``csr_chebyshev`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def csr_chebyshev(
    ptr: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
    inverse_diagonal: np.ndarray,
    a: float,
    c: float,
    b: np.ndarray,
    x: np.ndarray,
    d: np.ndarray,
    out: np.ndarray,
) -> None:
    """``d = a d + c D^-1 (b - A x)``, ``out = x + d``: a Chebyshev step with Jacobi scaling.

    ``A`` is in CSR form with 32-bit ``ptr`` and ``idx``, ``out`` another array than ``x``.
    With ``a = 0`` (the first step) the old ``d`` is not read.
    """
    rows = np.repeat(np.arange(out.size), np.diff(ptr))
    product = np.bincount(rows, weights=val * x[idx], minlength=out.size)
    change = c * inverse_diagonal * (b - product)
    d[:] = change if a == 0.0 else a * d + change
    out[:] = x + d
