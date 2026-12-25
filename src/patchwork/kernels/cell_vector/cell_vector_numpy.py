"""The NumPy version of cell_vector."""

import numpy as np


def cell_vector(a, b, c, out, alpha, beta, gamma, n, mode) -> None:
    """Fused vector combinations (see cell_vector_pyccel.py)."""
    del gamma
    n = int(n)
    if int(mode) == 0:
        np.multiply(b[:n], alpha, out=out[:n])
        out[:n] += a[:n]
        out[:n] += beta * c[:n]
    else:
        np.multiply(b[:n], alpha, out=out[:n])
        out[:n] += a[:n]
