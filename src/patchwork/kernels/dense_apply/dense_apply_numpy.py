"""The NumPy version of the ``dense_apply`` kernel: ``out = A x``.

``matrix`` is dense in C order, ``x`` and ``out`` are two different vectors, all of them
32- or all 64-bit floats.
"""

import numpy as np


def dense_apply(matrix, x, out):
    """Set ``out`` to the product of the dense matrix ``A`` and ``x``."""
    np.matmul(matrix, x, out=out)
