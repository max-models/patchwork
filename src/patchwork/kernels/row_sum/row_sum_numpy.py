"""The NumPy version of ``row_sum`` (see ``row_sum_pyccel.py``)."""

import numpy as np


def row_sum(source, samples, weights, result) -> None:
    """Write the weighted sum of the sampled values of ``source`` to ``result``."""
    result[:] = (source[samples] * weights) @ np.ones(
        samples.shape[1], dtype=weights.dtype
    )
