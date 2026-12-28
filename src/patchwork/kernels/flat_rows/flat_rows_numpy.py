"""The NumPy version of the ``flat_rows`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def flat_rows(
    result: np.ndarray,
    source: np.ndarray,
    copy_from: np.ndarray,
    copy_to: np.ndarray,
    target: np.ndarray,
    samples: np.ndarray,
    weights: np.ndarray,
) -> None:
    """Copy points of ``result``, then write weighted sums of ``source`` into it.

    ``result[copy_to[i]] = result[copy_from[i]]``, and
    ``result[target[i]] = sum_k source[samples[i, k]] * weights[i, k]``, where ``weights``
    has one row per target or a single one for all. No point is written twice, and none
    that is written is read (``result`` and ``source`` may be the same array).
    """
    result[copy_to] = result[copy_from]
    result[target] = (source[samples] * weights).sum(axis=1)
