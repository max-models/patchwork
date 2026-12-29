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
    components: int = 1,
) -> None:
    """Copy points of ``result``, then write weighted sums of ``source`` into it.

    ``result[copy_to[i]] = result[copy_from[i]]``, and
    ``result[target[i]] = sum_k source[samples[i, k]] * weights[i, k]``, where ``weights``
    has one row per target or a single one for all. No point is written twice, and none
    that is written is read (``result`` and ``source`` may be the same array).

    With ``components`` both arrays hold that many values per point, one after the other:
    the indices are those of the points, and every component is treated alike.
    """
    result = result[: result.size // components * components].reshape(-1, components)
    source = source[: source.size // components * components].reshape(-1, components)
    result[copy_to] = result[copy_from]
    for component in range(components):
        values = source[:, component]
        result[target, component] = (values[samples] * weights).sum(axis=1)
