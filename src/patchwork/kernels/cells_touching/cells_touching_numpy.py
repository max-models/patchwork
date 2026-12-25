"""The NumPy version of the ``cells_touching`` kernel, run without a compiler."""

from __future__ import annotations

import numpy as np


def cells_touching(
    nodes: np.ndarray, corners: np.ndarray, touching: np.ndarray
) -> None:
    """Set ``touching[cell]`` where one of the cell's ``corners`` is in the mask ``nodes``."""
    # the flags of a cell's 2, 4 or 8 corners are the bytes of one integer
    flags = np.ascontiguousarray(nodes[corners])
    touching[:] = flags.view(f"u{corners.shape[1]}")[:, 0] != 0
