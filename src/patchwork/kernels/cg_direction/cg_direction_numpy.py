"""The NumPy version of the ``cg_direction`` kernel, with its arguments explained."""

import numpy as np


def cg_direction(keep, scale, num_threads, z, direction) -> None:
    """``direction = keep direction + scale z``; ``z`` may be single precision.

    With ``keep = 0`` (the first step) the old ``direction`` is not read. ``num_threads`` is
    not used here.
    """
    step = scale * z.astype(np.float64, copy=False)
    direction[:] = step if keep == 0.0 else keep * direction + step
