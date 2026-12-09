"""The NumPy version of the ``block_cg`` kernel (see ``block_cg_pyccel.py``)."""

from patchwork.kernels.block_stencil.block_stencil_numpy import centers


def block_cg(shape, ghost, alpha, direction, num_threads, d, q, x, box, r):
    """One update of a CG step."""
    if direction:
        d *= alpha
        d += q
        box[centers(shape, ghost)] = d
    else:
        x += alpha * d
        r -= alpha * q
