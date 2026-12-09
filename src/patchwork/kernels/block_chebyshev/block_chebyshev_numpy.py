"""The NumPy version of the ``block_chebyshev`` kernel (see ``block_chebyshev_pyccel.py``)."""

from patchwork.kernels.block_stencil.block_stencil_numpy import centers


def block_chebyshev(
    shape, ghost, shifts, coef, inverse, a, c, product, zero, num_threads, b, last,
    residual, x, step,
):  # fmt: skip
    """One step: ``residual``, ``x`` and ``step`` updated."""
    center = centers(shape, ghost)
    if product == 2:
        residual[...] = b
    if product:
        for q in range(shifts.shape[0]):
            residual -= coef[q] * last[center + shifts[q]]
    value = c * inverse * residual
    if a != 0.0:
        value = value + a * last[center]
    step[center] = value
    if zero and a == 0.0:
        x[...] = value
    else:
        x += value
