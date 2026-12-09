"""One Chebyshev (or damped Jacobi) step on a block with one ghost layer, with OpenMP.

The Pyccel version (CPU) of the ``block_chebyshev`` kernel; ``block_chebyshev_numpy.py``
next to this file is the NumPy version, with the same arguments. Called by
`patchwork.solvers.block_multigrid`; the block, its box and the stencil (``shape``,
``ghost``, ``shifts``, ``coef``) are those of ``block_stencil``.

``last`` and ``step`` are boxes of the block (the last step and the next one). At every
own node, the residual first takes the last step's image: ``residual -= A last`` if
``product`` is 1, ``residual = b - A last`` if it is 2 (``last`` holding the iterate:
the first step from a given ``x``), unchanged if it is 0. Then ``step = a * last + c *
inverse * residual`` (``last`` not read if ``a`` is 0) and ``x`` takes it (``x +=
step``, or ``x = step`` if ``zero`` is nonzero). Only the own nodes of ``step`` are
written. The updates of a step in one pass over the block.
"""


def block_chebyshev(
    shape: "int[:]",
    ghost: "int[:]",
    shifts: "int[:]",
    coef: "float[:,:]",
    inverse: "float[:]",
    a: float,
    c: float,
    product: int,
    zero: int,
    num_threads: int,
    b: "float[:]",
    last: "float[:]",
    residual: "float[:]",
    x: "float[:]",
    step: "float[:]",
) -> None:
    """One step: ``residual``, ``x`` and ``step`` updated (see the module)."""
    n0 = shape[0]
    n1 = shape[1]
    n2 = shape[2]
    g0 = ghost[0]
    g1 = ghost[1]
    g2 = ghost[2]
    e1 = n1 + 2 * g1
    e2 = n2 + 2 * g2
    count = shifts.shape[0]
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(j, k, q, row, center, at, value)
    # fmt: on
    for i in range(n0):
        for j in range(n1):
            row = (i * n1 + j) * n2
            center = ((i + g0) * e1 + j + g1) * e2 + g2
            if product == 2:
                for k in range(n2):
                    residual[row + k] = b[row + k]
            if product != 0:
                for q in range(count):
                    at = center + shifts[q]
                    for k in range(n2):
                        residual[row + k] -= coef[q, row + k] * last[at + k]
            if a != 0.0:
                for k in range(n2):
                    value = (
                        a * last[center + k] + c * inverse[row + k] * residual[row + k]
                    )
                    step[center + k] = value
                    x[row + k] += value
            elif zero != 0:
                for k in range(n2):
                    value = c * inverse[row + k] * residual[row + k]
                    step[center + k] = value
                    x[row + k] = value
            else:
                for k in range(n2):
                    value = c * inverse[row + k] * residual[row + k]
                    step[center + k] = value
                    x[row + k] += value
