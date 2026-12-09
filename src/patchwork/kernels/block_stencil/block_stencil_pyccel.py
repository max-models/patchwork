"""The product or the residual of a stencil on a block with one ghost layer, with OpenMP.

The Pyccel version (CPU) of the ``block_stencil`` kernel; ``block_stencil_numpy.py``
next to this file is the NumPy version, with the same arguments. Called by
`patchwork.solvers.block_multigrid` for the rows of a rank's block.

The block has ``shape`` nodes (three axes; a missing axis has one node and no ghost
layer). Its own vectors (``b``, ``out``) hold the nodes in C order. ``x`` is the
block's box: the nodes with ``ghost[a]`` (0 or 1) more on each side of axis ``a``, also
in C order, the ghost layer holding the neighbours' values. Row ``r`` of the operator
at own node ``(i, j, k)`` is ``sum_q coef[q, r] * x[center + shifts[q]]``, where
``center`` is the node's place in the box and ``shifts[q]`` the flat offset of the
``q``-th neighbour there. ``out`` gets ``b - A x`` if ``residual`` is nonzero, else
``A x`` (``b`` not read). A stencil of seven or five offsets (the next nodes in three
or two dimensions) has its sum written out, the others a loop over the offsets.
"""


def block_stencil(
    shape: "int[:]",
    ghost: "int[:]",
    shifts: "int[:]",
    coef: "float[:,:]",
    x: "float[:]",
    b: "float[:]",
    residual: int,
    num_threads: int,
    out: "float[:]",
) -> None:
    """Write ``b - A x`` or ``A x`` to ``out`` (see the module)."""
    n0 = shape[0]
    n1 = shape[1]
    n2 = shape[2]
    g0 = ghost[0]
    g1 = ghost[1]
    g2 = ghost[2]
    e1 = n1 + 2 * g1
    e2 = n2 + 2 * g2
    count = shifts.shape[0]
    if count == 7:  # the next nodes: the sum written out, in registers along a row
        s0 = shifts[0]
        s1 = shifts[1]
        s2 = shifts[2]
        s3 = shifts[3]
        s4 = shifts[4]
        s5 = shifts[5]
        s6 = shifts[6]
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, row, center, at, value)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                for k in range(n2):
                    at = center + k
                    value = (
                        coef[0, row + k] * x[at + s0]
                        + coef[1, row + k] * x[at + s1]
                        + coef[2, row + k] * x[at + s2]
                        + coef[3, row + k] * x[at + s3]
                        + coef[4, row + k] * x[at + s4]
                        + coef[5, row + k] * x[at + s5]
                        + coef[6, row + k] * x[at + s6]
                    )
                    out[row + k] = value
                if residual != 0:
                    for k in range(n2):
                        out[row + k] = b[row + k] - out[row + k]
    elif count == 5:  # the next nodes in two dimensions
        s0 = shifts[0]
        s1 = shifts[1]
        s2 = shifts[2]
        s3 = shifts[3]
        s4 = shifts[4]
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, row, center, at, value)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                for k in range(n2):
                    at = center + k
                    value = (
                        coef[0, row + k] * x[at + s0]
                        + coef[1, row + k] * x[at + s1]
                        + coef[2, row + k] * x[at + s2]
                        + coef[3, row + k] * x[at + s3]
                        + coef[4, row + k] * x[at + s4]
                    )
                    out[row + k] = value
                if residual != 0:
                    for k in range(n2):
                        out[row + k] = b[row + k] - out[row + k]
    else:
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, q, row, center, at)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                if residual != 0:
                    for k in range(n2):
                        out[row + k] = b[row + k]
                else:
                    for k in range(n2):
                        out[row + k] = 0.0
                for q in range(count):
                    at = center + shifts[q]
                    for k in range(n2):
                        out[row + k] -= coef[q, row + k] * x[at + k]
                if residual == 0:
                    for k in range(n2):
                        out[row + k] = -out[row + k]
