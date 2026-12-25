"""One Chebyshev (or damped Jacobi) step on a block's box, with OpenMP.

The Pyccel version (CPU) of the ``block_chebyshev`` kernel; ``block_chebyshev_numpy.py``
next to this file is the NumPy version, with the same arguments. Called by
`patchwork.solvers.block_multigrid`; the block, its box and the stencil (``shape``,
``ghost``, ``shifts``, ``coef``) are those of ``block_stencil``.

``x`` is the iterate in the block's box (the ghost cells the rows reach filled), ``b``
the right-hand side and ``d`` the last step, both on the block's own nodes. At every own
node the step is ``value = c * (b - A x) / diagonal + a * d`` (``d`` not read if ``a``
is 0; the diagonal is the coefficient of the zero shift); ``out`` gets ``x + value``, and ``d`` gets ``value`` if ``keep`` is nonzero. With
``zero`` nonzero the iterate is zero: ``x`` is not read and ``out`` gets ``value``.
``out`` is the block with ``out_ghost`` ghost layers per axis: the box (``ghost``) or
the own nodes alone (zeros); only its own nodes are written, and it is not ``x``. A
stencil of seven or five offsets (the next nodes in three or two dimensions) has its
sum written out, the others a loop over the offsets.
"""


def block_chebyshev(
    shape: "int[:]",
    ghost: "int[:]",
    shifts: "int[:]",
    coef: "float[:,:]",
    a: float,
    c: float,
    zero: int,
    keep: int,
    num_threads: int,
    b: "float[:]",
    x: "float[:]",
    d: "float[:]",
    out_ghost: "int[:]",
    out: "float[:]",
) -> None:
    """One step from ``x`` into ``out`` (see the module)."""
    n0 = shape[0]
    n1 = shape[1]
    n2 = shape[2]
    g0 = ghost[0]
    g1 = ghost[1]
    g2 = ghost[2]
    e1 = n1 + 2 * g1
    e2 = n2 + 2 * g2
    o0 = out_ghost[0]
    o1 = out_ghost[1]
    o2 = out_ghost[2]
    f1 = n1 + 2 * o1
    f2 = n2 + 2 * o2
    count = shifts.shape[0]
    m = 0  # the diagonal: the coefficient of the zero shift
    for q in range(count):
        if shifts[q] == 0:
            m = q
    if count == 7 and zero == 0:  # the next nodes: the sum written out, in registers
        s0 = shifts[0]
        s1 = shifts[1]
        s2 = shifts[2]
        s3 = shifts[3]
        s4 = shifts[4]
        s5 = shifts[5]
        s6 = shifts[6]
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, row, center, place, at, value)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                place = ((i + o0) * f1 + j + o1) * f2 + o2
                for k in range(n2):
                    at = center + k
                    value = (
                        c
                        * (
                            b[row + k]
                            - coef[0, row + k] * x[at + s0]
                            - coef[1, row + k] * x[at + s1]
                            - coef[2, row + k] * x[at + s2]
                            - coef[3, row + k] * x[at + s3]
                            - coef[4, row + k] * x[at + s4]
                            - coef[5, row + k] * x[at + s5]
                            - coef[6, row + k] * x[at + s6]
                        )
                        / coef[m, row + k]
                    )
                    out[place + k] = value
                if a != 0.0:
                    for k in range(n2):
                        out[place + k] += a * d[row + k]
                if keep != 0:
                    for k in range(n2):
                        d[row + k] = out[place + k]
                for k in range(n2):
                    out[place + k] += x[center + k]
    elif count == 5 and zero == 0:  # the next nodes in two dimensions
        s0 = shifts[0]
        s1 = shifts[1]
        s2 = shifts[2]
        s3 = shifts[3]
        s4 = shifts[4]
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, row, center, place, at, value)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                place = ((i + o0) * f1 + j + o1) * f2 + o2
                for k in range(n2):
                    at = center + k
                    value = (
                        c
                        * (
                            b[row + k]
                            - coef[0, row + k] * x[at + s0]
                            - coef[1, row + k] * x[at + s1]
                            - coef[2, row + k] * x[at + s2]
                            - coef[3, row + k] * x[at + s3]
                            - coef[4, row + k] * x[at + s4]
                        )
                        / coef[m, row + k]
                    )
                    out[place + k] = value
                if a != 0.0:
                    for k in range(n2):
                        out[place + k] += a * d[row + k]
                if keep != 0:
                    for k in range(n2):
                        d[row + k] = out[place + k]
                for k in range(n2):
                    out[place + k] += x[center + k]
    else:
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, q, row, center, place, at)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                place = ((i + o0) * f1 + j + o1) * f2 + o2
                # the residual first, in the row of out
                for k in range(n2):
                    out[place + k] = b[row + k]
                if zero == 0:
                    for q in range(count):
                        at = center + shifts[q]
                        for k in range(n2):
                            out[place + k] -= coef[q, row + k] * x[at + k]
                if a != 0.0:
                    for k in range(n2):
                        out[place + k] = (
                            c * out[place + k] / coef[m, row + k] + a * d[row + k]
                        )
                else:
                    for k in range(n2):
                        out[place + k] = c * out[place + k] / coef[m, row + k]
                if keep != 0:
                    for k in range(n2):
                        d[row + k] = out[place + k]
                if zero == 0:
                    for k in range(n2):
                        out[place + k] += x[center + k]
