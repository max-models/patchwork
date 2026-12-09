"""The vector updates of a conjugate-gradient step, in one pass, with OpenMP.

The Pyccel version (CPU) of the ``block_cg`` kernel; ``block_cg_numpy.py`` next to this
file is the NumPy version, with the same arguments. Called by
`patchwork.solvers.block_multigrid` on a rank's block (``shape`` nodes, three axes).

With ``direction`` 0 the iterate and the residual take the step along ``d``:
``x += alpha * d`` and ``r -= alpha * q`` (``q`` the image ``A d``). With ``direction``
nonzero the next direction is ``d = q + alpha * d`` (``q`` the preconditioned residual,
``alpha`` the ratio of its products), written to ``d`` and to the own nodes of ``box``
(the block with ``ghost`` layers per axis, for the next product); ``x`` and ``r`` are
not touched. ``d``, ``q``, ``x`` and ``r`` hold the own nodes in C order.
"""


def block_cg(
    shape: "int[:]",
    ghost: "int[:]",
    alpha: float,
    direction: int,
    num_threads: int,
    d: "float[:]",
    q: "float[:]",
    x: "float[:]",
    box: "float[:]",
    r: "float[:]",
) -> None:
    """One update of a CG step (see the module)."""
    n0 = shape[0]
    n1 = shape[1]
    n2 = shape[2]
    e1 = n1 + 2 * ghost[1]
    e2 = n2 + 2 * ghost[2]
    g0 = ghost[0]
    g1 = ghost[1]
    g2 = ghost[2]
    if direction != 0:
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(j, k, row, center)
        # fmt: on
        for i in range(n0):
            for j in range(n1):
                row = (i * n1 + j) * n2
                center = ((i + g0) * e1 + j + g1) * e2 + g2
                for k in range(n2):
                    d[row + k] = q[row + k] + alpha * d[row + k]
                    box[center + k] = d[row + k]
    else:
        # fmt: off
        #$ omp parallel for num_threads(num_threads)
        # fmt: on
        for i in range(n0 * n1 * n2):
            x[i] += alpha * d[i]
            r[i] -= alpha * q[i]
