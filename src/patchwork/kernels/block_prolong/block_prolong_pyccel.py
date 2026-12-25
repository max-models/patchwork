"""Add the interpolation of a coarse block's box to a fine block's nodes, with OpenMP.

The Pyccel version (CPU) of the ``block_prolong`` kernel; ``block_prolong_numpy.py``
next to this file is the NumPy version, with the same arguments. Called by
`patchwork.solvers.block_multigrid` for the coarse correction of a rank's block.

The interpolation is the tensor product of linear interpolations along the three
axes: fine node ``i`` of axis ``a`` takes ``weight[a, i]`` of coarse box cell
``left[a, i]`` and ``1 - weight[a, i]`` of cell ``right[a, i]`` (a missing or
uncoarsened axis has ``weight`` 1). ``coarse`` is the coarse block's box (C order,
``cbox`` cells per axis), its ghost cells filled; ``x`` is the fine block's box
(``ghost`` layers per axis around its ``shape`` nodes, C order) and its own nodes get
``active * P coarse`` added (``active`` 0 on the prescribed nodes, 1 elsewhere, over the
own nodes in C order).
"""


def block_prolong(
    shape: "int[:]",
    cbox: "int[:]",
    left: "int[:,:]",
    right: "int[:,:]",
    weight: "float[:,:]",
    active: "float[:]",
    coarse: "float[:]",
    ghost: "int[:]",
    num_threads: int,
    x: "float[:]",
) -> None:
    """Add ``active * P coarse`` to ``x`` (see the module)."""
    n0 = shape[0]
    n1 = shape[1]
    n2 = shape[2]
    c1 = cbox[1]
    c2 = cbox[2]
    g0 = ghost[0]
    g1 = ghost[1]
    g2 = ghost[2]
    e1 = n1 + 2 * g1
    e2 = n2 + 2 * g2
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(j, k, row, center, l0, r0, w0, l1, r1, w1, ll, lr, rl, rr, total)
    # fmt: on
    for i in range(n0):
        l0 = left[0, i] * c1
        r0 = right[0, i] * c1
        w0 = weight[0, i]
        for j in range(n1):
            l1 = left[1, j]
            r1 = right[1, j]
            w1 = weight[1, j]
            ll = (l0 + l1) * c2
            lr = (l0 + r1) * c2
            rl = (r0 + l1) * c2
            rr = (r0 + r1) * c2
            row = (i * n1 + j) * n2
            center = ((i + g0) * e1 + j + g1) * e2 + g2
            for k in range(n2):
                total = w0 * (
                    w1
                    * (
                        weight[2, k] * coarse[ll + left[2, k]]
                        + (1.0 - weight[2, k]) * coarse[ll + right[2, k]]
                    )
                    + (1.0 - w1)
                    * (
                        weight[2, k] * coarse[lr + left[2, k]]
                        + (1.0 - weight[2, k]) * coarse[lr + right[2, k]]
                    )
                ) + (1.0 - w0) * (
                    w1
                    * (
                        weight[2, k] * coarse[rl + left[2, k]]
                        + (1.0 - weight[2, k]) * coarse[rl + right[2, k]]
                    )
                    + (1.0 - w1)
                    * (
                        weight[2, k] * coarse[rr + left[2, k]]
                        + (1.0 - weight[2, k]) * coarse[rr + right[2, k]]
                    )
                )
                x[center + k] += active[row + k] * total
