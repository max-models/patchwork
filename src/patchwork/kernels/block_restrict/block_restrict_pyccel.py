"""The transposed interpolation of a fine block's nodes into a coarse block's box, with OpenMP.

The Pyccel version (CPU) of the ``block_restrict`` kernel; ``block_restrict_numpy.py``
next to this file is the NumPy version, with the same arguments. Called by
`patchwork.solvers.block_multigrid`: the transpose of ``block_prolong``, parallel over
the coarse box's planes along the first axis, so no two threads write one cell.

Along axis ``a``, coarse box cell ``c`` takes the fine nodes ``fine[a, p]`` with
weights ``share[a, p]`` for ``p`` in ``start[a, c] : start[a, c + 1]`` (the fine
nodes whose interpolation reaches the cell, and their weights in it); ``left``,
``right`` and ``weight`` are the tables of ``block_prolong`` (the two cells of
every fine node along an axis). A plane gathers its fine planes (first axis) and
adds every fine node of them to its four cells in the plane (the other two axes). ``coarse``
(``cbox`` cells per axis, C order) gets, at every cell, the sum of ``active * r``
over those fine nodes times the product of the three weights: the cell's part of
``P^T (active r)``. ``r`` holds the fine block's ``shape`` nodes in C order.
"""


def block_restrict(
    shape: "int[:]",
    cbox: "int[:]",
    start: "int[:,:]",
    fine: "int[:,:]",
    share: "float[:,:]",
    left: "int[:,:]",
    right: "int[:,:]",
    weight: "float[:,:]",
    active: "float[:]",
    r: "float[:]",
    num_threads: int,
    coarse: "float[:]",
) -> None:
    """Write the parts of ``P^T (active r)`` to the cells of ``coarse`` (see the module)."""
    n1 = shape[1]
    n2 = shape[2]
    c0 = cbox[0]
    c1 = cbox[1]
    c2 = cbox[2]
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(cell, p0, i, w0, j, k, row, base, l1, r1, w1, value)
    # fmt: on
    for a in range(c0):
        for cell in range(a * c1 * c2, (a + 1) * c1 * c2):
            coarse[cell] = 0.0
        for p0 in range(start[0, a], start[0, a + 1]):
            i = fine[0, p0]
            w0 = share[0, p0]
            for j in range(n1):
                row = (i * n1 + j) * n2
                base = a * c1
                l1 = (base + left[1, j]) * c2
                r1 = (base + right[1, j]) * c2
                w1 = weight[1, j]
                for k in range(n2):
                    value = w0 * active[row + k] * r[row + k]
                    coarse[l1 + left[2, k]] += value * w1 * weight[2, k]
                    coarse[l1 + right[2, k]] += value * w1 * (1.0 - weight[2, k])
                    coarse[r1 + left[2, k]] += value * (1.0 - w1) * weight[2, k]
                    coarse[r1 + right[2, k]] += (
                        value * (1.0 - w1) * (1.0 - weight[2, k])
                    )
