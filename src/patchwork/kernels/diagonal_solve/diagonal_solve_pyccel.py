"""A solve by the eigenvectors of every axis on a small uniform 3D box, on the threads.

The Pyccel version (CPU) of the ``diagonal_solve`` kernel; ``diagonal_solve_numpy.py``
next to this file is the NumPy version, with the same arguments. Loaded by
`patchwork.kernels.diagonal_solve`, compiled with Pyccel on first use.

An operator that is a sum over the axes of one matrix per axis, ``K_a = B_a L_a F_a``
with ``B_a = F_a^{-1}`` and ``L_a`` diagonal, is solved by the products of every
axis's forward matrix, a division by the sums of the eigenvalues and the products of
the backward matrices (the fast diagonalization method). ``data`` (``n0 * n1 * n2``,
C order) is multiplied by ``inverse_volumes``, then replaced by the solution;
``work`` is scratch of the same size. Each matrix is ``n_a * n_a`` in C order:
``forward0[i * n0 + k]``, ``forward1[j * n1 + k]``, ``backward1``, ``backward0`` the
same way; ``forward2t`` and ``backward2t`` transposed (``forward2t[k * n2 + m]`` is
row ``m``, column ``k``), so every pass runs along rows of the last axis.
``inverse[(i * n1 + j) * n2 + m]`` is one over the sum of the eigenvalues (zero for a
dropped mode).

With OpenMP the ``n0 * n1`` rows of every pass are split over the threads; the seven
passes are one parallel region, with a barrier between them.
"""


def diagonal_solve(
    data: "float[:]",
    work: "float[:]",
    inverse_volumes: "float[:]",
    forward0: "float[:]",
    forward1: "float[:]",
    forward2t: "float[:]",
    inverse: "float[:]",
    backward2t: "float[:]",
    backward1: "float[:]",
    backward0: "float[:]",
    shape: "int[:]",
) -> None:
    """Replace ``data`` by the solution for ``data / volumes`` (see the module)."""
    n0 = shape[0]
    n1 = shape[1]
    n2 = shape[2]
    rows = n0 * n1
    # fmt: off
    #$ omp parallel private(row, i, j, k, m, base, source, coefficient)
    #$ omp for
    # fmt: on
    for row in range(rows):
        base = row * n2
        for m in range(n2):
            data[base + m] = data[base + m] * inverse_volumes[base + m]
    # fmt: off
    #$ omp for
    # fmt: on
    for row in range(rows):
        # axis 0: work[i, j, :] = sum_k forward0[i, k] data[k, j, :]
        i = row // n1
        j = row - i * n1
        base = row * n2
        for m in range(n2):
            work[base + m] = 0.0
        for k in range(n0):
            coefficient = forward0[i * n0 + k]
            source = (k * n1 + j) * n2
            for m in range(n2):
                work[base + m] += coefficient * data[source + m]
    # fmt: off
    #$ omp for
    # fmt: on
    for row in range(rows):
        # axis 1: data[i, j, :] = sum_k forward1[j, k] work[i, k, :]
        i = row // n1
        j = row - i * n1
        base = row * n2
        for m in range(n2):
            data[base + m] = 0.0
        for k in range(n1):
            coefficient = forward1[j * n1 + k]
            source = (i * n1 + k) * n2
            for m in range(n2):
                data[base + m] += coefficient * work[source + m]
    # fmt: off
    #$ omp for
    # fmt: on
    for row in range(rows):
        # axis 2, then the eigenvalues: work[i, j, m] = inverse * sum_k data[i, j, k] f2[m, k]
        base = row * n2
        for m in range(n2):
            work[base + m] = 0.0
        for k in range(n2):
            coefficient = data[base + k]
            for m in range(n2):
                work[base + m] += coefficient * forward2t[k * n2 + m]
        for m in range(n2):
            work[base + m] = work[base + m] * inverse[base + m]
    # fmt: off
    #$ omp for
    # fmt: on
    for row in range(rows):
        # back along axis 2: data[i, j, m] = sum_k work[i, j, k] b2[m, k]
        base = row * n2
        for m in range(n2):
            data[base + m] = 0.0
        for k in range(n2):
            coefficient = work[base + k]
            for m in range(n2):
                data[base + m] += coefficient * backward2t[k * n2 + m]
    # fmt: off
    #$ omp for
    # fmt: on
    for row in range(rows):
        # back along axis 1: work[i, j, :] = sum_k backward1[j, k] data[i, k, :]
        i = row // n1
        j = row - i * n1
        base = row * n2
        for m in range(n2):
            work[base + m] = 0.0
        for k in range(n1):
            coefficient = backward1[j * n1 + k]
            source = (i * n1 + k) * n2
            for m in range(n2):
                work[base + m] += coefficient * data[source + m]
    # fmt: off
    #$ omp for
    # fmt: on
    for row in range(rows):
        # back along axis 0: data[i, j, :] = sum_k backward0[i, k] work[k, j, :]
        i = row // n1
        j = row - i * n1
        base = row * n2
        for m in range(n2):
            data[base + m] = 0.0
        for k in range(n0):
            coefficient = backward0[i * n0 + k]
            source = (k * n1 + j) * n2
            for m in range(n2):
                data[base + m] += coefficient * work[source + m]
    # fmt: off
    #$ omp end parallel
    # fmt: on
