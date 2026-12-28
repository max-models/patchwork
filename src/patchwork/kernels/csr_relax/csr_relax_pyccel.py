"""Gauss--Seidel over one colour of a CSR matrix's rows, with OpenMP.

The Pyccel version (CPU) of the ``csr_relax`` kernel; ``csr_relax_numpy.py`` next to this
file is the NumPy version, with the same arguments. Used by
`patchwork.solvers.distributed_multigrid.DistributedMultigrid`, which exchanges the ghosts
after every colour (``multigrid_vcycle`` runs all colours of all levels on one rank).

The rows ``[low, high)`` are one colour: they do not couple, so the result does not depend
on ``num_threads``. ``x`` holds the rank's own values, numbered as the rows, and then its
ghosts. ``ptr`` and ``idx`` may be 32-bit.
"""

from typing import TypeVar

I = TypeVar("I", "int32", "int64")  # noqa: E741, F821 -- Pyccel types


def csr_relax(
    ptr: "I[:]",
    idx: "I[:]",
    val: "float[:]",
    low: int,
    high: int,
    num_threads: int,
    b: "float[:]",
    x: "float[:]",
) -> None:
    """Solve the rows ``[low, high)`` of ``A x = b`` for their own unknowns."""
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(total, diagonal, k, column)
    # fmt: on
    for row in range(low, high):
        total = b[row]
        diagonal = 0.0
        for k in range(ptr[row], ptr[row + 1]):
            column = idx[k]
            if column == row:
                diagonal += val[k]
            else:
                total -= val[k] * x[column]
        x[row] = total / diagonal
