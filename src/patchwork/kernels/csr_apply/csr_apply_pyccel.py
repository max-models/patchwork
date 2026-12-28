"""Add a CSR matrix's product to a vector: ``out = keep * out + scale * A x``, with OpenMP.

The Pyccel version (CPU) of the ``csr_apply`` kernel; ``csr_apply_numpy.py`` next to this
file is the NumPy version, with the same arguments. Used by
`patchwork.solvers.distributed_multigrid.DistributedMultigrid` for a rank's rows of the
operators, interpolations and restrictions, ``x`` holding the rank's own values and then
its ghosts. With ``keep = 0`` the old ``out`` is not read. ``ptr`` has one entry more than
``out``. ``ptr`` and ``idx`` may be 32-bit, and the
values and vectors single precision (the sums are double here).
"""

from typing import TypeVar

I = TypeVar("I", "int32", "int64")  # noqa: E741, F821 -- Pyccel types
V = TypeVar("V", "float32", "float64")  # noqa: F821 -- Pyccel types


def csr_apply(
    ptr: "I[:]",
    idx: "I[:]",
    val: "V[:]",
    keep: float,
    scale: float,
    num_threads: int,
    x: "V[:]",
    out: "V[:]",
) -> None:
    """Set ``out`` to ``keep * out + scale * A x``."""
    rows = out.shape[0]
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(total, k)
    # fmt: on
    for row in range(rows):
        total = 0.0
        for k in range(ptr[row], ptr[row + 1]):
            total += float(val[k]) * float(x[idx[k]])
        if keep == 0.0:
            out[row] = scale * total
        else:
            out[row] = keep * out[row] + scale * total
