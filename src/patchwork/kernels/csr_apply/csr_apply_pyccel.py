"""Add a CSR matrix's product to a vector: ``out = keep * out + scale * A x``, with OpenMP.

The Pyccel version (CPU) of the ``csr_apply`` kernel; ``csr_apply_numpy.py`` next to this
file is the NumPy version, with the same arguments. Used by
`patchwork.solvers.distributed_multigrid.DistributedMultigrid` for a rank's rows of the
operators, interpolations and restrictions, ``x`` holding the rank's own values and then
its ghosts. ``keep = 0`` still reads ``out``, which must be finite. ``ptr`` has one entry
more than ``out``.
"""


def csr_apply(
    ptr: "int[:]",
    idx: "int[:]",
    val: "float[:]",
    keep: float,
    scale: float,
    num_threads: int,
    x: "float[:]",
    out: "float[:]",
) -> None:
    """Set ``out`` to ``keep * out + scale * A x``."""
    rows = out.shape[0]
    # fmt: off
    #$ omp parallel for num_threads(num_threads) private(total, k)
    # fmt: on
    for row in range(rows):
        total = 0.0
        for k in range(ptr[row], ptr[row + 1]):
            total += val[k] * x[idx[k]]
        out[row] = keep * out[row] + scale * total
