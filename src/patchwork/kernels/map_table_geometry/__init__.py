"""The map_table_geometry kernel: det, metric, inverse metric and cofactor of a table.

``kernel(...)`` runs the CUDA version on CuPy arrays, else the C++ version or the
NumPy version. The positions are ``(2, N)`` and ``geometry`` is ``(11, N)``:
row 0 is ``det DF``, rows 1 to 3 the upper triangle ``G00, G01, G11`` of the
metric, rows 4 to 6 the upper triangle ``Gi00, Gi01, Gi11`` of its inverse, and
rows 7 to 10 the cofactor ``cof(DF) = det DF * DF^-T`` in row-major order.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[1].shape[1]),
)
