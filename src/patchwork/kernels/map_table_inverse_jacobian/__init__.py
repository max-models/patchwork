"""The map_table_inverse_jacobian kernel: DF^-1 of a bicubic map table.

``kernel(...)`` runs the CUDA version on CuPy arrays, else the C++ version or the
NumPy version. The inverse Jacobian is ``(4, N)`` in row-major order.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[1].shape[1]),
)
