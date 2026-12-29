"""The map_table_pullback kernel: DF^-1 v of a bicubic map table at logical markers.

``kernel(...)`` runs the CUDA version on CuPy arrays, else the C++ version or the
NumPy version. The positions and vectors are ``(2, N)`` and the result ``(2, N)``.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[1].shape[1]),
)
