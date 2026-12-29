"""The map_table_inverse kernel: Newton's method on a bicubic map table.

``kernel(...)`` runs the CUDA version on CuPy arrays, else the C++ version or the
NumPy version. The starting points come from a lookup grid over the physical box;
``failed`` (``int32``, one per point) is 1 where Newton did not converge.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[2].shape[1]),
)
