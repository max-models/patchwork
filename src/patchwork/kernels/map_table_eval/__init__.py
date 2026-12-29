"""The map_table_eval kernel: F and DF of a bicubic map table, in C++, CUDA and NumPy.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise
the C++ version, or the NumPy version if the compiler is unavailable. The table is
``nx * ny * 32`` doubles: per cell the 4 x 4 x 2 coefficients of F in C order. The
positions are ``(2, N)``, the values ``(2, N)`` and the Jacobian ``(4, N)`` in
row-major order ``J_00, J_01, J_10, J_11``.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[1].shape[1]),
)
