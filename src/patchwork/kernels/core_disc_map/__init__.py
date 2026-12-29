"""The core_disc_map kernel: point and Jacobian of the core-disc map, in C++, CUDA and NumPy.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise
the C++ version, or the NumPy version if the compiler is unavailable. The positions
are ``(2, N)``, the values ``(2, N)`` and the Jacobian ``(4, N)`` in row-major order
``J_00, J_01, J_10, J_11``.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[0].shape[1]),
)
