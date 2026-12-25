"""The csr_relax kernel: C++, Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per row of the colour),
else the C++ version, the Pyccel version, or the NumPy version if the compiler is
unavailable (see ``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE, rows_of_colour

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=rows_of_colour)
