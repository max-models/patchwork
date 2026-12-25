"""The deposit_nodes_1d kernel: C++, Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per point, atomic
additions), else the C++ version, the Pyccel version, or the NumPy version if the
compiler is unavailable (see ``cunumpy.kernels.set_host_kernel_implementation`` to
choose).
"""

from patchwork.kernels import KERNEL_PACKAGE, points_of_charges

# one thread per deposited point: as many as charges, the second argument
kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=points_of_charges)
