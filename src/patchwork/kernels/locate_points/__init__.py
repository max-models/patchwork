"""The locate_points kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per point), else the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE

# one thread per point: the points are (3, n)
kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from="last_axis")
