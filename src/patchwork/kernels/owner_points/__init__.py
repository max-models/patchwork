"""The owner_points kernel: Pyccel, C, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per point), else
the compiled C or Pyccel version, or the NumPy version if neither is available.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from="last_axis")
