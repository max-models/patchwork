"""The scatter_patches_2d kernel: C++ (or Pyccel) and NumPy versions of the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays, else the C++ version, the
Pyccel version, or the NumPy version if the compiler is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from="last_axis")
