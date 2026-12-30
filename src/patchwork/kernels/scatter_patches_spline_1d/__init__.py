"""The scatter_patches_spline_1d kernel: C++ and NumPy versions of the same arguments.

``kernel(...)`` runs the C++ version, or the NumPy one if the compiler is
unavailable (see ``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
