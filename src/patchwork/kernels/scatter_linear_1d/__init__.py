"""The scatter_linear_1d kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and
otherwise the Pyccel version, or the NumPy version if Pyccel is unavailable
(see ``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE

# a column of a field: the Pyccel version on the strided array
# is at least as fast as a copy and the C++ version
kernel = KERNEL_PACKAGE.from_folder(__name__, strided=True)
