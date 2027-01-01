"""The gather_linear_3d kernel: C++, Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
C++ version, the Pyccel version, or the NumPy version if the compiler is unavailable
(see ``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE

# positions and results of a wider marker store: the Pyccel version on the strided array
# is at least as fast as a copy and the C++ version
kernel = KERNEL_PACKAGE.from_folder(__name__, strided=True)
