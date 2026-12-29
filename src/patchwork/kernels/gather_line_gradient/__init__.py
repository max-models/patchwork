"""The gather_line_gradient kernel: C++, CUDA and NumPy versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
C++ version, or the NumPy version if there is no C++ compiler.
"""

from patchwork.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(__name__, host_suffix="_numpy", compile_host=None)
