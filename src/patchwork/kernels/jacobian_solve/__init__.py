"""The jacobian_solve kernel: the logical covector of a vector field at many points.

The C++ version runs where it is compiled, else the NumPy version with the same
arguments.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
