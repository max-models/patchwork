"""The splice_rows kernel: a CSR matrix from kept rows of an old one and fresh rows.

The C++ version runs where it is compiled, else the NumPy version with the same
arguments.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
