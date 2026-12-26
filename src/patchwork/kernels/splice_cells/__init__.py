"""The splice_cells kernel: the leaf cells and nodes of a mesh of which some patches moved.

The C++ version runs where it is compiled, else the NumPy version with the same
arguments.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
