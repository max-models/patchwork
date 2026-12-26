"""The cells_touching kernel: which cells have a corner among some nodes.

The C++ version runs where it is compiled, else the NumPy version with the same
arguments.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
