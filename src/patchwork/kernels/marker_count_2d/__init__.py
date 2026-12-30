"""The marker_count_2d kernel: markers counted in the cells of a uniform 2D grid.

The C++ version runs where it is compiled, else the NumPy version with the same
arguments.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
