"""The transfer_cells_2d kernel: the C++ and NumPy 2D cell transfer."""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
