"""The transfer_cells_2d kernel: the C++ 2D cell transfer."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
