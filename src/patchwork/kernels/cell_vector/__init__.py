"""The cell_vector kernel: fused vector combinations of the cell solver."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
