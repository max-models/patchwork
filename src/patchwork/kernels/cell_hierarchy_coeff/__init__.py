"""The cell_hierarchy_coeff kernel: build dense patch diffusion fields."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
