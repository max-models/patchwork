"""The cell_transfer kernel: prolongation and restriction between cell levels."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
