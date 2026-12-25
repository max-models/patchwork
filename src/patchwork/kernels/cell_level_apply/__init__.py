"""The cell_level_apply kernel: residual, smoothing and product on a cell level."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
