"""Apply compact fractional interpolation rows from a received scratch array."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
