"""Structured restriction means for cell-centred fine patches, any ratio and dimension."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
