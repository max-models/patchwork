"""Structured restriction means for cell-centred 3D fine patches, ratio 2."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
