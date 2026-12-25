"""Structured same-level halo copies between local cell-centred patches."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
