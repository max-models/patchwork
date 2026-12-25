"""Gather and scatter flat indices for the sparse halo exchange.

The compiled version packs ``data[indices]`` into ``buffer`` or scatters
``buffer`` into ``data[indices]``; Python falls back to NumPy indexing.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
