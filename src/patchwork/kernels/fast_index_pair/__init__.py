"""Gather and scatter paired flat indices between two host arrays.

The compiled version copies ``target[to_index[k]] = source[from_index[k]]``;
the NumPy path falls back to fancy indexing.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
