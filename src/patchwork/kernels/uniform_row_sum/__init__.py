"""Uniform means of sampled rows of a flat array.

The compiled version computes the mean of each row of ``samples`` into
``result``; Python falls back to the weighted row sum with uniform weights.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
