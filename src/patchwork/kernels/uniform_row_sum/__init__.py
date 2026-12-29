"""Uniform means of sampled rows of a flat array.

The C++ and NumPy versions compute the mean of each row of ``samples`` into
``result``.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
