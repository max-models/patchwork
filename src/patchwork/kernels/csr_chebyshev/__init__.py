"""The csr_chebyshev kernel: one Chebyshev step on CSR rows, C++, NumPy and CUDA.

The device V-cycle smooths with it, one launch per step; ``block_chebyshev`` is the same step
on the stencil of a uniform block.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
