"""The csr_combine kernel: ``out = alpha b + beta A x`` with 32-bit indices, C++, NumPy and CUDA.

The device V-cycle runs it for residuals, products and both transfers between levels, one
thread per row; the host cycles have the 64-bit ``csr_apply`` and SciPy.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
