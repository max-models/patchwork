"""The block_restrict kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per cell of the coarse
box), else the Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE, coarse_cells

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=coarse_cells)
