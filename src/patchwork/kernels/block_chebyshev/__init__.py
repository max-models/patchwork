"""The block_chebyshev kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per node of the
block), else the Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE, nodes_of_stencil

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=nodes_of_stencil)
