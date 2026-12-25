"""The block_prolong kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per fine node of the
block), else the Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE, fine_nodes

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=fine_nodes)
