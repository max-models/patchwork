"""The multigrid_vcycle kernel: C++, Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread block: launch with
``grid=1, block=...``), else the C++ version, the Pyccel version, or the NumPy version
if the compiler is unavailable (see ``cunumpy.kernels.set_host_kernel_implementation``
to choose).
"""

from patchwork.kernels import KERNEL_PACKAGE

# the launch shape is given by the caller: one block
kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=None)
