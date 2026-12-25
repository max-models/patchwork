"""The gather_nodes_3d kernel: C++ (or Pyccel) and NumPy versions of the same arguments."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from="last_axis")
