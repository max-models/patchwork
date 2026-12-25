"""The row_sum kernel: C++ (or Pyccel) and NumPy versions of the same arguments."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
