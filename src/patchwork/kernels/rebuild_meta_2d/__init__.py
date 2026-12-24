"""The rebuild_meta_2d kernel: C++ (or Pyccel) versions of the same arguments."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
