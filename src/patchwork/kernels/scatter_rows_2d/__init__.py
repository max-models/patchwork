"""The scatter_rows_2d kernel: C++, Pyccel and NumPy versions with the same arguments.

A host-only kernel (no CUDA version, so not in the catalog): the one-component 2D linear
deposit on contiguous rows, which `patchwork.LINEAR` takes for NumPy arrays when its C++
version is built (``scatter_linear_2d`` otherwise). The Pyccel and NumPy versions are its
references; the C++ one is preferred where a C++ compiler is available.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
