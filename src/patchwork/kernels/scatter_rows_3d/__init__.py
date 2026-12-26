"""The scatter_rows_3d kernel: C++ and NumPy versions with the same arguments.

A host-only kernel (no CUDA version, so not in the catalog): the one-component 3D linear
deposit on contiguous rows, which `patchwork.LINEAR` takes for NumPy arrays when its C++
version is built (``scatter_linear_3d`` otherwise).
"""

from patchwork.kernels import KERNEL_PACKAGE

# no Pyccel version: without a C++ compiler the NumPy one runs
kernel = KERNEL_PACKAGE.from_folder(__name__, host_suffix="_numpy", compile_host=None)
