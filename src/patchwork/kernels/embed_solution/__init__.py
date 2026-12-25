"""The embed_solution kernel: C++, Pyccel and NumPy versions with the same arguments.

A host-only kernel (no CUDA version). ``kernel(...)`` runs the C++ version, the Pyccel
version, or the NumPy version if the compiler is unavailable.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
