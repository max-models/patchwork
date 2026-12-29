"""The stencil_cg kernel: one step of conjugate gradients on the matrix-free nodal operator, C++ and NumPy.

A host-only kernel (no CUDA version). ``kernel(...)`` runs the C++ version, or the NumPy
version if there is no compiler.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
