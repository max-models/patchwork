"""The stencil_nodes kernel: the lists of a level of the matrix-free nodal multigrid, C++ and NumPy.

A host-only kernel (no CUDA version). ``kernel(...)`` runs the C++ version, or the NumPy
version if there is no compiler.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
