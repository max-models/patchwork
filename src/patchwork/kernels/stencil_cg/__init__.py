"""The stencil_cg kernel: one step of conjugate gradients on the matrix-free nodal operator, C++, NumPy and CUDA.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread block), else the C++ version,
or the NumPy version if there is no compiler.
"""

import cunumpy as xp

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel


def _one_block(args: tuple) -> int:
    """Launch one block: the kernel's phases meet at __syncthreads()."""
    return 1


kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    compile_host=no_pyccel,
    block_size=256,
    n_threads_from=_one_block,
    include_dirs=xp.kernels.source_roots("cunumpy", "patchwork"),
)
