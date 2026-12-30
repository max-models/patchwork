"""The dense_apply kernel: ``out = A x`` for a dense matrix, C++, NumPy and CUDA.

``kernel(...)`` runs the CUDA version on CuPy arrays (one block of 32 threads per row),
else the C++ version, or the NumPy version if there is no compiler. A CUDA graph can
record it, where CuPy refuses a cuBLAS product: `patchwork.solvers.device_cycle` applies
the inverse of the coarsest operator with it. The arrays are all 32- or all 64-bit floats.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

#: The threads of a row's block in the CUDA version.
BLOCK = 32


def _block_per_row(args: tuple) -> int:
    """One block per row of ``out``."""
    return BLOCK * int(args[-1].shape[0])


kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    compile_host=no_pyccel,
    block_size=BLOCK,
    n_threads_from=_block_per_row,
)
