"""The csr_cg_step kernel: one step of preconditioned conjugate gradients, C++, NumPy and CUDA.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread block), else the C++
version, or the NumPy version if there is no compiler.
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

#: The most stored entries of the CSR operator for which the one-block CUDA kernel beats
#: CuPy's vector operations in the device CG step (measured on an RTX PRO 4000: up to
#: about 10^5 entries it is 1.3-1.6x faster, above it one SM is the limit).
MOST_ENTRIES = 100_000


def _one_block(args: tuple) -> int:
    """Launch one block: the kernel's phases meet at __syncthreads()."""
    return 1


kernel = KERNEL_PACKAGE.from_folder(
    __name__, compile_host=no_pyccel, block_size=1024, n_threads_from=_one_block
)
