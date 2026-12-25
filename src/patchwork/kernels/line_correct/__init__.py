"""The line_correct kernel: C++, Pyccel and NumPy versions with the same arguments.

A host-only kernel (no CUDA version), for `patchwork.solvers.block_fft.BlockFFT`.
``kernel(...)`` runs the C++ version, the Pyccel version, or the NumPy version if the
compiler is unavailable.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
