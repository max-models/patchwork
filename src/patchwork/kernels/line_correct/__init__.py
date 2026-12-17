"""The line_correct kernel: Pyccel and NumPy versions with the same arguments.

A host-only kernel (no CUDA version), for `patchwork.solvers.block_fft.BlockFFT`.
``kernel(...)`` runs the Pyccel version, or the NumPy version if Pyccel is unavailable.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
