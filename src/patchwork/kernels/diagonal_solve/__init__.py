"""The diagonal_solve kernel: Pyccel and NumPy versions with the same arguments.

A host-only kernel (no CUDA version): `patchwork.solvers.backends.DiagonalSolver` runs
on NumPy arrays. ``kernel(...)`` runs the Pyccel version, or the NumPy version if
Pyccel is unavailable.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__)
