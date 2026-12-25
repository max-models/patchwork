"""Fast halo/restriction schedule geometry for whole non-periodic hierarchies.

The compiled version writes flat-array indices directly for the common case where
every patch is on one rank and the domain is a single whole box; Python and
NumPy fall back to the general ``mesh_schedules`` kernel and `patchwork.mesh.halos`.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
