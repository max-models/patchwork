"""The flat_rows kernel: copies and weighted rows of a flat field, C++, NumPy and CUDA.

The halo fill and the restriction of fields on the device run it, one thread per written
point; on the host they have kernels of their own (``fast_halo_apply``, ``fast_restrict``).
"""

from patchwork.kernels import KERNEL_PACKAGE, no_pyccel

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=no_pyccel)
