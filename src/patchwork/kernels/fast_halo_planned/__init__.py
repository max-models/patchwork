"""Fill the halos of a flat field along a plan of ``fast_halo_plan``."""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
