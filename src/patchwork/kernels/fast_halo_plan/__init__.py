"""A shorter form of a halo schedule, made once and applied by ``fast_halo_planned``.

The copies become rectangles without the overwritten ones, the interpolation rows groups with
4-byte indices and a table of the different weights. `patchwork.mesh.halos` applies the schedule
as it is (``fast_halo_apply`` or NumPy) where there is no plan.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
