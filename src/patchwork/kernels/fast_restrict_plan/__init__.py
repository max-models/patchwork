"""The patch pairs of the direct single-rank restriction, found once per mesh.

``fast_restrict`` applies the plan. Without a compiler `patchwork.mesh.halos` restricts with
the rows of ``mesh_schedules`` instead.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
