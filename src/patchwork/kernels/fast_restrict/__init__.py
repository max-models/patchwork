"""Direct single-rank restriction onto the coarse points under finer patches.

The compiled kernel averages the fine values of the flat field in place, along the
patch pairs that ``fast_restrict_plan`` found for the mesh. Python falls back to the
scheduled ``mesh_schedules`` restriction rows.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
