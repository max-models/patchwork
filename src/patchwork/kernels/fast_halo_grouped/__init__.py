"""Apply interpolation rows that share one coarse stencil to a flat field.

Rows whose eight (or four, in 2D) coarse corner indices are the same are
grouped, so each group loads its stencil once for all of its target points.
The Python/NumPy path falls back to the row-weighted interpolation.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
