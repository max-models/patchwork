"""Apply compact single-rank interpolation rows to a flat field.

The compiled version writes ``result[target[row]]`` from the eight coarse
corners of ``source`` at ``base[row]`` with the axis fractions of a compact
halo schedule. Python and NumPy paths fall back to the general halo schedule.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(__name__, compile_host=None)
