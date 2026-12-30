"""The map_points kernel: the physical points of a built-in 2D map, in C++, CUDA and NumPy.

``kernel(positions, values, parameters, kind, shaped)`` writes the points ``(2, N)`` of the
logical ``positions`` ``(2, N)``. ``kind`` is the place of the formula in `KINDS`. The first
four ``parameters`` are the shaping of `Shaped`, used if ``shaped`` is set; those of the
formula follow (``patchwork/maps/formulas.hpp`` lists them).
"""

from patchwork.kernels import KERNEL_PACKAGE

#: The formulas, in the order of ``Kind`` in ``formulas.hpp``.
KINDS = ("annulus", "colella", "core_disc", "square_ring", "miller", "polar_disc")

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[0].shape[1]),
)
