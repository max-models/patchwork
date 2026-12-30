"""The map_table_correct kernel: one Newton step with the exact map, and whom to trust.

The table inverts a map to 1e-8 to 1e-11. ``kernel(...)`` takes the exact physical points
``mapped`` of its ``logical`` ones, moves them by ``DF^-1 (mapped - points)`` with the
Jacobian of the table, and sets ``again`` for the points that the inverse of the map itself
has to take: those that moved by more than ``largest_step``, on a cell face, at a kink or a
degenerate corner, or outside the box. ``kinks`` has ``kinks_x`` lines of the first axis, then
``kinks_y`` of the second. The margins are in widths of the box.
"""

from patchwork.kernels import KERNEL_PACKAGE

kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    n_threads_from=lambda args: int(args[1].shape[1]),
)
