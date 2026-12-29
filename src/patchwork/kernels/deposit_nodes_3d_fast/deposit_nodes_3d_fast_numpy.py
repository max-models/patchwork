"""The NumPy version of the ``deposit_nodes_3d_fast`` kernel (see ``deposit_nodes_3d_fast_pyccel.py``)."""

from patchwork.kernels.deposit_nodes_1d.deposit_nodes_1d_numpy import (
    deposit_nodes_fast_any,
)


def deposit_nodes_3d_fast(
    points,
    charges,
    origin,
    spacing,
    cells,
    periodic,
    leaf_map,
    cell_corners,
    cell_lower,
    cell_span,
    charge,
) -> None:
    """Add the charges of the points to the 3D node field ``charge``.

    ``cell_span`` holds the inverse spans of the leaf cells, as in the C++ kernel.
    """
    deposit_nodes_fast_any(
        points,
        charges,
        origin,
        spacing,
        cells,
        periodic,
        leaf_map,
        cell_corners,
        cell_lower,
        cell_span,
        charge,
    )
