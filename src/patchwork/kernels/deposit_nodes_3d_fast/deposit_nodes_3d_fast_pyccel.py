"""Signature of the compiled 3D cloud-in-cell deposit without the found patches."""


def deposit_nodes_3d_fast(
    points: "float[:,:]",
    charges: "float[:]",
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    leaf_map: "int[:,:,:]",
    cell_corners: "int[:,:]",
    cell_lower: "int[:,:]",
    cell_span: "float[:]",
    charge: "float[:]",
) -> None:
    """Add the charges of the points to the node field (C++ version)."""
    raise RuntimeError("the compiled C++ deposit_nodes_3d_fast kernel is unavailable")
