"""Signature of the compiled 2D cell transfer kernel (the C++ version is used)."""


def transfer_cells_2d(
    old_data: "float[:]",
    new_data: "float[:]",
    old_boxes: "int[:,:]",
    old_levels: "int[:]",
    old_offsets: "int[:]",
    old_hx: int,
    old_hy: int,
    new_boxes: "int[:,:]",
    new_levels: "int[:]",
    new_offsets: "int[:]",
    new_hx: int,
    new_hy: int,
    base_x: int,
    base_y: int,
    ratios: "int[:,:]",
) -> None:
    """Move the field; see ``transfer_cells_2d_cpp.cpp``."""
    raise RuntimeError("the compiled C++ transfer_cells_2d kernel is unavailable")
