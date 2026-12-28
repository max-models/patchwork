"""Signature of the nested-patch and uniform cell transfers."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def cell_transfer(
    first: "S[:]",
    second: "S[:]",
    n_fine: int,
    n_patches_fine: int,
    mode: int,
    boundary_mask: int,
) -> None:
    """Transfer between levels (mode 0/1 drop-patch, 2/3 uniform; 4/5 add as 0/2).

    ``boundary_mask`` has the bits of the sides with a fixed value (1, 2, 4, 8 for x_lower,
    x_upper, y_lower, y_upper); only the uniform transfers use it.
    """
    raise RuntimeError("the compiled cell_transfer kernel is unavailable")
