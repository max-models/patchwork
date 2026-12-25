"""Signature of the nested-patch and uniform cell transfers."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def cell_transfer(
    first: "S[:]",
    second: "S[:]",
    n_fine: int,
    n_patches_fine: int,
    mode: int,
) -> None:
    """Transfer between levels (mode 0/1 drop-patch, 2/3 uniform)."""
    raise RuntimeError("the compiled cell_transfer kernel is unavailable")
