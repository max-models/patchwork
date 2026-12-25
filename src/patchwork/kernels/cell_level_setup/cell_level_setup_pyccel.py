"""Signature of the compact 2D cell-level operator assembly."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def cell_level_setup(
    coeff: "S[:]",
    sx: "S[:]",
    sy: "S[:]",
    diag: "S[:]",
    inv: "S[:]",
    n: int,
    npatches: int,
    vol0: float,
    reaction: float,
    arithmetic: int,
    symmetric: int,
    boundary_mask: int,
    compute_inv: int,
) -> None:
    """Assemble face coefficients and diagonals of a nested central patch level."""
    raise RuntimeError("the compiled cell_level_setup kernel is unavailable")
