"""Signature of the dense diffusion field builder for nested central patches."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def cell_hierarchy_coeff(
    diffusion: "S[:]",
    coeff: "S[:]",
    n: int,
    npatches: int,
    offsets: "int[:]",
) -> None:
    """Build the dense diffusion field of every physical patch."""
    raise RuntimeError("the compiled cell_hierarchy_coeff kernel is unavailable")
