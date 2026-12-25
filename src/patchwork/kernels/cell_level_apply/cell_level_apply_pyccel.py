"""Signature of the compact 2D cell operator product and smoothing kernel."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def cell_level_apply(
    cf: "S[:]",
    sx: "S[:]",
    sy: "S[:]",
    diag: "S[:]",
    inv: "S[:]",
    x: "S[:]",
    b: "S[:]",
    out: "S[:]",
    n: int,
    npatches: int,
    arithmetic: int,
    symmetric: int,
    mode: int,
    omega: float,
) -> None:
    """Apply the level operator: mode 0 Ax, 1 b-Ax, 2 smooth, 3 diagonal start."""
    raise RuntimeError("the compiled cell_level_apply kernel is unavailable")
