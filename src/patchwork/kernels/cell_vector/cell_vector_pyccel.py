"""Signature of the fused dense vector combinations of the cell Krylov solver."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def cell_vector(
    a: "S[:]",
    b: "S[:]",
    c: "S[:]",
    out: "S[:]",
    alpha: float,
    beta: float,
    gamma: float,
    n: int,
    mode: int,
) -> None:
    """Fused vector combinations (mode 0: a + alpha*b + beta*c, 1: a + alpha*b)."""
    raise RuntimeError("the compiled cell_vector kernel is unavailable")
