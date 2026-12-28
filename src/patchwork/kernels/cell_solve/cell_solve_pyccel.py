"""Signature of the compiled structured cell Krylov solver."""

from typing import TypeVar

F = TypeVar("F", "float32", "float64")
D = TypeVar("D", "float32", "float64")


def cell_solve(
    data: "F[:]",
    meta: "int[:]",
    outer_sx: "D[:]",
    outer_sy: "D[:]",
    outer_cf: "D[:]",
    outer_side: "D[:]",
    b: "D[:]",
    x: "D[:]",
    r: "D[:]",
    p: "D[:]",
    v: "D[:]",
    z: "D[:]",
    t: "D[:]",
    stats: "float[:]",
    m: int,
    n: int,
    npatches: int,
    nlevels: int,
    arithmetic: int,
    symmetric: int,
    max_iterations: int,
    rtol: float,
    omega: float,
    smoothing_steps: int,
    extra_smoothing: int,
    reaction: float,
    vol0: float,
    boundary_mask: int,
) -> None:
    """Solve the dense composite system in place into ``x`` and write ``stats``.

    ``stats`` holds the iterations, the relative residual, 1 if it is at most ``rtol``, and
    why the solve ended otherwise: 1 for a breakdown, 2 if a restart from the true residual
    did not halve it, 0 at ``max_iterations``.
    """
    raise RuntimeError("the compiled cell_solve kernel is unavailable")
