"""Signature of the compiled single-rank halo copy and weighted interpolation."""


def halo_fill(
    data: "float[:]",
    source: "float[:]",
    from_index: "int[:]",
    to_index: "int[:]",
    target: "int[:]",
    stencil: "int[:,:]",
    weights: "float[:,:]",
) -> None:
    """Copy same-level halo values, then interpolate from ``source`` into ``data``."""
    raise RuntimeError("the compiled C++ halo_fill kernel is unavailable")
