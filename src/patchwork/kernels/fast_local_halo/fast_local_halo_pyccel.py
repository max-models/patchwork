"""Reference signature of ``fast_local_halo``; the C++ path is used when available."""


def fast_local_halo(
    mode: int,
    ndim: int,
    data: "float[:]",
    levels: "int[:]",
    boxes: "int[:]",
    width: int,
    offsets: "int[:]",
    plan_dst: "int[:]",
    plan_src: "int[:]",
    plan_geom: "int[:]",
    counts: "int[:]",
) -> None:
    """Build the same-level local halo copy plan (mode 0) or apply it (mode 1)."""
    raise NotImplementedError("the compiled fast_local_halo kernel is unavailable")
