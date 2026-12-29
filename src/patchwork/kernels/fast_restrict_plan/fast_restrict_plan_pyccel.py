"""Reference signature of ``fast_restrict_plan``; the C++ path is used when available."""


def fast_restrict_plan(
    ndim: int,
    levels: "int[:]",
    boxes: "int[:]",
    ratios: "int[:,:]",
    base_shape: "int[:]",
    nodal: "int[:]",
    width: int,
    offsets: "int[:]",
    pairs: "int[:]",
    groups: "int[:]",
    slabs: "int[:]",
    counts: "int[:]",
) -> None:
    """Write the plan and its size; the C++ implementation is used."""
    raise NotImplementedError("the compiled fast_restrict_plan kernel is unavailable")
