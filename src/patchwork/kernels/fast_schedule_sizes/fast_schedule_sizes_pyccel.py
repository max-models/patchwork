"""Reference signature of ``fast_schedule_sizes``; the C++ path is used when available."""


def fast_schedule_sizes(
    ndim: int,
    levels: "int[:]",
    boxes: "int[:]",
    ratios: "int[:,:]",
    nodal: "int[:]",
    width: int,
    source_width: int,
    single_rank: int,
    out: "int[:]",
) -> None:
    """Write capacities, compact flag and base strides into ``out``."""
    raise NotImplementedError("the compiled fast_schedule_sizes kernel is unavailable")
