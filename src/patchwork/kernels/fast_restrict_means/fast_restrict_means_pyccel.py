"""Reference signature of ``fast_restrict_means``; the C++ path is used when available."""


def fast_restrict_means(
    ndim: int,
    levels: "int[:]",
    boxes: "int[:]",
    ratios: "int[:,:]",
    fine_level: int,
    width: int,
    offsets: "int[:]",
    data: "float[:]",
    means: "float[:]",
    components: int,
) -> None:
    """Average local fine patches of ``fine_level`` into coarse cells or ``means``."""
    raise NotImplementedError("the compiled fast_restrict_means kernel is unavailable")
