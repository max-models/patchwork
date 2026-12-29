"""Reference signature of ``fast_restrict``; the C++ path is used when available."""


def fast_restrict(
    ndim: int,
    ratios: "int[:,:]",
    nodal: "int[:]",
    pairs: "int[:]",
    groups: "int[:]",
    slabs: "int[:]",
    data: "float[:]",
    only_fine_level: int,
    components: int,
) -> None:
    """Restrict the flat ``data`` field in place; the C++ implementation is used."""
    raise NotImplementedError("the compiled fast_restrict kernel is unavailable")
