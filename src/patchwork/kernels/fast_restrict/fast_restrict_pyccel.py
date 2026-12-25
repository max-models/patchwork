"""Reference signature of ``fast_restrict``; the C++ path is used when available."""


def fast_restrict(
    ndim: int,
    levels: "int[:]",
    boxes: "int[:]",
    ratio: int,
    base_shape: "int[:]",
    nodal: "int[:]",
    width: int,
    offsets: "int[:]",
    data: "float[:]",
    only_fine_level: int,
) -> None:
    """Restrict the flat ``data`` field in place; the C++ implementation is used."""
    raise NotImplementedError("the compiled fast_restrict kernel is unavailable")
