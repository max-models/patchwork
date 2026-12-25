"""Reference signature of ``fast_local_halo``; the C++ path is used when available."""


def fast_local_halo(
    ndim: int,
    levels: "int[:]",
    boxes: "int[:]",
    width: int,
    offsets: "int[:]",
    data: "float[:]",
) -> None:
    """Copy same-level halos between local patches in place."""
    raise NotImplementedError("the compiled fast_local_halo kernel is unavailable")
