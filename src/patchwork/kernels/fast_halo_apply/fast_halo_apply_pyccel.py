"""Reference signature of ``fast_halo_apply``; the C++ path is used when available."""


def fast_halo_apply(
    ndim: int,
    source: "float[:]",
    target: "int[:]",
    base: "int[:]",
    fractions: "float[:]",
    strides: "int[:]",
    copy_to: "int[:]",
    copy_from: "int[:]",
    copy_count: int,
    result: "float[:]",
) -> None:
    """Fill the compact interpolation targets of ``result`` from ``source``."""
    raise NotImplementedError("the compiled fast_halo_apply kernel is unavailable")
