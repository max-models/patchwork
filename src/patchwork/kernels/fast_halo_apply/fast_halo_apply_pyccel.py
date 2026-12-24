"""Reference signature of ``fast_halo_apply``; the C++ path is used when available."""


def fast_halo_apply(
    ndim: int,
    source: "float[:]",
    target: "int[:]",
    base: "int[:]",
    fractions: "float[:]",
    strides: "int[:]",
    slots: "int[:]",
    weights: "float[:]",
    columns: int,
    copy_to: "int[:]",
    copy_from: "int[:]",
    copy_count: int,
    compact: int,
    scratch: "float[:]",
    result: "float[:]",
) -> None:
    """Copy the same-level halo rows and fill the interpolated targets."""
    raise NotImplementedError("the compiled fast_halo_apply kernel is unavailable")
