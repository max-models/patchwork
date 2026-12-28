"""Reference signature of ``fast_halo_planned``; the C++ path is used when available."""


def fast_halo_planned(
    rectangles: "int32[:]",  # noqa: F821 -- a Pyccel type
    stencils: "int32[:]",  # noqa: F821 -- a Pyccel type
    offsets: "int32[:]",  # noqa: F821 -- a Pyccel type
    targets: "int32[:]",  # noqa: F821 -- a Pyccel type
    kinds: "int32[:]",  # noqa: F821 -- a Pyccel type
    table: "float[:]",
    columns: int,
    source: "float[:]",
    result: "float[:]",
) -> None:
    """Copy the rectangles and write the interpolated points into ``result``."""
    raise NotImplementedError("the compiled fast_halo_planned kernel is unavailable")
