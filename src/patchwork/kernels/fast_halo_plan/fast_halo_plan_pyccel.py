"""Reference signature of ``fast_halo_plan``; the C++ path is used when available."""


def fast_halo_plan(
    size: int,
    copy_to: "int[:]",
    copy_from: "int[:]",
    target: "int[:]",
    slots: "int[:]",
    weights: "float[:]",
    columns: int,
    rectangles: "int32[:]",  # noqa: F821 -- a Pyccel type
    stencils: "int32[:]",  # noqa: F821 -- a Pyccel type
    offsets: "int32[:]",  # noqa: F821 -- a Pyccel type
    targets: "int32[:]",  # noqa: F821 -- a Pyccel type
    kinds: "int32[:]",  # noqa: F821 -- a Pyccel type
    table: "float[:]",
    counts: "int[:]",
) -> None:
    """Write the plan and its size; the C++ implementation is used."""
    raise NotImplementedError("the compiled fast_halo_plan kernel is unavailable")
