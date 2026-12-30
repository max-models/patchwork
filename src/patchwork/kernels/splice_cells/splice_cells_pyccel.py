"""Reference signature of ``splice_cells``; the C++ path is used when available."""


def splice_cells(
    old_lower: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    old_span: "int32[:]",  # noqa: F821 -- a Pyccel type
    old_patch: "int32[:]",  # noqa: F821 -- a Pyccel type
    old_corners: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    old_lattice: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    region: "int[:]",
    base_shape: "int[:]",
    scale: "int[:]",
    span_width: int,
    numbers: "int[:]",
    new_lower: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    new_span: "int32[:]",  # noqa: F821 -- a Pyccel type
    new_patch: "int32[:]",  # noqa: F821 -- a Pyccel type
    points: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    new_corners: "int[:,:]",
    lower: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    span: "int32[:]",  # noqa: F821 -- a Pyccel type
    patch: "int32[:]",  # noqa: F821 -- a Pyccel type
    corners: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    lattice: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    to_new: "int[:]",
    cells_old: "int[:]",
    cells_new: "int[:]",
    cells_came: "int[:]",
    counts: "int[:]",
) -> None:
    """Merge the old cells outside ``region`` with the new ones in it, and their nodes."""
    raise NotImplementedError("the compiled splice_cells kernel is unavailable")
