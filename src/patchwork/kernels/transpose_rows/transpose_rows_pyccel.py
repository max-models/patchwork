"""Reference signature of ``transpose_rows``; the C++ path is used when available."""


def transpose_rows(
    indptr: "int32[:]",  # noqa: F821 -- a Pyccel type
    indices: "int32[:]",  # noqa: F821 -- a Pyccel type
    data: "float[:]",
    place: "int[:]",
    out_indptr: "int32[:]",  # noqa: F821 -- a Pyccel type
    out_indices: "int32[:]",  # noqa: F821 -- a Pyccel type
    out_data: "float[:]",
) -> None:
    """Write the columns ``c`` with ``place[c] >= 0`` as the rows ``place[c]``."""
    raise NotImplementedError("the compiled transpose_rows kernel is unavailable")
