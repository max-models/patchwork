"""Reference signature of ``splice_rows``; the C++ path is used when available."""


def splice_rows(
    old_indptr: "int32[:]",  # noqa: F821 -- a Pyccel type
    old_indices: "int32[:]",  # noqa: F821 -- a Pyccel type
    old_data: "float[:]",
    fresh_indptr: "int32[:]",  # noqa: F821 -- a Pyccel type
    fresh_indices: "int32[:]",  # noqa: F821 -- a Pyccel type
    fresh_data: "float[:]",
    source: "int[:]",
    columns: "int[:]",
    indptr: "int32[:]",  # noqa: F821 -- a Pyccel type
    indices: "int32[:]",  # noqa: F821 -- a Pyccel type
    data: "float[:]",
) -> None:
    """Write row ``source[i]`` of the old matrix, or the next fresh row, as row ``i``."""
    raise NotImplementedError("the compiled splice_rows kernel is unavailable")
