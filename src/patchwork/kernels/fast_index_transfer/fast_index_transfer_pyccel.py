"""Reference signature of ``fast_index_transfer``; the C++ path is used when available."""


def fast_index_transfer(
    mode: "int",
    data: "float[:]",
    indices: "int32[:]",  # noqa: F821 -- a Pyccel type
    buffer: "float[:]",
) -> None:
    """Pack ``data[indices]`` into ``buffer`` (mode 0) or scatter it (mode 1)."""
    raise NotImplementedError("the compiled fast_index_transfer kernel is unavailable")
