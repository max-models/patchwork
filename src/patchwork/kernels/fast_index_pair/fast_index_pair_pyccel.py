"""Reference signature of ``fast_index_pair``; the C++ path is used when available."""


def fast_index_pair(
    source: "float[:]",
    from_index: "int32[:]",  # noqa: F821 -- a Pyccel type
    target: "float[:]",
    to_index: "int32[:]",  # noqa: F821 -- a Pyccel type
) -> None:
    """Copy ``source[from_index[k]]`` into ``target[to_index[k]]`` for every k."""
    raise NotImplementedError("the compiled fast_index_pair kernel is unavailable")
