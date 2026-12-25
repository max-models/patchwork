"""Reference signature of ``uniform_row_sum``; the C++ path is used when available."""


def uniform_row_sum(
    source: "float[:]",
    samples: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    result: "float[:]",
) -> None:
    """Write the mean of ``source[samples[row, :]]`` to ``result[row]``."""
    raise NotImplementedError("the compiled uniform_row_sum kernel is unavailable")
