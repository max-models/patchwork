"""Reference signature of ``fast_fraction_apply``; the C++ path is used when available."""


def fast_fraction_apply(
    ndim: int,
    source: "float[:]",
    target: "int32[:]",  # noqa: F821 -- a Pyccel type
    slots: "int32[:]",  # noqa: F821 -- a Pyccel type
    fractions: "int32[:]",  # noqa: F821 -- a Pyccel type
    result: "float[:]",
) -> None:
    """Interpolate ``source[slots]`` at packed fractions into ``result[target]``."""
    raise NotImplementedError("the compiled fast_fraction_apply kernel is unavailable")
