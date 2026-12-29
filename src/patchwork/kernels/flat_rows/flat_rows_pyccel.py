"""The signature of the ``flat_rows`` kernel, which has no Pyccel version."""


def flat_rows(
    result: "float[:]",
    source: "float[:]",
    copy_from: "int32[:]",
    copy_to: "int32[:]",
    target: "int32[:]",
    samples: "int32[:,:]",
    weights: "float[:,:]",
    components: int,
) -> None:
    """Copy points of ``result``, then write weighted sums of ``source`` into it."""
    raise NotImplementedError("flat_rows has C++, NumPy and CUDA versions only")
