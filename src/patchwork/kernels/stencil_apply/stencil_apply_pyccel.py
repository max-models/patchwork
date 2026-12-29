"""The signature of the ``stencil_apply`` kernel, which has no Pyccel version."""


def stencil_apply(
    levels: "int[:,:]",
    patches: "int[:,:]",
    coefs: "float[:,:]",
    systems: "int[:,:]",
    segments: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    nodes: "int32[:]",  # noqa: F821 -- a Pyccel type
    counts: "int32[:]",  # noqa: F821 -- a Pyccel type
    link_nodes: "int32[:]",  # noqa: F821 -- a Pyccel type
    link_starts: "int32[:]",  # noqa: F821 -- a Pyccel type
    link_sources: "int32[:]",  # noqa: F821 -- a Pyccel type
    zeros: "int32[:]",  # noqa: F821 -- a Pyccel type
    transfers: "int[:,:]",
    inverse: "float[:]",
    reaction: "float[:]",
    threads: int,
    system: int,
    what: int,
    x: "float[:]",
    out: "float[:]",
) -> None:
    """A part of the operator of one system, in double precision."""
    raise NotImplementedError("stencil_apply has C++, CUDA and NumPy versions only")
