"""The signature of the ``stencil_nodes`` kernel, which has no Pyccel version."""


def stencil_nodes(
    real: "int[:]",
    cells: "int[:]",
    periodic: "int[:]",
    dirichlet: "int[:]",
    boxes: "int[:,:]",
    offsets: "int[:]",
    domain: "int[:,:]",
    finer: "int[:,:]",
    coarse: "int[:,:]",
    coarse_offsets: "int[:]",
    ranges: "int[:,:]",
    segments: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    nodes: "int32[:]",  # noqa: F821 -- a Pyccel type
    counts: "int32[:]",  # noqa: F821 -- a Pyccel type
    link_nodes: "int32[:]",  # noqa: F821 -- a Pyccel type
    link_starts: "int32[:]",  # noqa: F821 -- a Pyccel type
    link_sources: "int32[:]",  # noqa: F821 -- a Pyccel type
    zeros: "int32[:]",  # noqa: F821 -- a Pyccel type
    transfers: "int[:,:]",
    sizes: "int[:]",
) -> None:
    """The runs, irregular nodes, links and transfers of the patches of one level."""
    raise NotImplementedError("stencil_nodes has C++ and NumPy versions only")
