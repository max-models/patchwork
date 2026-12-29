"""The signature of the ``stencil_cg`` kernel, which has no Pyccel version."""

from typing import TypeVar

W = TypeVar("W", "float32", "float64")  # noqa: F821 -- Pyccel types


def stencil_cg(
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
    scale: float,
    z: "W[:]",
    direction: "float[:]",
    image: "float[:]",
    x: "float[:]",
    residual: "float[:]",
    sums: "float[:]",
) -> None:
    """One step of conjugate gradients on the finest system."""
    raise NotImplementedError("stencil_cg has C++, CUDA and NumPy versions only")
