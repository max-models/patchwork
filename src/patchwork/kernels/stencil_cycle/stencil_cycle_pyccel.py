"""The signature of the ``stencil_cycle`` kernel, which has no Pyccel version."""

from typing import TypeVar

W = TypeVar("W", "float32", "float64")  # noqa: F821 -- Pyccel types


def stencil_cycle(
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
    up: int,
    steps: int,
    lower: float,
    upper: float,
    xs: "W[:]",
    bs: "W[:]",
    step: "W[:]",
    rest: "W[:]",
) -> None:
    """The way down or up of a V-cycle with Chebyshev smoothing."""
    raise NotImplementedError("stencil_cycle has C++, CUDA and NumPy versions only")
