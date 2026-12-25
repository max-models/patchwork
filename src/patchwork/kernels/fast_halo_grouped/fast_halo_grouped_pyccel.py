"""Reference signature of ``fast_halo_grouped``; the C++ path is used when available."""


def fast_halo_grouped(
    ndim: int,
    source: "float[:]",
    group_slots: "int32[:]",  # noqa: F821 -- a Pyccel type
    group_offsets: "int32[:]",  # noqa: F821 -- a Pyccel type
    member_target: "int32[:]",  # noqa: F821 -- a Pyccel type
    member_mask: "int32[:]",  # noqa: F821 -- a Pyccel type
    result: "float[:]",
) -> None:
    """Write grouped quarter-fraction interpolation targets into ``result``."""
    raise NotImplementedError("the compiled fast_halo_grouped kernel is unavailable")
