"""Signature of the compiled single-rank weighted restriction steps."""


def restrict_fill(
    data: "float[:]",
    places: "int[:]",
    samples: "int[:,:]",
    weights: "float[:,:]",
    offsets: "int[:]",
) -> None:
    """Write the weighted restrictions of each row into ``data``, step by step."""
    raise RuntimeError("the compiled C++ restrict_fill kernel is unavailable")
