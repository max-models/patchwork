"""Reference signature of ``cells_touching``; the C++ path is used when available."""


def cells_touching(
    nodes: "bool[:]",
    corners: "int32[:,:]",  # noqa: F821 -- a Pyccel type
    touching: "bool[:]",
) -> None:
    """Set ``touching[cell]`` where one of the cell's ``corners`` is in the mask ``nodes``."""
    raise NotImplementedError("the compiled cells_touching kernel is unavailable")
