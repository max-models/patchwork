"""Reference signature of ``marker_count_2d``; the C++ path is used when available."""


def marker_count_2d(
    x: "float[:]",
    y: "float[:]",
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    dx: float,
    dy: float,
    nx: int,
    ny: int,
    counts: "float[:]",
) -> None:
    """Count the points ``(x, y)`` in each cell of the uniform grid ``(nx, ny)``."""
    raise NotImplementedError("the compiled marker_count_2d kernel is unavailable")
