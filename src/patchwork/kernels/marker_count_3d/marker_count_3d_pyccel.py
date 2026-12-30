"""Reference signature of ``marker_count_3d``; the C++ path is used when available."""


def marker_count_3d(
    x: "float[:]",
    y: "float[:]",
    z: "float[:]",
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    dx: float,
    dy: float,
    dz: float,
    nx: int,
    ny: int,
    nz: int,
    counts: "float[:]",
) -> None:
    """Count the points ``(x, y, z)`` in each cell of the uniform grid ``(nx, ny, nz)``."""
    raise NotImplementedError("the compiled marker_count_3d kernel is unavailable")
