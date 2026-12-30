"""The spline scatter into the blocks of many 2D patches (C++ and NumPy)."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def scatter_patches_spline_2d(
    points: "S[:,:]",  # noqa: F821
    values: "S[:]",  # noqa: F821
    origin: "float[:]",
    spacing: "float[:]",
    cells: "int[:]",
    periodic: "int[:]",
    map_shift: int,
    patch_map: "int32[:]",
    patch_base: "int[:]",
    patch_strides: "int[:,:]",
    patch_shift: "int32[:]",
    patch_inv_span: "float[:]",
    patch_first: "int[:,:]",
    patch_count: "int[:,:]",
    degree: int,
    field: "float[:]",
    status: "int[:]",
) -> None:
    """Signature of the compiled spline scatter kernel."""
    raise RuntimeError(
        "the compiled C++ scatter_patches_spline_2d kernel is unavailable"
    )
