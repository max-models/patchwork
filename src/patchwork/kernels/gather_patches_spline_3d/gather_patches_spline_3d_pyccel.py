"""The spline gather from the blocks of many 3D patches (C++ and NumPy)."""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")


def gather_patches_spline_3d(
    points: "S[:,:]",  # noqa: F821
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
    result: "float[:]",
    status: "int[:]",
) -> None:
    """Signature of the compiled spline gather kernel."""
    raise RuntimeError(
        "the compiled C++ gather_patches_spline_3d kernel is unavailable"
    )
