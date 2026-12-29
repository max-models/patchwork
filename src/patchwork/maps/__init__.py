"""Coordinate maps from logical to physical space, and their tables.

A map carries its logical box (`bounds`), periodic axes (`periodic`), kink lines
(`kinks`) and singular corners (`singular_corners`), and implements `physical`;
`jacobian` and `inverse` follow from it unless the map overrides them in closed
form. The maps here import nothing from the mesh or the solvers.
"""

from patchwork.maps.flux_surface_map import FluxSurfaceMap
from patchwork.maps.mapping import (
    MAPS,
    AnnulusMap,
    ColellaMap,
    CoordinateMap,
    CoreDiscMap,
    IdentityMap,
    SquareRingMap,
    TokamakMap,
    cell_measures,
    face_measures,
    map_of,
    quadrature,
    register_map,
    torus_jacobian,
)
from patchwork.maps.polar_map import PolarSplineMap
from patchwork.maps.table import TableMap

__all__ = [
    "AnnulusMap",
    "ColellaMap",
    "CoordinateMap",
    "CoreDiscMap",
    "FluxSurfaceMap",
    "IdentityMap",
    "MAPS",
    "PolarSplineMap",
    "SquareRingMap",
    "TableMap",
    "TokamakMap",
    "cell_measures",
    "face_measures",
    "map_of",
    "quadrature",
    "register_map",
    "torus_jacobian",
]
