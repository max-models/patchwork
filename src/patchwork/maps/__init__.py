"""Coordinate maps from logical to physical space, and their tables.

A map carries its logical box (`bounds`), periodic axes (`periodic`), kink lines
(`kinks`) and singular corners (`singular_corners`), and implements `physical`;
`jacobian` and `inverse` follow from it unless the map overrides them in closed
form. The maps here import nothing from the mesh or the solvers.
"""

from patchwork.maps.flux_surface_map import FluxSurfaceMap, FluxSurfaceTorus
from patchwork.maps.mapping import (
    MAPS,
    AnnulusMap,
    ColellaMap,
    CoordinateMap,
    CoreDiscMap,
    Extruded,
    IdentityMap,
    Shaped,
    SquareRingMap,
    TokamakMap,
    Torus,
    cell_measures,
    face_measures,
    map_of,
    quadrature,
    register_map,
    torus_jacobian,
)
from patchwork.maps.miller_map import MillerMap
from patchwork.maps.polar_map import PolarSplineMap
from patchwork.maps.table import TableMap

__all__ = [
    "AnnulusMap",
    "ColellaMap",
    "CoordinateMap",
    "CoreDiscMap",
    "Extruded",
    "FluxSurfaceMap",
    "FluxSurfaceTorus",
    "IdentityMap",
    "MAPS",
    "MillerMap",
    "PolarSplineMap",
    "Shaped",
    "SquareRingMap",
    "TableMap",
    "TokamakMap",
    "Torus",
    "cell_measures",
    "face_measures",
    "map_of",
    "quadrature",
    "register_map",
    "torus_jacobian",
]
