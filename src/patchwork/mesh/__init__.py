"""The mesh layer: the patch hierarchy and what moves data between its patches.

`hierarchy` (`AMRHierarchy`, `Patch`, `IndexBox`: patches, fields, marker location
and migration), `halos` (halo exchange and restriction), `regrid` (tagging,
clustering, regridding), `accumulate` (deposit accumulation across patch edges),
`reflux` (flux registers), `grading` (the nodes of graded axes), `line` (`Line`, a 1D
mesh of sorted nodes), `embedded` (`EmbeddedBody` and the cut-cell box measures),
`output` (HDF5 files and xarray datasets) and `plotting`. It knows nothing of the spaces
(`patchwork.spaces`) or the solvers (`patchwork.solvers`) built on it.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from patchwork.mesh.embedded import (
        EmbeddedBody,
        box_surface_measures,
        box_surface_quadrature,
        embedded_body,
        from_simgeometry,
        implicit_body,
        measure_boxes,
        membership_body,
    )
    from patchwork.mesh.flux_surface_map import FluxSurfaceMap
    from patchwork.mesh.grading import graded_nodes
    from patchwork.mesh.hierarchy import AMRHierarchy, IndexBox, Patch
    from patchwork.mesh.line import Line
    from patchwork.mesh.mapping import (
        AnnulusMap,
        ColellaMap,
        CoordinateMap,
        CoreDiscMap,
        IdentityMap,
        SquareRingMap,
        TokamakMap,
    )
    from patchwork.mesh.plotting import plot_patches
    from patchwork.mesh.reflux import FluxRegister
    from patchwork.mesh.regrid import (
        box_costs,
        cluster,
        curve_ranks,
        function_tags,
        gradient_tags,
        knapsack_ranks,
        marker_counts,
        marker_tags,
        quadtree_boxes,
    )

#: The module of each public name, imported when the name is first read.
_MODULES = {
    "AMRHierarchy": "patchwork.mesh.hierarchy",
    "AnnulusMap": "patchwork.mesh.mapping",
    "ColellaMap": "patchwork.mesh.mapping",
    "CoordinateMap": "patchwork.mesh.mapping",
    "CoreDiscMap": "patchwork.mesh.mapping",
    "EmbeddedBody": "patchwork.mesh.embedded",
    "FluxRegister": "patchwork.mesh.reflux",
    "FluxSurfaceMap": "patchwork.mesh.flux_surface_map",
    "IdentityMap": "patchwork.mesh.mapping",
    "IndexBox": "patchwork.mesh.hierarchy",
    "Line": "patchwork.mesh.line",
    "Patch": "patchwork.mesh.hierarchy",
    "SquareRingMap": "patchwork.mesh.mapping",
    "TokamakMap": "patchwork.mesh.mapping",
    "box_costs": "patchwork.mesh.regrid",
    "box_surface_measures": "patchwork.mesh.embedded",
    "box_surface_quadrature": "patchwork.mesh.embedded",
    "cluster": "patchwork.mesh.regrid",
    "curve_ranks": "patchwork.mesh.regrid",
    "embedded_body": "patchwork.mesh.embedded",
    "from_simgeometry": "patchwork.mesh.embedded",
    "function_tags": "patchwork.mesh.regrid",
    "graded_nodes": "patchwork.mesh.grading",
    "gradient_tags": "patchwork.mesh.regrid",
    "implicit_body": "patchwork.mesh.embedded",
    "knapsack_ranks": "patchwork.mesh.regrid",
    "marker_counts": "patchwork.mesh.regrid",
    "marker_tags": "patchwork.mesh.regrid",
    "measure_boxes": "patchwork.mesh.embedded",
    "membership_body": "patchwork.mesh.embedded",
    "plot_patches": "patchwork.mesh.plotting",
    "quadtree_boxes": "patchwork.mesh.regrid",
}

__all__ = [
    "AMRHierarchy",
    "AnnulusMap",
    "EmbeddedBody",
    "box_surface_measures",
    "box_surface_quadrature",
    "embedded_body",
    "from_simgeometry",
    "implicit_body",
    "measure_boxes",
    "membership_body",
    "ColellaMap",
    "CoreDiscMap",
    "CoordinateMap",
    "FluxRegister",
    "FluxSurfaceMap",
    "IdentityMap",
    "IndexBox",
    "Line",
    "Patch",
    "SquareRingMap",
    "TokamakMap",
    "box_costs",
    "cluster",
    "curve_ranks",
    "function_tags",
    "graded_nodes",
    "gradient_tags",
    "knapsack_ranks",
    "marker_counts",
    "marker_tags",
    "plot_patches",
    "quadtree_boxes",
]


def __getattr__(name: str) -> Any:
    """Import a public name on first use, so that importing the package stays fast."""
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})
