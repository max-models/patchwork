"""The mesh layer: the patch hierarchy and what moves data between its patches.

`hierarchy` (`AMRHierarchy`, `Patch`, `IndexBox`: patches, fields, marker location
and migration), `halos` (halo exchange and restriction), `regrid` (tagging,
clustering, regridding), `accumulate` (deposit accumulation across patch edges),
`reflux` (flux registers), `grading` (the nodes of graded axes), `line` (`Line`, a 1D
mesh of sorted nodes), `embedded` (`EmbeddedBody` and the cut-cell box measures),
`output` (HDF5 files and xarray datasets) and `plotting`. It knows nothing of the spaces
(`patchwork.spaces`) or the solvers (`patchwork.solvers`) built on it.
"""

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
