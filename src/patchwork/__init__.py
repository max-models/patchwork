"""Patchwork: block-structured adaptive meshes backed by mpiarray.

Three layers: `patchwork.mesh` (the hierarchy, halos, regridding, refluxing),
`patchwork.spaces` (the lowest-order de Rham complex on it: nodes, edges, faces, cells)
and `patchwork.solvers` (operators on the spaces and their backends). The
public names of all three are also exported here.
"""

import scope_profiler as sp

from patchwork._profiling import PROFILE_TAGS
from patchwork.mesh import (
    AMRHierarchy,
    AnnulusMap,
    CoordinateMap,
    FluxRegister,
    IdentityMap,
    IndexBox,
    Patch,
    box_costs,
    cluster,
    curve_ranks,
    function_tags,
    graded_nodes,
    gradient_tags,
    knapsack_ranks,
    marker_counts,
    marker_tags,
    plot_patches,
    quadtree_boxes,
)
from patchwork.solvers import (
    AMGBackend,
    AMGSolver,
    AutoBackend,
    Backend,
    BlockMultigrid,
    BlockMultigridBackend,
    BlockPoisson,
    CellOperator,
    CompositeMultigrid,
    CurlCurl,
    FFTBackend,
    LinearSystem,
    LUBackend,
    MultigridBackend,
    NodalPoisson,
    PetscBackend,
    PetscSystem,
    solve_nodal_poisson,
    solve_poisson,
)
from patchwork.spaces import (
    CompositeCells,
    CompositeEdges,
    CompositeFaces,
    CompositeNodes,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    EmbeddedNeumann,
    Neumann,
    cell_body,
    interpolate,
    project,
)

# patchwork's profiling regions are off unless an application enables the tag
sp.register_opt_in_tag(*PROFILE_TAGS)

__version__ = "0.2.0"

__all__ = [
    "AMRHierarchy",
    "AMGBackend",
    "AMGSolver",
    "AnnulusMap",
    "AutoBackend",
    "Backend",
    "BlockMultigrid",
    "BlockMultigridBackend",
    "BlockPoisson",
    "CellOperator",
    "CompositeMultigrid",
    "CoordinateMap",
    "CurlCurl",
    "CompositeCells",
    "CompositeEdges",
    "CompositeFaces",
    "CompositeNodes",
    "Dirichlet",
    "EmbeddedDirichlet",
    "EmbeddedFloating",
    "EmbeddedNeumann",
    "FFTBackend",
    "FluxRegister",
    "IdentityMap",
    "IndexBox",
    "LUBackend",
    "LinearSystem",
    "MultigridBackend",
    "Neumann",
    "NodalPoisson",
    "Patch",
    "PetscBackend",
    "PetscSystem",
    "__version__",
    "cell_body",
    "box_costs",
    "cluster",
    "curve_ranks",
    "function_tags",
    "graded_nodes",
    "gradient_tags",
    "interpolate",
    "knapsack_ranks",
    "marker_counts",
    "marker_tags",
    "plot_patches",
    "project",
    "quadtree_boxes",
    "solve_nodal_poisson",
    "solve_poisson",
]
