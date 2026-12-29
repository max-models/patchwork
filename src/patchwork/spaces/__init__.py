"""The space layer: the lowest-order de Rham complex on a patch hierarchy.

`nodes` (H¹, Q1: `CompositeNodes`), `edges` (H(curl), Whitney edges:
`CompositeEdges`), `faces` (H(div), Raviart–Thomas faces: `CompositeFaces`)
and `cells` (L², Q0: `CompositeCells`), each numbering its
unknowns on the leaf cells with the constraints across coarse–fine edges,
`boundaries`, the conditions on the domain's faces and the bodies inside it, and
`cut_cells` (`CutCellGeometry`: cut-cell volume fractions, face apertures,
centroids and body-interface measures of an embedded body);
`projections` puts given fields on them (`interpolate`, the de Rham
interpolants, and `project`, the L² projection), `transfer` moves edge and
face values to and from the patch fields.
`polar` (`PolarSplines`) is a space of its own, not on a hierarchy: smooth splines of degree
2 or 3 on a disc-like domain with an axis; `polar_integrals` has its mass matrices and loads.
`field_lines` (`FieldLines`) holds fields on the poloidal planes of a torus and joins them along B.
The spaces build on `patchwork.mesh`; the solvers (`patchwork.solvers`) on them.
"""

from patchwork.spaces.boundaries import (
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    EmbeddedNeumann,
    Neumann,
)
from patchwork.spaces.cells import CompositeCells, cell_body
from patchwork.spaces.cut_cells import CutCellGeometry
from patchwork.spaces.edges import CompositeEdges
from patchwork.spaces.faces import CompositeFaces
from patchwork.spaces.field_lines import FieldLines
from patchwork.spaces.nodes import CompositeNodes
from patchwork.spaces.polar import PolarSplines
from patchwork.spaces.polar_integrals import PolarIntegrals
from patchwork.spaces.projections import interpolate, project

__all__ = [
    "CompositeCells",
    "CutCellGeometry",
    "CompositeEdges",
    "CompositeFaces",
    "CompositeNodes",
    "Dirichlet",
    "EmbeddedDirichlet",
    "EmbeddedFloating",
    "EmbeddedNeumann",
    "FieldLines",
    "Neumann",
    "PolarIntegrals",
    "PolarSplines",
    "cell_body",
    "interpolate",
    "project",
]
