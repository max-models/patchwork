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

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

#: The module of each public name, imported when the name is first read.
_MODULES = {
    "CompositeCells": "patchwork.spaces.cells",
    "CompositeEdges": "patchwork.spaces.edges",
    "CompositeFaces": "patchwork.spaces.faces",
    "CompositeNodes": "patchwork.spaces.nodes",
    "CutCellGeometry": "patchwork.spaces.cut_cells",
    "Dirichlet": "patchwork.spaces.boundaries",
    "EmbeddedDirichlet": "patchwork.spaces.boundaries",
    "EmbeddedFloating": "patchwork.spaces.boundaries",
    "EmbeddedNeumann": "patchwork.spaces.boundaries",
    "FieldLines": "patchwork.spaces.field_lines",
    "Neumann": "patchwork.spaces.boundaries",
    "PolarIntegrals": "patchwork.spaces.polar_integrals",
    "PolarSplines": "patchwork.spaces.polar",
    "cell_body": "patchwork.spaces.cells",
    "interpolate": "patchwork.spaces.projections",
    "project": "patchwork.spaces.projections",
}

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


def __getattr__(name: str) -> Any:
    """Import a public name on first use, so that importing the package stays fast."""
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})
