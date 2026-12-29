r"""Operators on a uniform box whose coefficients vary along one axis only, by Fourier modes.

The box is bounded by Dirichlet faces along one axis, the *line*, and periodic along the
others. The discrete Fourier transform of the periodic axes then takes the operator
``G^T diag(M c) G`` with a coefficient ``c`` that depends on the place along the line alone
apart into one small matrix per mode, on the nodes between the two faces. `LineModes` builds
these matrices, for the coefficient of every edge or the diagonal of every node averaged over
the periodic axes, and applies them.

The matrices are dense and the caller's to combine: sums, products and inverses of operators
are those of the matrices of every mode, also where the result is not sparse on the nodes (the
preconditioner ``(A + K (K + S)^-1 S)^-1`` of an implicit particle code). With a coefficient
that does vary along the periodic axes the averaged operator is a preconditioner.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.fft
import scope_profiler as sp
from methodcard import method

from patchwork._profiling import PROFILE_TAGS
from patchwork.spaces.edges import CompositeEdges
from patchwork.spaces.nodes import CompositeNodes


def _refusal(hierarchy: Any, line: int) -> str | None:
    """Why `LineModes` does not take the mesh, or ``None``."""
    ndim = len(hierarchy.periodic)
    if ndim < 2:
        return "a line has no axis to transform: LineModes needs 2D or 3D"
    if not 0 <= line < ndim:
        return f"line={line}: an axis from 0 to {ndim - 1}"
    if hierarchy.max_level > 0:
        return "LineModes needs a uniform mesh: one level, no patches"
    if getattr(hierarchy, "graded", False):
        return "LineModes needs a uniform mesh: no graded axis"
    if getattr(hierarchy, "mapped", False):
        return "LineModes needs a uniform mesh: no coordinate map"
    if getattr(hierarchy, "geometry", "cartesian") != "cartesian":
        return "LineModes needs Cartesian coordinates"
    if hierarchy.periodic[line]:
        return f"the line, axis {line}, must not be periodic"
    if not all(hierarchy.periodic[a] for a in range(ndim) if a != line):
        return f"every axis but the line, axis {line}, must be periodic"
    if int(hierarchy.level_shape(0)[line]) < 2:
        return "no unknown between the Dirichlet faces: the line needs two cells"
    return None


@method(
    equations={
        "operator": r"A = G^T\,\mathrm{diag}\big(M\,\bar c(x)\big)\,G",
        "mode": r"\hat A_{\mathbf k} = D_x^T \bar c_x D_x + \sum_{a \ne x}\frac{4}{h_a^2}\sin^2\!\Big(\frac{\pi k_a}{n_a}\Big)\,\bar c_a(x) \quad (\times\ V)",
        "average": r"\bar c_a(x) = \langle c_a \rangle \text{ over the periodic axes}",
    },
    assumptions=(
        "one uniform Cartesian level that fills its box, the lumped (finite-difference) scheme",
        "Dirichlet faces on both ends of the line, every other axis periodic",
        "exact where the coefficient depends on the place along the line alone, else the operator of its average",
        "a dense matrix per mode: memory and work grow as the square of the nodes along the line",
    ),
)
class LineModes:
    r"""The operators of a uniform box, Dirichlet along ``line`` and periodic else, by modes.

    ``nodes`` are the `CompositeNodes` of a one-level hierarchy and ``edges`` its
    `CompositeEdges` (built when not given). A set of matrices is an array ``(modes, n, n)``
    over the ``n`` nodes between the faces; combine them mode by mode (``+``, ``@``,
    ``np.linalg.inv``) and apply the result with `apply`::

        modes = LineModes(nodes)
        inverse = np.linalg.inv(modes.stiffness(c) + modes.diagonal(s))
        phi[modes.unknowns] = modes.apply(inverse, b[modes.unknowns])

    Vectors are on ``unknowns``, as those of a `NodalPoisson` without other bodies or faces.

    Attributes:
        nodes: The nodes.
        edges: The edges.
        line: The axis between the Dirichlet faces.
        unknowns: Node numbers of the unknowns, ascending.
        num_modes: The number of modes, those of the real FFT.
    """

    def __init__(
        self,
        nodes: CompositeNodes,
        edges: CompositeEdges | None = None,
        line: int = 0,
    ) -> None:
        """Lay out the unknowns and the modes; raises ``ValueError`` for another mesh."""
        hierarchy: Any = nodes.hierarchy
        reason = _refusal(hierarchy, line)
        cells = tuple(int(n) for n in hierarchy.level_shape(0))
        if reason is None and nodes.cell_patch.size != int(np.prod(cells)):
            reason = "LineModes needs a domain that fills its box"
        if reason is not None:
            raise ValueError(reason)
        self.nodes = nodes
        self.edges = CompositeEdges(nodes) if edges is None else edges
        self.line = line
        self._cells = cells
        self._spacing = tuple(float(h) for h in hierarchy.spacing(0))
        self._across = tuple(a for a in range(len(cells)) if a != line)
        lattice = np.asarray(nodes.lattice, dtype=np.int64)
        self._node_layer = lattice[:, line]
        self.unknowns = np.flatnonzero(
            (self._node_layer > 0) & (self._node_layer < cells[line])
        )
        # the unknowns on a box with the line first
        self._shape = (cells[line] - 1, *(cells[a] for a in self._across))
        inner = lattice[self.unknowns]
        self._place = np.ravel_multi_index(
            (inner[:, line] - 1, *(inner[:, a] for a in self._across)), self._shape
        )
        self._edge_axis = np.asarray(self.edges.direction)
        self._edge_layer = np.asarray(self.edges.lattice)[:, line]
        # the eigenvalues of the second difference (without 1 / h^2) of every periodic axis
        axes = []
        for number, axis in enumerate(self._across):
            n = cells[axis]
            last = number == len(self._across) - 1
            k = np.arange(n // 2 + 1 if last else n)
            axes.append(4.0 * np.sin(np.pi * k / n) ** 2)
        self._modes_shape = tuple(values.size for values in axes)
        self._eigenvalues = [
            values.ravel() for values in np.meshgrid(*axes, indexing="ij")
        ]
        self.num_modes = self._eigenvalues[0].size

    def _mean(self, values: np.ndarray, layer: np.ndarray, count: int) -> np.ndarray:
        """The mean of ``values`` on every layer along the line."""
        total = np.bincount(layer, values, minlength=count)
        return total / np.bincount(layer, minlength=count)

    def stiffness(self, coefficient: Any = 1.0) -> np.ndarray:
        """``G^T diag(M c) G`` on the unknowns, ``c`` averaged over the periodic axes.

        ``coefficient`` is one number or one per edge of ``edges``; ``M`` the lumped edge mass
        (the area of an edge's dual face over its length).
        """
        c = np.broadcast_to(
            np.asarray(coefficient, dtype=float), (self.edges.num_edges,)
        )
        n = self._cells[self.line]
        volume = float(np.prod(self._spacing))
        inner = np.arange(n - 1)
        out = np.zeros((self.num_modes, n - 1, n - 1))
        own = self._edge_axis == self.line
        along = self._mean(c[own], self._edge_layer[own], n)
        along = along * volume / self._spacing[self.line] ** 2
        out[:, inner, inner] = along[:-1] + along[1:]
        out[:, inner[:-1], inner[1:]] = out[:, inner[1:], inner[:-1]] = -along[1:-1]
        for axis, eigenvalue in zip(self._across, self._eigenvalues, strict=True):
            own = self._edge_axis == axis
            mean = self._mean(c[own], self._edge_layer[own], n + 1)[1:-1]
            out[:, inner, inner] += np.outer(
                eigenvalue, mean * volume / self._spacing[axis] ** 2
            )
        return out

    def diagonal(self, values: Any) -> np.ndarray:
        """``diag(values)`` on the unknowns, ``values`` (one number or per node) averaged.

        The matrix is the same for every mode: ``(1, n, n)``, to be broadcast.
        """
        v = np.broadcast_to(np.asarray(values, dtype=float), (self.nodes.num_nodes,))
        mean = self._mean(v, self._node_layer, self._cells[self.line] + 1)
        return np.diag(mean[1:-1])[None]

    @sp.profile("patchwork.line_modes", tags=PROFILE_TAGS)
    def apply(self, matrices: np.ndarray, values: np.ndarray) -> np.ndarray:
        """The operator of ``matrices``, one per mode, times ``values`` on the unknowns."""
        values = np.asarray(values)
        if np.iscomplexobj(values):
            raise TypeError("LineModes takes real values")
        if values.shape != self.unknowns.shape:
            raise ValueError(
                f"values on the {self.unknowns.size} unknowns, not {values.shape}"
            )
        layers = self._shape[0]
        box = np.empty(values.size)
        box[self._place] = values
        axes = tuple(range(1, len(self._shape)))
        modes = np.asarray(scipy.fft.rfftn(box.reshape(self._shape), axes=axes))
        # per mode, the real and the imaginary part as two right-hand sides
        parts = np.ascontiguousarray(modes.reshape(layers, -1).T).view(float)
        parts = np.matmul(matrices, parts.reshape(self.num_modes, layers, 2))
        modes = np.ascontiguousarray(parts).view(complex)[..., 0].T
        modes = modes.reshape(layers, *self._modes_shape)
        box = scipy.fft.irfftn(modes, s=self._shape[1:], axes=axes)
        return np.asarray(box).reshape(-1)[self._place]
