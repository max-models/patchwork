"""A magnetic field on the faces of a grid, free of divergence, from its vector potential.

`FaceField.from_vector_potential` integrates the vector potential along the edges of a
grid; the circulation around a face is the flux through it (Stokes). Every edge is shared
by the faces around it and enters the net flux out of a cell twice, with opposite signs,
so the discrete divergence is zero to round-off, whatever the grid and the error of the
integrals. A field tabulated on the nodes and interpolated has no such property.

The grid is one array of sorted nodes per axis, uniform or graded, bounded or periodic::

    from patchwork import FaceField

    field = FaceField.from_vector_potential(magnets.vector_potential, (x, y, z))
    field.values       # num_nodes + (3,): the mean of B_a over each face normal to a
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method

from patchwork.fields import _method_checks
from patchwork.fields._types import Array
from patchwork.fields.line import LineGrid

__all__ = ["FaceField", "VectorPotential"]

VectorPotential = Callable[[Array], Array]

#: How far the field may differ between the two sides of a periodic seam, relative to
#: ``max|A| (1 / h_b + 1 / h_c)`` of a face: the round-off of a potential evaluated one period further.
_SEAM = 1e-12


def _along(widths: Array, axis: int, ndim: int) -> Array:
    """``widths`` of the cells of ``axis``, shaped to broadcast over the grid."""
    return widths.reshape([-1 if d == axis else 1 for d in range(ndim)])


def _lines(
    axes: Sequence[Array], periods: Sequence[float | None] | None
) -> tuple[LineGrid, ...]:
    """The axes of a 2D or 3D grid as lines, all on the GPU if one of them is."""
    axes = tuple(axes)
    if len(axes) not in (2, 3):
        raise ValueError(f"faces are for 2 or 3 dimensions, got {len(axes)} axes")
    periods = (None,) * len(axes) if periods is None else tuple(periods)
    if len(periods) != len(axes):
        raise ValueError(f"{len(periods)} periods for {len(axes)} axes")
    lib = xp.get_array_module(*axes)
    lines = []
    for axis, (nodes, period) in enumerate(zip(axes, periods, strict=True)):
        try:
            lines.append(LineGrid.from_nodes(lib.asarray(nodes), period))
        except ValueError as error:
            raise ValueError(f"axis {axis}: {error}") from error
    return tuple(lines)


def _edge_means(
    vector_potential: VectorPotential,
    points: Sequence[Array],
    direction: int,
    quadrature_points: int,
) -> tuple[Array, float]:
    """The mean of A_``direction`` over every edge along ``direction``, and max|A|.

    ``points`` are the cell boundaries of every axis. On a 2D grid the edges along the
    third axis are the nodes, where A does not change along them. The largest absolute
    value is that of all components at the points of the quadrature: the means may cancel.
    """
    lib = xp.get_array_module(points[0])
    if direction < len(points):
        nodes, weights = np.polynomial.legendre.leggauss(quadrature_points)
        fractions, weights = 0.5 * (nodes + 1.0), 0.5 * weights
        start, widths = points[direction][:-1], lib.diff(points[direction])
    else:
        fractions, weights, start, widths = [0.0], [1.0], None, None
    mean: Any = 0.0
    largest = 0.0
    for fraction, weight in zip(fractions, weights, strict=True):
        places = list(points)
        if start is not None:
            assert start is not None
            assert widths is not None
            places[direction] = start + float(fraction) * widths
        grid = lib.meshgrid(*places, indexing="ij")
        positions = lib.stack([coordinate.reshape(-1) for coordinate in grid])
        potential = lib.asarray(vector_potential(positions), dtype=float)
        if potential.shape != (3, positions.shape[1]):
            raise ValueError(
                f"the vector potential at points {positions.shape} is an array "
                f"{(3, positions.shape[1])}, got {potential.shape}"
            )
        if not bool(lib.isfinite(potential).all()):
            raise ValueError(
                "the vector potential is not finite on every edge of the grid"
            )
        largest = max(largest, float(lib.abs(potential).max()))
        mean = mean + float(weight) * potential[direction].reshape(grid[0].shape)
    return mean, largest


def _without_the_seam(normal: Array, axis: int, scale: Array) -> Array:
    """``normal`` without its last faces, which are the first ones of a periodic axis."""
    lib = xp.get_array_module(normal)
    first, last = lib.take(normal, 0, axis=axis), lib.take(normal, -1, axis=axis)
    allowed = _SEAM * lib.take(scale, 0, axis=axis)
    if not bool((lib.abs(last - first) <= allowed).all()):
        raise ValueError(
            f"the field is not periodic along axis {axis}: the values on the two sides "
            f"of the seam differ by up to {float(lib.abs(last - first).max()):.3g}"
        )
    return lib.take(normal, lib.arange(normal.shape[axis] - 1), axis=axis)


@method(
    equations={
        "circulation": r"\Phi_F = \oint_{\partial F} \mathbf A \cdot d\mathbf l = \int_F \mathbf B \cdot d\mathbf S",
        "faces": r"B_a = \frac{\bar A_c(b + h_b) - \bar A_c(b)}{h_b} - \frac{\bar A_b(c + h_c) - \bar A_b(c)}{h_c}, \quad (a, b, c) \text{ cyclic}, \qquad \bar A_c = \frac{1}{h_c} \int A_c\, dc",
        "divergence": r"\sum_a \frac{B_a(a + h_a) - B_a(a)}{h_a} = 0",
    },
    order=2,
    assumptions=(
        "Cartesian axes, each with cells of any width $h$, bounded or periodic",
        r"$\bar A$ over an edge by Gauss-Legendre quadrature, one value per edge, shared by its faces: the divergence is zero to the round-off of $\max|A| / h^2$ whatever the error of the quadrature",
        "a value is the mean over its face; the order is that of its difference from B at the middle of the face",
        "in 2D nothing depends on the third coordinate",
        r"on a periodic axis B is periodic, A need not be: only the normal component is compared on the two sides of the seam",
        r"where the derivative of A jumps inside an edge (at a magnet's side that cuts the grid obliquely) the quadrature leaves an error of a share of the jump in the faces it cuts, smaller with more points but not with smaller cells",
    ),
    references=(
        "[Yee, IEEE Trans. Antennas Propag. 14, 302 (1966)](https://doi.org/10.1109/TAP.1966.1138693)",
        "[Evans and Hawley, Astrophys. J. 332, 659 (1988)](https://doi.org/10.1086/166684)",
    ),
    problem=_method_checks.face_field_problem,
)
@dataclass(frozen=True, eq=False)
class FaceField:
    """A field on the faces of a 2D or 3D grid: its mean normal component on each.

    ``values`` is ``num_nodes + (3,)``, the layout of the faces of `patchwork.Splines`:
    entry ``k`` of component ``a`` is the face normal to ``a`` at node ``k_a``, in cell
    ``k_b`` along the other axes. The faces past the end of a bounded axis do not exist
    and are zero. In 2D component 2 is the value of a whole cell. ``lines`` are the axes.
    Build one with `from_vector_potential`.
    """

    values: Array
    lines: tuple[LineGrid, ...]

    @classmethod
    def from_vector_potential(
        cls,
        vector_potential: VectorPotential,
        axes: Sequence[Array],
        periods: Sequence[float | None] | None = None,
        quadrature_points: int = 4,
    ) -> FaceField:
        """Return the field ``curl A`` on the faces of the grid of ``axes``.

        ``vector_potential(points)`` takes ``(ndim, n)`` points and returns the three
        components of A there, ``(3, n)``, in the units of B times those of the nodes. It
        is called once per direction and quadrature point, with one point per edge. On a
        2D grid the field does not depend on the third coordinate, and the function gets
        ``(2, n)`` points: a potential in 3D has to be given its third coordinate by the
        caller, who then answers for that.

        Args:
            vector_potential: The function A.
            axes: The nodes of every axis, sorted, two or three arrays.
            periods: The period of every axis, ``None`` for a bounded one (all of them by
                default). The last node of a periodic axis does not repeat the first.
            quadrature_points: Gauss-Legendre points per edge.

        Raises:
            ValueError: If the axes are not a 2D or 3D grid (`LineGrid.from_nodes`), if
                A has another shape or is not finite, or if the field through the two
                sides of a periodic axis differs.
        """
        lines = _lines(axes, periods)
        try:
            quadrature_points = operator.index(quadrature_points)
        except TypeError:
            raise ValueError(
                f"quadrature_points is an integer, got {quadrature_points!r}"
            ) from None
        if quadrature_points < 1:
            raise ValueError(f"quadrature_points must be >= 1, got {quadrature_points}")
        ndim = len(lines)
        points = [line.points for line in lines]
        lib = xp.get_array_module(points[0])
        widths = [_along(lib.diff(p), axis, ndim) for axis, p in enumerate(points)]
        potential, maxima = zip(
            *(
                _edge_means(vector_potential, points, direction, quadrature_points)
                for direction in range(3)
            ),
            strict=True,
        )
        largest = max(maxima)
        values = lib.zeros((*(line.num_nodes for line in lines), 3))
        for normal in range(3):
            b, c = (normal + 1) % 3, (normal + 2) % 3
            field: Any = 0.0
            scale: Any = 0.0
            for along, edges, sign in ((b, c, 1.0), (c, b, -1.0)):
                if along < ndim:  # nothing changes along the third axis of a 2D grid
                    change = lib.diff(potential[edges], axis=along) / widths[along]
                    field = field + sign * change
                    scale = scale + largest / widths[along]
            if normal < ndim and lines[normal].periodic:
                field = _without_the_seam(field, normal, scale)
            values[(*(slice(n) for n in field.shape), normal)] = field
        return cls(values=values, lines=lines)

    @property
    def ndim(self) -> int:
        """The number of dimensions of the grid, 2 or 3."""
        return len(self.lines)

    @property
    def num_cells(self) -> tuple[int, ...]:
        """The number of cells along every axis."""
        return tuple(line.num_cells for line in self.lines)

    def _cell_widths(self, axis: int) -> Array:
        """The widths of the cells along ``axis``, zero at the last node of a bounded one."""
        line = self.lines[axis]
        lib = xp.get_array_module(line.points)
        widths = lib.zeros(line.num_nodes)
        widths[: line.num_cells] = lib.diff(line.points)
        return _along(widths, axis, self.ndim)

    def component(self, normal: int) -> Array:
        """The values on the faces normal to ``normal`` (0, 1 or 2) that exist."""
        shape = (
            line.num_nodes if axis == normal else line.num_cells
            for axis, line in enumerate(self.lines)
        )
        return self.values[(*(slice(n) for n in shape), normal)]

    def centres(self, normal: int) -> tuple[Array, ...]:
        """The coordinates of the middles of the faces of `component`, one array per axis."""
        return tuple(
            line.points[: line.num_nodes]
            if axis == normal
            else 0.5 * (line.points[:-1] + line.points[1:])
            for axis, line in enumerate(self.lines)
        )

    @property
    def fluxes(self) -> Array:
        """The integrals over the faces, ``values`` times the areas (per depth in 2D).

        On a uniform 3D grid ``splines(1).faces.gather_block`` interpolates them; divided
        by the area of the faces its result is the field, without divergence everywhere.
        """
        fluxes = self.values.copy()
        for normal in range(3):
            for axis in range(self.ndim):
                if axis != normal:
                    fluxes[..., normal] *= self._cell_widths(axis)
        return fluxes

    def divergence(self) -> Array:
        """The net flux out of every cell over its volume, ``num_cells``."""
        lib = xp.get_array_module(self.values)
        cells = tuple(slice(n) for n in self.num_cells)
        total = lib.zeros(self.num_cells)
        for axis, line in enumerate(self.lines):
            lower = self.values[..., axis]
            change = lib.roll(lower, -1, axis=axis) - lower
            total += change[cells] / _along(lib.diff(line.points), axis, self.ndim)
        return total
