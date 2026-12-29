r"""Fields on a few poloidal planes of a torus, connected along the magnetic field lines.

Turbulence in a tokamak is long along $\mathbf B$ and short across it. `FieldLines`
differentiates, deposits and gathers along the lines between the planes, so that a few planes
hold a structure that twists around the torus many times.
"""

from __future__ import annotations

from collections.abc import Callable
from operator import index
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method
from scipy.interpolate import CubicSpline

from patchwork.kernels.gather_field_lines import kernel as gather_field_lines
from patchwork.kernels.gather_line_gradient import kernel as gather_line_gradient
from patchwork.kernels.scatter_field_lines import kernel as scatter_field_lines
from patchwork.mesh.flux_surface_map import FluxSurfaceMap
from patchwork.mesh.polar_map import TURN

__all__ = ["FieldLines"]

#: The largest variation of the pitch along a surface, over the largest pitch, that still
#: counts as a straight line; that of a fitted equilibrium is a few 1e-4.
STRAIGHT = 2e-3


@method(
    equations={
        "line": r"\frac{d\theta}{d\varphi} = \iota(s) = \frac{B^\theta}{B^\varphi}, \qquad s = \text{const}",
        "interpolation": r"f(s, \theta, \varphi) = \sum_{k} \Lambda\!\left(\tfrac{\varphi - \varphi_k}{\Delta\varphi}\right) \sum_{ij} f_{kij}\, W_i(s)\, W_j\bigl(\theta - \iota(s)(\varphi - \varphi_k)\bigr), \qquad \Lambda(x) = \max(0, 1 - |x|)",
        "deposit": r"q_{kij} = \sum_m q_m\, \Lambda_k(\varphi_m)\, W_i(s_m)\, W_j\bigl(\theta_m - \iota(s_m)(\varphi_m - \varphi_k)\bigr), \qquad \sum_{kij} q_{kij} = \sum_m q_m",
        "along": r"(\partial_\varphi + \iota\,\partial_\theta) f = \frac{f_{k+1} - f_k}{\Delta\varphi}\Big|_{\text{on the line}}",
        "derivative": r"(\mathbf b\cdot\nabla f)_{k+1/2,ij} = \frac{B^\varphi}{B}\, \frac{f_{k+1,i}(\theta_j + \iota_i\Delta\varphi/2) - f_{k,i}(\theta_j - \iota_i\Delta\varphi/2)}{\Delta\varphi}",
    },
    order=2,
    assumptions=(
        r"nested flux surfaces with a straight field line angle: $\iota$ is a function of $s$ alone, so a line is known in closed form and never leaves the annulus (`FluxSurfaceMap.straight_field_lines` makes such a map)",
        r"$W$ are the B-splines of degree 1 to 3 on the uniform nodes; on the first and the last surface the stencil folds onto the end node, which keeps the charge",
        r"`derivative` interpolates the nodal values along $\theta$ with cubic Lagrange polynomials; it is second order in the distance of the planes for a function that varies along $\mathbf B$",
        r"$\iota$ between the surfaces is the cubic with the values and slopes on them",
        "one level and one rank: a deposit is that of the markers given",
    ),
    references=(
        "[Hariri and Ottaviani, Comput. Phys. Commun. 184, 2419 (2013)](https://doi.org/10.1016/j.cpc.2013.06.005): differences along field lines between poloidal planes",
        "[Stegmeir et al., Comput. Phys. Commun. 198, 139 (2016)](https://doi.org/10.1016/j.cpc.2015.09.016): the derivative along B with its transpose",
    ),
)
class FieldLines:
    r"""The planes of a torus and the field lines between them.

        mapping = FluxSurfaceMap(s, radius, height).straight_field_lines(field)
        lines = FieldLines(mapping, (64, 256, 8), field)
        charge = lines.deposit(s, theta, phi, charges=q)
        gradient = lines.gather_gradient(potential, s, theta, phi)

    ``cells`` are the cells across the surfaces, those around them and the number of planes.
    ``field(R, Z)`` gives the components $(B_R, B_\varphi, B_Z)$ of the axisymmetric magnetic
    field, $B_\varphi$ along the $\varphi$ of the 3D map, which runs clockwise seen from above.
    With ``wedge`` $n$ the planes fill $1/n$ of the torus, and everything repeats $n$ times.

    Values on the nodes have the shape ``(planes, surfaces, angles)``. One plane is a mesh of
    `FluxSurfacePoisson` on ``cells[:2]``: ``charge[k][tuple(nodes.lattice.T)]`` has the
    order of its nodes, and ``planes * wedge`` times this charge is that of the whole ring.

    Markers are logical points $(s, \theta, \varphi)$, NumPy or CuPy arrays, on which the
    kernels then run. The angles may have any number of turns. A marker beyond an end surface
    is taken on that surface: leave markers out by a charge of 0.

    Attributes:
        shape: The planes, surfaces and angles.
        cell_size: The spacings of the surfaces, the angles and the planes.
        pitch: $\iota$ on every surface; $1 / \iota$ is the safety factor.
        shear: $d\iota/ds$ on every surface.
        volumes: The volume of a node, the same on every plane, ``(surfaces, angles)``.
    """

    def __init__(
        self,
        mapping: FluxSurfaceMap,
        cells: tuple[int, int, int],
        field: Callable[..., Any],
        *,
        wedge: int = 1,
        degree: int = 3,
    ) -> None:
        """The lines of ``field`` between the planes."""
        if len(cells) != 3:
            raise ValueError(f"expected (across, around, planes) cells, got {cells}")
        across, around, planes = (index(n) for n in cells)
        if planes < 3:
            raise ValueError(
                f"the lines need at least 3 planes, got {planes}: with fewer the two "
                "neighbours of a plane are the same"
            )
        if degree not in (1, 2, 3):
            raise ValueError(f"the splines have degree 1, 2 or 3, got {degree}")
        if across < 1 or around < 4:
            raise ValueError(
                f"a plane needs at least 1 cell across and 4 around, got {cells[:2]}"
            )
        if index(wedge) < 1:
            raise ValueError(f"the wedge is a whole fraction of the torus, got {wedge}")
        self.mapping, self.degree, self.wedge = mapping, int(degree), index(wedge)
        self.shape = (planes, across + 1, around)
        (low, high), (_, turn) = mapping.bounds[:2]
        self._lower = low
        self.cell_size = (
            (high - low) / across,
            turn / around,
            TURN / (self.wedge * planes),
        )
        labels = np.linspace(low, high, across + 1)
        angles = self.cell_size[1] * np.arange(around)
        grid = np.meshgrid(labels, angles, indexing="ij")
        pitch, turning = mapping.field_line_pitch(field, *grid)
        self.pitch = pitch.mean(axis=1)
        scale = np.abs(pitch).max()
        if np.abs(pitch - self.pitch[:, None]).max() > STRAIGHT * scale:
            raise ValueError(
                "the field lines are not straight in the angle of this map: their pitch "
                f"varies by {np.ptp(pitch, axis=1).max() / scale:.1%} along a surface. Use "
                "mapping.straight_field_lines(field)"
            )
        if across < 3:  # too few surfaces for a spline
            self.shear = np.gradient(self.pitch, labels)
        else:
            self.shear = CubicSpline(labels, self.pitch)(labels, 1)
        # a quarter of each cell around a node, on the ring through it, as the nodes of a
        # hierarchy have it
        middle = np.meshgrid(
            0.5 * (labels[1:] + labels[:-1]),
            angles + 0.5 * self.cell_size[1],
            indexing="ij",
        )
        radius = mapping.physical((*middle, np.zeros(()))[: mapping.ndim])[0]
        cells_of = mapping.det((*middle, np.zeros(()))[: mapping.ndim])
        if mapping.ndim == 3:
            cells_of = cells_of / radius  # the area in the plane, at phi = 0
        area = np.zeros((across + 1, around))
        for side in (cells_of, np.roll(cells_of, 1, axis=1)):
            area[1:] += 0.25 * side
            area[:-1] += 0.25 * side
        rings = mapping.physical((*grid, np.zeros(()))[: mapping.ndim])[0]
        self.volumes = area * rings * np.prod(self.cell_size)
        self._turning = turning  # d phi / d length
        self._twist = np.stack([self.pitch, self.shear])
        self._device = xp.memory.DeviceCopies()
        # where the line through a node of the middle surface meets both planes, in cells
        self._stencils = []
        for side in (-0.5, 0.5):
            shift = side * self.cell_size[2] * self.pitch / self.cell_size[1]
            first = np.floor(shift).astype(np.int64) - 1
            offset = shift - first
            weights = np.ones((4, across + 1))
            for a in range(4):
                for b in range(4):
                    if a != b:
                        weights[a] *= (offset - b) / (a - b)
            self._stencils.append((first, weights))

    # The derivative -------------------------------------------------------------------#
    def _shifted(self, values: Any, side: int, transpose: bool) -> Any:
        """The values where the lines meet a plane, or the transpose of that."""
        module = xp.get_array_module(values)
        first, weights = self._stencils[side]
        around = np.arange(self.shape[2])
        total = module.zeros(self.shape)
        for a in range(4):
            step = (first + a)[:, None]
            columns = (around - step if transpose else around + step) % self.shape[2]
            rows = np.arange(self.shape[1])[:, None]
            taken = values[:, module.asarray(rows), module.asarray(columns)]
            total += module.asarray(weights[a])[:, None] * taken
        return total

    def _field(self, values: Any) -> Any:
        """Values on the nodes, checked, as a C-ordered double array."""
        module = xp.get_array_module(values)
        values = module.ascontiguousarray(module.asarray(values, dtype=float))
        if values.shape != self.shape:
            raise ValueError(
                "expected values of the shape (planes, surfaces, angles) = "
                f"{self.shape}, got {values.shape}"
            )
        return values

    def derivative(self, values: Any) -> Any:
        r"""$\mathbf b\cdot\nabla f$ half-way between every plane and the next.

        ``values`` are on the nodes, and entry ``[k, i, j]`` of the result is at $s_i$,
        $\theta_j$ and $\varphi_k + \Delta\varphi/2$.
        """
        values = self._field(values)
        module = xp.get_array_module(values)
        ahead = self._shifted(module.roll(values, -1, axis=0), 1, False)
        rise = ahead - self._shifted(values, 0, False)
        return rise * module.asarray(self._turning) / self.cell_size[2]

    def derivative_transpose(self, fluxes: Any) -> Any:
        r"""The transpose of `derivative`, from half-way between the planes to the nodes.

        $\mathbf D^\top (V \chi\, \mathbf D f)$ with `volumes` $V$ is the diffusion along
        $\mathbf B$ of the coefficient $\chi$, symmetric and without a net source.
        """
        fluxes = self._field(fluxes)
        module = xp.get_array_module(fluxes)
        fluxes = fluxes * module.asarray(self._turning) / self.cell_size[2]
        ahead = module.roll(self._shifted(fluxes, 1, True), 1, axis=0)
        return ahead - self._shifted(fluxes, 0, True)

    # Markers --------------------------------------------------------------------------#
    def _positions(self, points: tuple[Any, ...]) -> Any:
        """The logical positions, ``(3, N)``, float32 if all of them are."""
        if len(points) != 3:
            raise ValueError(f"a marker has (s, theta, phi), got {len(points)} arrays")
        module = xp.get_array_module(*points)
        points = module.broadcast_arrays(*(module.asarray(p) for p in points))
        single = all(p.dtype == np.float32 for p in points)
        dtype = np.float32 if single else np.float64
        return module.stack([module.atleast_1d(p).astype(dtype) for p in points])

    def kernel_arguments(self, markers: Any) -> tuple[Any, ...]:
        """The last arguments of the kernels, on the device if the array ``markers`` is there.

        ``(twist, lower, size_s, size_angle, size_plane, degree)``, also for the kernels of
        other packages on `patchwork/kernels/field_line_markers`.
        """
        twist = self._twist
        if xp.is_gpu(markers):
            twist = self._device.get("twist", twist)
        return (twist, self._lower, *self.cell_size, self.degree)

    def deposit(self, *points: Any, charges: Any) -> Any:
        r"""The charge of the markers on the nodes, summed along the field lines.

        ``points`` are $s$, $\theta$ and $\varphi$, ``charges`` one number per marker or one for
        all. The result sums to the charge of all markers.
        """
        positions = self._positions(points)
        module = xp.get_array_module(positions)
        count = positions.shape[1]
        charges = module.asarray(charges, dtype=positions.dtype)
        if charges.shape not in ((), (count,)):
            raise ValueError(
                f"{count} markers need one charge or {count}, got {charges.shape}"
            )
        total = module.zeros(self.shape)
        if count:
            charges = module.ascontiguousarray(module.broadcast_to(charges, (count,)))
            scatter_field_lines(
                positions, charges, total, *self.kernel_arguments(positions)
            )
        return total

    def gather(self, values: Any, *points: Any) -> Any:
        """The field at the markers, interpolated along the lines: the transpose of `deposit`."""
        positions = self._positions(points)
        module = xp.get_array_module(positions)
        result = module.zeros(positions.shape[1], dtype=positions.dtype)
        values = self._field(module.asarray(values))
        if result.size:
            gather_field_lines(
                positions, values, result, *self.kernel_arguments(positions)
            )
        return result

    def gather_gradient(self, values: Any, *points: Any) -> Any:
        r"""$(\partial_s f, \partial_\theta f, \partial_\varphi f)$ at the markers, ``(3, N)``.

        It is the exact gradient of what `gather` interpolates. The physical gradient is
        $DF^{-\top}$ times it.
        """
        positions = self._positions(points)
        module = xp.get_array_module(positions)
        result = module.zeros(positions.shape, dtype=positions.dtype)
        values = self._field(module.asarray(values))
        if positions.shape[1]:
            gather_line_gradient(
                positions, values, result, *self.kernel_arguments(positions)
            )
        return result

    def __repr__(self) -> str:
        """The planes and the range of the pitch."""
        planes, surfaces, angles = self.shape
        return (
            f"FieldLines({planes} planes of {surfaces} x {angles} nodes, "
            f"pitch {self.pitch.min():.3g} to {self.pitch.max():.3g})"
        )
