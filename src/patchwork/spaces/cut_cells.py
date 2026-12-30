"""Cut-cell geometry of an embedded body on the leaf cells of a hierarchy.

`CutCellGeometry` carries an `EmbeddedBody` (or a simgeometry shape adapted to
one) on a Cartesian, cylindrical or mapped `AMRHierarchy`: every leaf cell has
its fluid volume fraction and volume, the centroid of its fluid part and its
classification (full fluid, cut, full body); every face of `CompositeCells`
(between two leaf cells, including coarse-fine faces and the periodic seam) and
every boundary face has its fluid area fraction (aperture), open area, and
open-area centroid. On a cylindrical (r-z) hierarchy the volumes, areas,
fractions and centroids carry the axisymmetric measure ``2 pi r``, and the
interface measure is ``2 pi r ds``. On a mapped hierarchy the body is pulled
back to the logical coordinates of the map: the leaf cells and faces are
integrated in logical boxes weighted by the map's Jacobian and cofactor at the
body and fluid centroids, and the interface samples are transformed to physical
points, normals and areas. The body's level-set gradient gives an outward unit
normal on cut cells, and marker membership tells whether a point lies in fluid
or body inside the domain.

The leaf cells and faces come from `patchwork.spaces.cells.CompositeCells`, so
the measures stay consistent across patches, hanging coarse-fine faces,
periodic axes and domains with a non-rectangular outline (`base_boxes`): a face
between two cells has one aperture, and the fluid volumes sum to the domain
volume minus the body volume to the integration tolerance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from patchwork.mesh.embedded import (
    EmbeddedBody,
    _clamp_inside_fraction,
    _periodic_body,
    box_surface_quadrature,
    embedded_body,
    measure_boxes,
)
from patchwork.spaces.cells import CompositeCells
from patchwork.spaces.leaves import span_along


def _logical_lipschitz(
    body: EmbeddedBody,
    mapping: Any,
    lower: tuple[float, ...],
    upper: tuple[float, ...],
) -> float | None:
    """Lipschitz bound of the physical level set pulled back to logical space.

    The gradient of ``level_set(F(x))`` is ``DF(x)^T grad level_set``, so its
    norm is bounded by the physical Lipschitz constant times the largest
    Frobenius norm of the map's Jacobian over the logical domain. The maximum
    is sampled on a fine grid and doubled to cover peaks between samples; an
    overestimated bound only keeps more boxes in the exact integration.
    """
    if body.lipschitz is None:
        return None
    count = 65 if body.ndim == 2 else 11
    axes = [np.linspace(lo, hi, count) for lo, hi in zip(lower, upper, strict=True)]
    grids = np.meshgrid(*axes, indexing="ij")
    coordinates = tuple(grid.ravel() for grid in grids)
    jacobian = np.asarray(mapping.jacobian(coordinates), dtype=float)
    jacobian = jacobian.reshape(body.ndim, body.ndim, -1)
    largest = float(np.max(np.sqrt(np.sum(jacobian * jacobian, axis=(0, 1)))))
    if not np.isfinite(largest) or largest <= 0.0:
        return None
    return 2.0 * float(body.lipschitz) * largest


class _LogicalBody(EmbeddedBody):
    """A physical body pulled back to the logical coordinates of a map."""

    def __init__(
        self,
        body: EmbeddedBody,
        mapping: Any,
        lower: tuple[float, ...],
        upper: tuple[float, ...],
    ) -> None:
        def physical(points: np.ndarray) -> np.ndarray:
            points = np.asarray(points, dtype=float)
            if points.shape[1] == 0:
                return np.zeros_like(points)
            mapped = mapping.physical(tuple(points[axis] for axis in range(body.ndim)))
            return np.stack(mapped, axis=0)

        def contains(points: np.ndarray) -> np.ndarray:
            return body.contains_points(physical(points))

        level = (
            (lambda points: body.level_set(physical(points)))
            if body.has_level_set
            else None
        )
        self._physical_body = body
        self._logical_mapping = mapping
        super().__init__(
            body.ndim,
            lower,
            upper,
            contains,
            level_set=level,
            lipschitz=_logical_lipschitz(body, mapping, lower, upper),
        )

    def _logical_to_physical(self, points: np.ndarray) -> np.ndarray:
        mapped = self._logical_mapping.physical(
            tuple(points[axis] for axis in range(self.ndim))
        )
        return np.stack(mapped, axis=0)

    def level_set(self, points: Any) -> np.ndarray:
        """Signed level-set values at logical points, negative inside."""
        points = self._check_points(points)
        if points.shape[1] == 0:
            return np.zeros(0, dtype=float)
        return self._physical_body.level_set(self._logical_to_physical(points))

    def contains_points(self, points: Any) -> np.ndarray:
        """Whether the physical body contains the given logical points."""
        points = self._check_points(points)
        if points.shape[1] == 0:
            return np.zeros(0, dtype=bool)
        return self._physical_body.contains_points(self._logical_to_physical(points))


def _radial_midpoint(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Centroid of a radial interval under the density ``r`` (2/3 of the quadratic mean)."""
    total = first + second
    return np.where(
        total != 0.0,
        (2.0 / 3.0)
        * (first * first + first * second + second * second)
        / np.where(total != 0.0, total, 1.0),
        0.5 * total,
    )


class CutCellGeometry:
    """Cut-cell measures of one embedded body on a hierarchy's leaf cells.

    Parameters:
        hierarchy: A 1D, 2D or 3D Cartesian, 2D cylindrical (r-z) or mapped
            `AMRHierarchy`.
        body: An `EmbeddedBody`, a simgeometry shape (adapted by
            `embedded_body` / `from_simgeometry`), or any object with a
            simgeometry shape interface.
        order: Gauss-Legendre points per transverse axis of a box.
        samples: sub-intervals along a line used to bracket boundary crossings;
            features thinner than one interval can be missed.

    Attributes:
        hierarchy, body: The hierarchy and the adapted (periodically repeated
            when the hierarchy is periodic) `EmbeddedBody`.
        cells: The underlying `CompositeCells`.
        volume_fraction: Fluid fraction of every leaf cell, ``(n,)`` in
            ``[0, 1]``; one for a full fluid cell and zero inside the body.
        fluid_volume, body_volume: Fluid and body volumes of the leaf cells,
            ``(n,)``.
        body_fraction: Body fraction (one minus `volume_fraction`), ``(n,)``.
        centroids: Fluid-region centroid of every leaf cell in full
            coordinates, ``(n, ndim)``; the cell's geometric centre where the
            fluid volume is zero.
        normals: Outward unit normal of the body (pointing into the fluid) on
            cut cells, ``(n, ndim)``; zero elsewhere and when the body has no
            level set.
        interface_area: Area of the body interface inside every leaf cell,
            ``(n,)``; measured from the level set when the body has one, zero
            for a membership-only body.
        interface_centroid: Area-weighted centroid of that interface in full
            coordinates, ``(n, ndim)``; the cell centre where the area is zero.
        interface_vector: Vector area ``int n_body dA`` (normal pointing out of
            the body into the fluid) inside every leaf cell, ``(n, ndim)``,
            from the face apertures by the divergence theorem; zero for a
            closed body wholly inside one cell.
        interface_sample_cell, interface_sample_point,
        interface_sample_normal, interface_sample_weight: Quadrature samples of
            that interface: box index, point in full coordinates, outward body
            unit normal and positive area weight; empty when the body has no
            level set.
        fluid_cells, cut_cells, body_cells: Boolean masks over the leaf cells.
    """

    # Leaf cells -----------------------------------------------------------#
    def _cell_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Physical lower and upper corners of the leaf cells, ``(n, ndim)``."""
        lattice = self.cells.lattice
        span = self.cells.span
        lower = np.stack(
            [
                self._positions[axis][lattice[:, axis]]
                for axis in range(self.hierarchy.ndim)
            ],
            axis=1,
        )
        upper = np.stack(
            [
                self._positions[axis][lattice[:, axis] + span_along(span, axis)]
                for axis in range(self.hierarchy.ndim)
            ],
            axis=1,
        )
        return lower, upper

    def _cell_normals(self) -> np.ndarray:
        """Outward body unit normal on cut cells from the level-set gradient."""
        count = self.cells.num_cells
        normals = np.zeros((count, self.hierarchy.ndim), dtype=float)
        if not self.body.has_level_set or not np.any(self.cut_cells):
            return normals
        selected = np.flatnonzero(self.cut_cells)
        sizes = np.min(self.cells.sizes[selected], axis=1)
        step = 1e-4 * sizes
        points = self.cell_centres[selected]
        gradient = np.empty((selected.size, self.hierarchy.ndim), dtype=float)
        for axis in range(self.hierarchy.ndim):
            plus = points.copy()
            minus = points.copy()
            plus[:, axis] += step
            minus[:, axis] -= step
            f_plus = self.body.level_set(plus.T)
            f_minus = self.body.level_set(minus.T)
            gradient[:, axis] = (f_plus - f_minus) / (2.0 * step)
        length = np.linalg.norm(gradient, axis=1)
        good = length > 0.0
        normals[selected[good]] = gradient[good] / length[good, None]
        return normals

    def _physical(self, logical: np.ndarray) -> np.ndarray:
        """Map row-wise logical points ``(m, ndim)`` to physical points."""
        logical = np.asarray(logical, dtype=float)
        if logical.shape[0] == 0:
            return np.zeros_like(logical)
        mapped = self.mapping.physical(
            tuple(logical[:, axis] for axis in range(self.hierarchy.ndim))
        )
        return np.stack([np.asarray(value, dtype=float) for value in mapped], axis=1)

    def _build_cells(self) -> None:
        """Integrate the body over every leaf cell and derive fluid measures."""
        lower, upper = self._cell_bounds()
        centre = 0.5 * (lower + upper)
        measure_weight = 0 if self.radial else None
        measure_centre = centre.copy()
        if measure_weight is not None:
            measure_centre[:, 0] = _radial_midpoint(lower[:, 0], upper[:, 0])
        body_fraction, body_centroid = measure_boxes(
            self.body,
            lower,
            upper,
            order=self.order,
            samples=self.samples,
            weight_axis=measure_weight,
        )
        self.body_fraction = body_fraction
        self.volume_fraction = _clamp_inside_fraction(1.0 - body_fraction)
        self.fluid_fraction = self.volume_fraction
        self.fluid_volume = self.volume_fraction * self.cells.volumes
        self.body_volume = self.body_fraction * self.cells.volumes
        self.cell_centres = centre
        candidates = (self.volume_fraction > 0.0) & (self.volume_fraction < 1.0)
        (
            sample_cell,
            sample_point,
            sample_normal,
            sample_weight,
        ) = box_surface_quadrature(
            self.body,
            lower,
            upper,
            order=self.order,
            samples=self.samples,
            candidates=candidates,
        )
        if self.radial and sample_weight.size:
            sample_weight = sample_weight * (2.0 * np.pi * sample_point[:, 0])
        self.interface_sample_cell = sample_cell
        self.interface_sample_point = sample_point
        self.interface_sample_normal = sample_normal
        self.interface_sample_weight = sample_weight
        interface_area = np.zeros(lower.shape[0])
        interface_moment = np.zeros((lower.shape[0], self.hierarchy.ndim))
        if sample_cell.size:
            np.add.at(interface_area, sample_cell, sample_weight)
            for component in range(self.hierarchy.ndim):
                np.add.at(
                    interface_moment[:, component],
                    sample_cell,
                    sample_weight * sample_point[:, component],
                )
        self.interface_area = interface_area
        self.interface_centroid = centre.copy()
        has_interface = interface_area > 0.0
        self.interface_centroid[has_interface] = (
            interface_moment[has_interface] / interface_area[has_interface, None]
        )
        bad_interface = ~np.all(np.isfinite(self.interface_centroid), axis=1)
        self.interface_centroid[bad_interface] = centre[bad_interface]
        fluid = self.volume_fraction > 0.0
        centroid = centre.copy()
        centroid[fluid] = (
            measure_centre[fluid] - body_fraction[fluid, None] * body_centroid[fluid]
        ) / self.volume_fraction[fluid, None]
        bad = ~np.all(np.isfinite(centroid), axis=1)
        centroid[bad] = centre[bad]
        self.centroids = centroid
        self.fluid_cells = self.volume_fraction == 1.0
        self.body_cells = self.volume_fraction == 0.0
        self.cut_cells = ~(self.fluid_cells | self.body_cells)
        self.normals = self._cell_normals()

    def _determinant(self, points: np.ndarray) -> np.ndarray:
        """``det DF`` at row-wise logical points ``(m, ndim)``."""
        if points.shape[0] == 0:
            return np.zeros(0)
        return np.asarray(
            self.mapping.det(
                tuple(points[:, axis] for axis in range(self.hierarchy.ndim))
            ),
            dtype=float,
        ).reshape(-1)

    def _face_scale(self, points: np.ndarray, axis: int) -> np.ndarray:
        """Physical area of a logical face patch per unit logical area normal to ``axis``."""
        ndim = self.hierarchy.ndim
        if points.shape[0] == 0:
            return np.zeros(0)
        cofactor = np.asarray(
            self.mapping.cofactor(
                tuple(points[:, component] for component in range(ndim))
            ),
            dtype=float,
        ).reshape(ndim, ndim, -1)
        column = cofactor[:, axis, :]
        return np.sqrt(np.sum(column**2, axis=0))

    def _build_mapped_cells(self) -> None:
        """Integrate the pulled-back body over mapped cells, weighted by det DF."""
        ndim = self.hierarchy.ndim
        count = self.cells.num_cells
        logical_lower = self.cells.logical_lower
        logical_upper = logical_lower + self.cells.logical_span
        logical_centres = 0.5 * (logical_lower + logical_upper)
        logical_volume = np.prod(logical_upper - logical_lower, axis=1)
        body_fraction_cell, body_centroid = measure_boxes(
            self._logical_body,
            logical_lower,
            logical_upper,
            order=self.order,
            samples=self.samples,
        )
        volumes = np.asarray(self.cells.volumes, dtype=float)
        body_physical_volume = (
            body_fraction_cell * logical_volume * self._determinant(body_centroid)
        )
        body_fraction = np.divide(
            body_physical_volume,
            volumes,
            out=np.zeros(count),
            where=volumes > 0.0,
        )
        # A cell wholly in the body or wholly in the fluid is exact: the
        # midpoint determinant must not turn a full body cell into a sliver.
        body_fraction = np.where(body_fraction_cell >= 1.0, 1.0, body_fraction)
        body_fraction = np.where(body_fraction_cell <= 0.0, 0.0, body_fraction)
        body_fraction = np.clip(body_fraction, 0.0, 1.0)
        self.volume_fraction = _clamp_inside_fraction(1.0 - body_fraction)
        self.body_fraction = 1.0 - self.volume_fraction
        self.fluid_fraction = self.volume_fraction
        self.fluid_volume = self.volume_fraction * volumes
        self.body_volume = self.body_fraction * volumes
        self.cell_centres = np.asarray(self.cells.centers, dtype=float)

        # Fluid centroids: the open part of the cell pulled back to logical
        # coordinates, mapped to physical space.
        open_fraction = 1.0 - body_fraction_cell
        open_logical = logical_centres.copy()
        has_open = open_fraction > 0.0
        open_logical[has_open] = (
            logical_centres[has_open]
            - body_fraction_cell[has_open, None] * body_centroid[has_open]
        ) / open_fraction[has_open, None]
        centroids = self._physical(open_logical)
        centroids[self.volume_fraction <= 0.0] = self.cell_centres[
            self.volume_fraction <= 0.0
        ]
        bad = ~np.all(np.isfinite(centroids), axis=1)
        centroids[bad] = self.cell_centres[bad]
        self.centroids = centroids

        # Interface quadrature: sample in logical coordinates, transform point,
        # normal and area weight with the map's cofactor.
        candidates = (self.volume_fraction > 0.0) & (self.volume_fraction < 1.0)
        sample_cell = np.zeros(0, dtype=np.int64)
        sample_point = np.zeros((0, ndim))
        sample_normal = np.zeros((0, ndim))
        sample_weight = np.zeros(0)
        (
            cell,
            logical_point,
            logical_normal,
            logical_weight,
        ) = box_surface_quadrature(
            self._logical_body,
            logical_lower,
            logical_upper,
            order=self.order,
            samples=self.samples,
            candidates=candidates,
        )
        if cell.size:
            point = self._physical(logical_point)
            cofactor = np.asarray(
                self.mapping.cofactor(
                    tuple(logical_point[:, axis] for axis in range(ndim))
                ),
                dtype=float,
            ).reshape(ndim, ndim, -1)
            cofactor_normal = np.einsum("abk,bk->ak", cofactor, logical_normal.T)
            scale = np.sqrt(np.sum(cofactor_normal**2, axis=0))
            good = scale > 0.0
            normal = np.zeros_like(logical_normal)
            normal[good] = (cofactor_normal[:, good] / scale[good]).T
            weight = logical_weight * scale
            keep = weight > 0.0
            sample_cell = cell[keep]
            sample_point = point[keep]
            sample_normal = normal[keep]
            sample_weight = weight[keep]
        self.interface_sample_cell = sample_cell
        self.interface_sample_point = sample_point
        self.interface_sample_normal = sample_normal
        self.interface_sample_weight = sample_weight
        interface_area = np.zeros(count)
        interface_moment = np.zeros((count, ndim))
        if sample_cell.size:
            np.add.at(interface_area, sample_cell, sample_weight)
            for component in range(ndim):
                np.add.at(
                    interface_moment[:, component],
                    sample_cell,
                    sample_weight * sample_point[:, component],
                )
        self.interface_area = interface_area
        self.interface_centroid = self.cell_centres.copy()
        has_interface = interface_area > 0.0
        self.interface_centroid[has_interface] = (
            interface_moment[has_interface] / interface_area[has_interface, None]
        )
        bad_interface = ~np.all(np.isfinite(self.interface_centroid), axis=1)
        self.interface_centroid[bad_interface] = self.cell_centres[bad_interface]
        self.fluid_cells = self.volume_fraction == 1.0
        self.body_cells = self.volume_fraction == 0.0
        self.cut_cells = ~(self.fluid_cells | self.body_cells)
        self.normals = self._cell_normals()

    def _build_interface_vector(self) -> None:
        """Vector area ``int n_body dA`` of the interface inside each cell."""
        ndim = self.hierarchy.ndim
        vector = np.zeros((self.cells.num_cells, ndim), dtype=float)
        for axis in range(ndim):
            faces = self._faces[axis]
            np.add.at(vector, faces["low"], faces["open_vector"])
            np.add.at(vector, faces["high"], -faces["open_vector"])
            boundary = self._boundary[axis]
            sign = np.where(boundary["side"] == 1, 1.0, -1.0)
            np.add.at(vector, boundary["cell"], sign[:, None] * boundary["open_vector"])
        self.interface_vector = vector

    def _close_snapped_faces(self) -> None:
        """Close internal faces touching a cell snapped to full body.

        A cell whose fluid fraction was snapped to zero holds no fluids and
        its shared faces are closed, even when the geometric body lies an
        epsilon inside it (a sliver below the snapping tolerance).
        """
        for axis in range(self.hierarchy.ndim):
            faces = self._faces[axis]
            low = faces["low"]
            high = faces["high"]
            closed = (self.body_cells[low] | self.body_cells[high]) & (
                faces["aperture"] > 0.0
            )
            if not np.any(closed):
                continue
            faces["aperture"] = np.where(closed, 0.0, faces["aperture"])
            faces["open_area"] = np.where(closed, 0.0, faces["open_area"])

    def _measure_mapped_faces(
        self, entries: dict[str, np.ndarray], axis: int
    ) -> dict[str, np.ndarray]:
        """Measure the pulled-back body on logical faces of a mapped hierarchy."""
        data = {key: np.asarray(value) for key, value in entries.items()}
        plane = np.asarray(data["plane"], dtype=np.int64)
        count = plane.size
        ndim = self.hierarchy.ndim
        i64 = np.int64
        if count == 0:
            empty = np.zeros(0)
            area = np.zeros(0)
            data.update(
                {
                    "area": area,
                    "aperture": empty,
                    "open_area": empty,
                    "open_vector": np.zeros((0, ndim)),
                    "centroid": np.zeros((0, ndim)),
                }
            )
            return data
        plane_position = self._positions[axis][plane]
        if ndim == 1:
            logical = plane_position[:, None]
            physical = self._physical(logical)
            body_fraction = self.body.contains_points(physical.T).astype(float)
            aperture = _clamp_inside_fraction(1.0 - body_fraction)
            open_area = aperture.copy()
            open_vector = open_area[:, None]
            data.update(
                {
                    "area": np.ones(count),
                    "aperture": aperture,
                    "open_area": open_area,
                    "open_vector": open_vector,
                    "centroid": physical,
                }
            )
            return data
        others = [other for other in range(ndim) if other != axis]
        start = np.asarray(data["start"], dtype=np.int64)
        extent = np.asarray(data["count"], dtype=np.int64)
        if start.ndim == 1:
            start = start[:, None]
            extent = extent[:, None]
        lower = np.empty((count, len(others)), dtype=float)
        upper = np.empty((count, len(others)), dtype=float)
        for column, other in enumerate(others):
            first = start[:, column]
            lower[:, column] = self._positions[other][first]
            upper[:, column] = self._positions[other][first + extent[:, column]]
        logical_centres = np.empty((count, ndim), dtype=float)
        logical_centres[:, axis] = plane_position
        for column, other in enumerate(others):
            logical_centres[:, other] = 0.5 * (lower[:, column] + upper[:, column])
        logical_area = np.prod(upper - lower, axis=1)
        body_fraction, body_centroid = measure_boxes(
            self._logical_body,
            lower,
            upper,
            axes=others,
            fixed={axis: plane_position},
            order=self.order,
            samples=self.samples,
        )
        area, _, _ = self.cells.face_metric(
            axis,
            np.asarray(data["plane"], dtype=i64),
            np.asarray(data["start"], dtype=i64),
            np.asarray(data["count"], dtype=i64),
        )
        open_fraction = 1.0 - body_fraction
        open_logical = logical_centres.copy()
        has_open = open_fraction > 0.0
        open_logical[has_open] = (
            logical_centres[has_open]
            - body_fraction[has_open, None] * body_centroid[has_open]
        ) / open_fraction[has_open, None]
        # Weight each part by the map's face Jacobian at its own centroid.
        body_measure = (
            body_fraction * logical_area * self._face_scale(body_centroid, axis)
        )
        open_measure = (
            open_fraction * logical_area * self._face_scale(open_logical, axis)
        )
        total_measure = body_measure + open_measure
        aperture = np.ones(count)
        has_measure = total_measure > 0.0
        aperture[has_measure] = open_measure[has_measure] / total_measure[has_measure]
        aperture = _clamp_inside_fraction(aperture)
        open_area = aperture * area
        face_centre = self._physical(logical_centres)
        centroid = self._physical(open_logical)
        centroid[open_fraction <= 0.0] = face_centre[open_fraction <= 0.0]
        bad = ~np.all(np.isfinite(centroid), axis=1)
        centroid[bad] = face_centre[bad]
        # Vector area of the open part, pointing along the positive logical axis.
        cofactor = np.asarray(
            self.mapping.cofactor(
                tuple(open_logical[:, component] for component in range(ndim))
            ),
            dtype=float,
        ).reshape(ndim, ndim, -1)
        open_vector = (cofactor[:, axis, :] * (logical_area * open_fraction)[None, :]).T
        data.update(
            {
                "area": area,
                "aperture": aperture,
                "open_area": open_area,
                "open_vector": open_vector,
                "centroid": centroid,
            }
        )
        return data

    # Faces ----------------------------------------------------------------#
    def _measure_faces(
        self, entries: dict[str, np.ndarray], axis: int
    ) -> dict[str, np.ndarray]:
        """Measure the body on every face of ``entries`` normal to ``axis``."""
        if self.mapped:
            return self._measure_mapped_faces(entries, axis)
        data = {key: np.asarray(value) for key, value in entries.items()}
        plane = np.asarray(data["plane"], dtype=np.int64)
        count = plane.size
        ndim = self.hierarchy.ndim
        others = [other for other in range(ndim) if other != axis]
        plane_position = self._positions[axis][plane]
        if ndim == 1:
            points = plane_position[None, :]
            body_fraction = self.body.contains_points(points).astype(float)
            area = np.ones(count, dtype=float)
            face_centre = points.T.copy()
            body_centroid = face_centre.copy()
            face_measure_centre = face_centre.copy()
        else:
            start = np.asarray(data["start"], dtype=np.int64)
            extent = np.asarray(data["count"], dtype=np.int64)
            if start.ndim == 1:
                start = start[:, None]
                extent = extent[:, None]
            lower = np.empty((count, ndim - 1), dtype=float)
            upper = np.empty((count, ndim - 1), dtype=float)
            for column, other in enumerate(others):
                first = start[:, column]
                lower[:, column] = self._positions[other][first]
                upper[:, column] = self._positions[other][first + extent[:, column]]
            body_fraction, body_centroid = measure_boxes(
                self.body,
                lower,
                upper,
                axes=others,
                fixed={axis: plane_position},
                order=self.order,
                samples=self.samples,
                weight_axis=0 if self.radial else None,
            )
            if self.radial:
                area = self.cells.face_metric(
                    axis,
                    np.asarray(data["plane"], dtype=np.int64),
                    np.asarray(data["start"], dtype=np.int64),
                    np.asarray(data["count"], dtype=np.int64),
                )[0]
            else:
                area = np.prod(upper - lower, axis=1)
            face_centre = np.empty((count, ndim), dtype=float)
            face_centre[:, axis] = plane_position
            for column, other in enumerate(others):
                face_centre[:, other] = 0.5 * (lower[:, column] + upper[:, column])
            face_measure_centre = face_centre.copy()
            if self.radial and axis == 1:
                radial_column = others.index(0)
                face_measure_centre[:, 0] = _radial_midpoint(
                    lower[:, radial_column], upper[:, radial_column]
                )
        aperture = _clamp_inside_fraction(1.0 - body_fraction)
        open_area = aperture * area
        centroid = face_centre.copy()
        has_open = aperture > 0.0
        centroid[has_open] = (
            face_measure_centre[has_open]
            - body_fraction[has_open, None] * body_centroid[has_open]
        ) / aperture[has_open, None]
        bad = ~np.all(np.isfinite(centroid), axis=1)
        centroid[bad] = face_centre[bad]
        open_vector = np.zeros((count, ndim))
        open_vector[:, axis] = open_area
        data.update(
            {
                "area": area,
                "aperture": aperture,
                "open_area": open_area,
                "open_vector": open_vector,
                "centroid": centroid,
            }
        )
        return data

    def __init__(
        self,
        hierarchy: Any,
        body: Any,
        *,
        order: int = 6,
        samples: int = 8,
    ) -> None:
        """Measure ``body`` on the leaf cells and faces of ``hierarchy``."""
        adapted = body if isinstance(body, EmbeddedBody) else embedded_body(body)
        if adapted.ndim != hierarchy.ndim:
            raise ValueError(
                f"the body is {adapted.ndim}D but the hierarchy is {hierarchy.ndim}D"
            )
        self.radial = bool(hierarchy.cylindrical)
        self.mapped = bool(hierarchy.mapped)
        self.order = int(order)
        self.samples = int(samples)
        if not 1 <= self.order <= 12:
            raise ValueError("order must be an integer from 1 to 12")
        if self.samples < 1 or int(samples) != samples:
            raise ValueError("samples must be a positive integer")
        self.hierarchy = hierarchy
        if self.mapped:
            self.mapping = hierarchy.map
            assert self.mapping is not None
            self.body = adapted
            self._logical_body = _LogicalBody(
                adapted,
                self.mapping,
                tuple(float(v) for v in hierarchy.lower_bound),
                tuple(float(v) for v in hierarchy.upper_bound),
            )
        else:
            self.body = _periodic_body(
                adapted,
                hierarchy.lower_bound,
                hierarchy.upper_bound,
                hierarchy.periodic,
            )
        self.cells = CompositeCells(hierarchy)
        self._positions = tuple(
            np.asarray(hierarchy.node_positions(hierarchy.max_level, axis), float)
            for axis in range(hierarchy.ndim)
        )
        if self.mapped:
            self._build_mapped_cells()
        else:
            self._build_cells()
        self._faces: dict[int, dict[str, np.ndarray]] = {}
        self._boundary: dict[int, dict[str, np.ndarray]] = {}
        for axis in range(hierarchy.ndim):
            self._faces[axis] = self._measure_faces(self.cells.faces(axis), axis)
            self._boundary[axis] = self._measure_faces(self.cells.boundary(axis), axis)
        self._close_snapped_faces()
        self._build_interface_vector()

    def faces(self, axis: int) -> dict[str, np.ndarray]:
        """The faces normal to ``axis`` between two leaf cells.

        The keys of `CompositeCells.faces` (``low``, ``high``, ``plane``,
        ``start``, ``count``) plus ``area`` (total face measure), ``aperture``
        (fluid area fraction in ``[0, 1]``), ``open_area`` (``aperture * area``),
        ``open_vector`` (vector area of the open part along the positive axis,
        ``(n, ndim)``) and ``centroid`` (centroid of the open fluid part in full
        coordinates, ``(n, ndim)``; the geometric face centre where the aperture
        is zero).
        """
        if not 0 <= axis < self.hierarchy.ndim:
            raise ValueError(
                f"axis {axis} is not an axis of a {self.hierarchy.ndim}D hierarchy"
            )
        return dict(self._faces[int(axis)])

    def boundary(self, axis: int) -> dict[str, np.ndarray]:
        """The boundary faces normal to ``axis``, with the same added keys as `faces`."""
        if not 0 <= axis < self.hierarchy.ndim:
            raise ValueError(
                f"axis {axis} is not an axis of a {self.hierarchy.ndim}D hierarchy"
            )
        return dict(self._boundary[int(axis)])

    def _checked_axis(self, axis: int) -> int:
        axis = int(axis)
        if not 0 <= axis < self.hierarchy.ndim:
            raise ValueError(
                f"axis {axis} is not an axis of a {self.hierarchy.ndim}D hierarchy"
            )
        return axis

    def cut_faces(
        self, axis: int | None = None, *, boundary: bool = False
    ) -> dict[int, dict[str, np.ndarray]]:
        """Face entries whose aperture is strictly between zero and one.

        Coordinates of the cut faces (their open-area ``centroid``, ``plane``,
        ``start``, ``count`` and ``area``) for boundary conditions: the fluid
        part of each face partly covered by the body, internal faces by default
        and domain boundary faces with ``boundary=True``.
        """
        source = self._boundary if boundary else self._faces
        axes = (
            range(self.hierarchy.ndim) if axis is None else (self._checked_axis(axis),)
        )
        result: dict[int, dict[str, np.ndarray]] = {}
        for number in axes:
            data = source[number]
            aperture = data["aperture"]
            mask = (aperture > 0.0) & (aperture < 1.0)
            result[number] = {
                key: (value[mask] if value.shape[:1] == aperture.shape else value)
                for key, value in data.items()
            }
        return result

    # Markers --------------------------------------------------------------#
    def locate(self, points: Any) -> np.ndarray:
        """Leaf cell index of every ``(ndim, n)`` point (``-1`` outside the domain)."""
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] != self.hierarchy.ndim:
            raise ValueError(
                f"points must be ({self.hierarchy.ndim}, n), got {points.shape}"
            )
        return self.cells.locate(points)

    def body_mask(self, points: Any) -> np.ndarray:
        """Body membership of the ``(ndim, n)`` points.

        A point on the cut surface follows the body's containment rule: a
        non-positive signed level set or true membership (closed for the
        simgeometry primitives such as `Circle`/`Sphere`), so the surface belongs
        to the body and not to the fluid.
        """
        return self.body.contains_points(points)

    def _marker_data(self, points: Any) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] != self.hierarchy.ndim:
            raise ValueError(
                f"points must be ({self.hierarchy.ndim}, n), got {points.shape}"
            )
        if self.mapped:
            # A mapped hierarchy wraps in logical coordinates inside locate().
            wrapped = np.array(points, dtype=float, copy=True)
        else:
            wrapped = np.asarray(
                self.hierarchy.wrapped(np.array(points, dtype=float, copy=True)),
                dtype=float,
            )
        return wrapped, self.cells.locate(wrapped)

    def in_body(self, points: Any) -> np.ndarray:
        """Whether each point is in the body inside the domain.

        Periodic axes are wrapped into the domain first; a point outside the
        domain (on a non-periodic axis) is in neither body nor fluid. A point on
        the cut surface follows the body's containment rule (`body_mask`): the
        simgeometry primitives are closed there, so a surface point counts as
        body and not fluid.
        """
        wrapped, cell = self._marker_data(points)
        mask = np.zeros(wrapped.shape[1], dtype=bool)
        inside = cell >= 0
        if np.any(inside):
            mask[inside] = self.body.contains_points(wrapped[:, inside])
        return mask

    def in_fluid(self, points: Any) -> np.ndarray:
        """Whether each point is in the fluid inside the domain (not in the body)."""
        wrapped, cell = self._marker_data(points)
        mask = np.zeros(wrapped.shape[1], dtype=bool)
        inside = cell >= 0
        if np.any(inside):
            mask[inside] = ~self.body.contains_points(wrapped[:, inside])
        return mask

    # Marker field ----------------------------------------------------------#
    def deposit(
        self,
        points: Any,
        charges: Any,
        *,
        patches: np.ndarray | None = None,
        comm: Any | None = None,
    ) -> np.ndarray:
        """Deposit marker charges only in the fluid leaf cells (Q0 weights one).

        Points in the body (closed membership rule, including its surface) or
        outside the domain deposit nothing; the rest get their full charge on
        their fluid leaf cell. A point on a leaf face or shared patch seam
        belongs to exactly one leaf cell, following `CompositeCells.locate`
        (the cell on the upper side of the face). With ``comm`` the global cell
        values are the sum over the ranks.
        """
        return self.cells.deposit(
            points, charges, cut_cells=self, patches=patches, comm=comm
        )

    def gather(self, points: Any, values: Any) -> np.ndarray:
        """Read a cell field at markers in the fluid, zero in the body/outside."""
        return self.cells.gather(points, values, cut_cells=self)

    # Summary --------------------------------------------------------------#
    @property
    def total_fluid_volume(self) -> float:
        """Sum of `fluid_volume` over the leaf cells."""
        return float(np.sum(self.fluid_volume))

    @property
    def total_body_volume(self) -> float:
        """Sum of `body_volume` over the leaf cells."""
        return float(np.sum(self.body_volume))
