r"""The map of the flux surfaces of an axisymmetric equilibrium, without the magnetic axis.

`FluxSurfaceMap` takes $(s, \theta)$ to $(R, Z)$; `FluxSurfaceTorus` bends it into a torus
with the toroidal angle. It needs only the table of points $R(s_i, \theta_j)$,
$Z(s_i, \theta_j)$ on the surfaces, from any source; `FluxSurfaceMap.from_polarfeec` takes
them from a `polarfeec` equilibrium (GVEC, DESC, G-EQDSK or IMAS), the only place that
knows that package.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import cunumpy as xp
import numpy as np
import scipy
from methodcard import method

from patchwork.kernels.spline_map_eval import kernel as _spline_map_eval
from patchwork.maps.mapping import CoordinateMap, Torus, register_map
from patchwork.maps.polar_map import TURN, _in_turn, real_values

__all__ = ["FluxSurfaceMap", "FluxSurfaceTorus"]


def _cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The cross product of vectors of the plane on the last axis."""
    return first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]


def _span_values(knots: np.ndarray, span: int, x: np.ndarray) -> np.ndarray:
    """The four cubic B-splines nonzero in ``span`` at ``x``, ``(len(x), 4)``."""
    ndu = np.zeros((4, 4) + x.shape)
    left = np.zeros((4,) + x.shape)
    right = np.zeros((4,) + x.shape)
    ndu[0, 0] = 1.0
    for j in range(1, 4):
        left[j] = x - knots[span + 1 - j]
        right[j] = knots[span + j] - x
        saved = np.zeros_like(x)
        for r in range(j):
            denominator = right[r + 1] + left[j - r]
            ndu[j, r] = denominator
            temp = ndu[r, j - 1] / denominator
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved
    return np.stack([ndu[r, 3] for r in range(4)], axis=-1)


def _x_spans(knots: np.ndarray, num_basis: int) -> np.ndarray:
    """The cubic basis polynomials of every knot span of the first axis.

    Each span holds ``left, inverse_h`` and the four power coefficients of the
    four nonzero basis functions, 18 doubles in all.
    """
    num_spans = num_basis - 3
    nodes = np.array([0.125, 0.375, 0.625, 0.875])
    inverse_vandermonde = np.linalg.inv(np.vander(nodes, 4, increasing=True))
    spans = np.empty((num_spans, 18), dtype=float)
    for index in range(num_spans):
        span = 3 + index
        left = float(knots[span])
        width = float(knots[span + 1]) - left
        values = _span_values(knots, span, left + width * nodes)
        polynomials = (inverse_vandermonde @ values).T
        spans[index, 0] = left
        spans[index, 1] = 1.0 / width
        spans[index, 2:] = polynomials.reshape(-1)
    flat = np.ascontiguousarray(spans.reshape(-1))
    flat.flags.writeable = False
    return flat


def _x_lookup(
    knots: np.ndarray, num_basis: int, lower: float, upper: float
) -> tuple[np.ndarray, float]:
    """A uniform bin's first span, and the inverse of the bin width."""
    num_spans = num_basis - 3
    bins = max(64, 4 * num_spans)
    width = (upper - lower) / bins
    edges = lower + np.arange(bins) * width
    spans = np.searchsorted(knots, edges, side="right") - 1
    spans = np.clip(spans, 3, num_basis - 1) - 3
    lookup = np.ascontiguousarray(spans, dtype=np.int64)
    lookup.flags.writeable = False
    return lookup, 1.0 / width


@register_map("flux_surface_torus")
class FluxSurfaceTorus(Torus):
    """A 2D `FluxSurfaceMap` bent into a torus, with its field-line methods."""

    def field_line_pitch(
        self, field: Callable[..., Any], s: Any, angle: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """The pitch of the lines of ``field``, as on the poloidal map."""
        return self.inner.field_line_pitch(field, s, angle)  # type: ignore[attr-defined]

    def straight_field_lines(self, field: Callable[..., Any]) -> FluxSurfaceTorus:
        """The same surfaces with the straight field-line angle, on the torus."""
        return type(self)(
            self.inner.straight_field_lines(field)  # type: ignore[attr-defined]
        )


@method(
    equations={
        "surfaces": r"R(s, \theta) = \sum_{ij} R_{ij}\, B_i(s)\, P_j(\theta), \qquad Z(s, \theta) = \sum_{ij} Z_{ij}\, B_i(s)\, P_j(\theta), \qquad \psi(R(s, \theta), Z(s, \theta)) \approx \psi(s)",
        "determinant": r"\det DF = \partial_s R\, \partial_\theta Z - \partial_\theta R\, \partial_s Z\ [\times R \text{ on the torus}]",
        "torus": r"F(s, \theta, \varphi) = (R\cos\varphi,\ -R\sin\varphi,\ Z)",
    },
    assumptions=(
        "$B_i$ are cubic splines (not-a-knot) and $P_j$ periodic cubic splines that interpolate the table, so the map is $C^2$ and the flux is constant along $\\theta$ up to $O(h_s^4 + h_\\theta^4)$ between its points",
        "$s_i > 0$: the magnetic axis is left out by the small hole inside the first surface",
        "the label $s$ should grow linearly with the distance from the axis, as $\\sqrt{\\psi_N}$ does; in $\\psi_N$ itself $R$ and $Z$ have a square root at the axis",
        "nested surfaces inside the separatrix: no X-point and no open field lines",
    ),
    references=(
        "[D'haeseleer, Hitchon, Callen and Shohet, Flux Coordinates and Magnetic Field Structure, Springer (1991)](https://doi.org/10.1007/978-3-642-75595-8)",
    ),
)
@register_map("flux_surface")
class FluxSurfaceMap(CoordinateMap):
    r"""Nested flux surfaces as a mapped mesh: angular logical lines lie on the surfaces.

    The logical axes are the surface label $s \in [s_0, s_1]$ and the poloidal angle
    $\theta \in [0, 2\pi)$, counterclockwise in the $(R, Z)$ plane; `bounds` and
    ``periodic`` are what the hierarchy needs:

        mapping = FluxSurfaceMap(s, radius, height)
        mesh = AMRHierarchy((32, 64), mapping.bounds, periodic=mapping.periodic, map=mapping)

    The physical axes are $(R, Z)$ and the measure is $dR\,dZ$: the weight $R$ of the
    torus is the caller's, as for the `TokamakMap`. For the full torus, wrap the map in
    `FluxSurfaceTorus` (`Torus` with the field-line methods below); its third logical axis
    is the toroidal angle $\varphi \in [0, 2\pi)$, clockwise seen from above.

    Only $[s_0, s_1]$ is the domain, and `jacobian` refuses other labels. `physical` and
    `inverse` go on beyond it by scaling the nearest end surface about the centre of the
    first one, so that a point outside the last surface is found at $s > s_1$ and one in
    the hole at $0 \le s < s_0$. For that both end surfaces must be star-shaped about
    this centre.
    """

    table_after = 20_000

    #: Newton steps after which `inverse` gives up on a point.
    max_newton_steps = 50

    def _in_plane(
        self, logical: tuple[Any, ...], need_jacobian: bool = True
    ) -> tuple[Any, ...]:
        """The point and Jacobian of the spline at the logical points."""
        module = xp.get_array_module(*logical)
        values = [module.asarray(value, dtype=float) for value in logical[:2]]
        broadcast = module.broadcast_arrays(*values)
        shape = tuple(int(length) for length in broadcast[0].shape)
        positions = module.stack([broadcast[0].ravel(), broadcast[1].ravel()])
        positions = xp.kernels.as_kernel_array(positions, like=positions, dtype=float)
        count = positions.shape[1]
        point = module.empty((2, count), dtype=float)
        jacobian = module.empty((4, count) if need_jacobian else (4, 1), dtype=float)
        if count:
            on_gpu = bool(xp.is_gpu(positions))
            if on_gpu:
                coefficients, spans, lookup = self._device_copies.get(
                    "spline",
                    (self._coefficients, self._x_spans, self._lookup),
                )
            else:
                coefficients = self._coefficients
                spans = self._x_spans
                lookup = self._lookup
            _spline_map_eval(
                coefficients,
                spans,
                lookup,
                positions,
                point,
                jacobian,
                self._num_basis[0],
                self._num_basis[1],
                self._nspans,
                self._bins,
                int(need_jacobian),
                self._lower_x,
                self._upper_x,
                self._inverse_bin,
                self._angle_inverse_h,
                TURN,
                self._inverse_period,
                float(self.center[0]),
                float(self.center[1]),
            )
        return (
            point[0].reshape(shape),
            point[1].reshape(shape),
            jacobian.reshape((2, 2) + shape) if need_jacobian else None,
        )

    def _at(self, s: Any, angle: Any, order: tuple[int, int] = (0, 0)) -> np.ndarray:
        """The point $(R, Z)$ on the last axis, or its derivative of ``order``."""
        module = xp.get_array_module(s, angle)
        if order == (0, 0):
            radius, height, _ = self._in_plane((s, angle), False)
            return module.stack([radius, height], axis=-1)
        _, _, jacobian = self._in_plane((s, angle))
        if order == (1, 0):
            return module.stack([jacobian[0, 0], jacobian[1, 0]], axis=-1)
        if order == (0, 1):
            return module.stack([jacobian[0, 1], jacobian[1, 1]], axis=-1)
        raise ValueError(f"the flux-surface map has no derivative of order {order}")

    def __init__(self, labels: Any, radius: Any, height: Any) -> None:
        r"""The map through the points $(R, Z)$ of the surfaces.

        Args:
            labels: The labels $s_i$ of the surfaces, positive and increasing, at least 4.
            radius: $R(s_i, \theta_j)$, shape ``(len(labels), num_angle)``, on the angles
                $\theta_j = 2\pi j / n$, $j = 0, \dots, n - 1$ (without the end point).
            height: $Z(s_i, \theta_j)$, the same shape.
        """
        labels = real_values(np, labels)
        points = np.stack([real_values(np, radius), real_values(np, height)], axis=-1)
        if labels.ndim != 1 or points.shape[:-1] != (labels.size, *points.shape[1:-1]):
            raise ValueError(
                "radius and height need one row per label, got shapes "
                f"{labels.shape} and {points.shape[:-1]}"
            )
        if points.ndim != 3 or labels.size < 4 or points.shape[1] < 4:
            raise ValueError(
                "the map needs at least 4 surfaces and 4 angles, got the shape "
                f"{points.shape[:-1]}"
            )
        if not np.isfinite(labels).all() or not np.isfinite(points).all():
            raise ValueError("the labels and the points of the surfaces must be finite")
        if not labels[0] > 0.0 or not np.all(np.diff(labels) > 0.0):
            raise ValueError(
                "the labels must be positive and increasing: the magnetic axis (s = 0) "
                "is not part of the map, start at a small hole around it"
            )
        self.ndim = 2
        self.periodic = (False, True)
        self.kinks = ((), ())
        self.labels = labels
        #: The table of points, $R(s_i, \theta_j)$ and $Z(s_i, \theta_j)$.
        self.radius, self.height = points[..., 0].copy(), points[..., 1].copy()
        self._table = points.shape[:2]
        num_angle = points.shape[1]
        angles = TURN * np.arange(num_angle + 1) / num_angle
        closed = np.concatenate([points, points[:, :1]], axis=1)
        around = scipy.interpolate.make_interp_spline(
            angles, closed, k=3, axis=1, bc_type="periodic"
        )
        # the coefficients come with the interpolated axis first
        along = scipy.interpolate.make_interp_spline(
            labels, np.moveaxis(around.c, 0, 1), k=3, axis=0
        )
        coefficients = np.ascontiguousarray(along.c, dtype=float)
        self._coefficients = coefficients.reshape(-1)
        self._num_basis = (coefficients.shape[0], coefficients.shape[1])
        self._nspans = self._num_basis[0] - 3
        self._x_spans = _x_spans(along.t, self._num_basis[0])
        self._lower_x, self._upper_x = float(labels[0]), float(labels[-1])
        self._lookup, self._inverse_bin = _x_lookup(
            along.t, self._num_basis[0], self._lower_x, self._upper_x
        )
        self._bins = int(self._lookup.size)
        self._angle_inverse_h = num_angle / TURN
        self._inverse_period = 1.0 / TURN
        self._coefficients.flags.writeable = False
        self._device_copies = xp.memory.DeviceCopies()
        #: The centre $(R, Z)$ of the hole, about which the end surfaces are scaled.
        self.center = points[0].mean(axis=0)

        # the checks, on a grid finer than the table
        fine_s = np.interp(
            np.arange(4 * labels.size - 3) / 4.0, np.arange(labels.size), labels
        )
        fine_angle = TURN * np.arange(4 * num_angle + 1) / (4 * num_angle)
        grid_s, grid_angle = np.meshgrid(fine_s, fine_angle, indexing="ij")
        if not self._at(grid_s, grid_angle)[..., 0].min() > 0.0:
            raise ValueError("the surfaces must not reach the axis R = 0")
        determinant = _cross(
            self._at(grid_s, grid_angle, (1, 0)), self._at(grid_s, grid_angle, (0, 1))
        )
        if np.all(determinant < 0.0):
            raise ValueError(
                "the angle runs clockwise in the (R, Z) plane, which makes the map "
                "left-handed: reverse the order of the angles of radius and height"
            )
        if not np.all(determinant > 0.0):
            raise ValueError(
                "the surfaces are not nested: det DF changes its sign between them"
            )
        # the polar angle about the centre along both end surfaces, for the inverse
        self._polar = []
        for end in (labels[0], labels[-1]):
            ray = self._at(np.full_like(fine_angle, end), fine_angle) - self.center
            polar = np.unwrap(np.arctan2(ray[:, 1], ray[:, 0]))
            if not np.all(np.diff(polar) > 0.0) or not np.isclose(
                polar[-1] - polar[0], TURN
            ):
                raise ValueError(
                    "the first and the last surface must be star-shaped about the "
                    "centre of the first one"
                )
            self._polar.append(polar)
        self._fine_angle = fine_angle
        # the points Newton's method starts from
        self._start = np.stack(
            [grid_s[:, :-1].ravel(), grid_angle[:, :-1].ravel()], axis=-1
        )
        self._tree = scipy.spatial.KDTree(self._at(*self._start.T))

    @classmethod
    def from_polarfeec(
        cls,
        equilibrium: Any,
        labels: Any = None,
        num_angle: int = 256,
    ) -> FluxSurfaceMap:
        r"""The map of the flux surfaces of a `polarfeec` equilibrium.

        The label is polarfeec's $\rho$, the square root of the normalised toroidal flux, and
        the angle is polarfeec's (for a G-EQDSK or IMAS tokamak that of PEST), reversed where it
        runs clockwise. $\rho = 1$ is the last surface of the equilibrium; for a tokamak file
        that is just inside the separatrix ($\psi_N = 0.99$ by default). G-EQDSK and IMAS files
        need a polarfeec with its tokamak import (the merge request polarfeec.jl!104; its main
        branch reads GVEC and DESC files only until then).

        Along an angular line of the default table $\psi_N$ varies by $7 \cdot 10^{-6}$ at most for
        Solov'ev's equilibrium read from a G-EQDSK file. For a measured equilibrium on a
        101 x 101 grid it varies by $6 \cdot 10^{-4}$ at the edge and $4 \cdot 10^{-5}$ for $\rho < 0.9$,
        which is the fit of polarfeec's import: a finer table does not reduce it.

        Args:
            equilibrium: A ``polarfeec.Equilibrium``, or the path of a file or folder that
                ``polarfeec.load_equilibrium`` reads (this needs polarfeec). It must be
                axisymmetric.
            labels: The $\rho$ of the surfaces of the table, in $(0, 1]$; by default 65
                equidistant ones from 0.1, the edge of the hole, to 1.
            num_angle: The number of angles of the table.
        """
        if isinstance(equilibrium, (str, os.PathLike)):
            try:
                import polarfeec  # type: ignore[import-not-found]
            except ImportError as error:
                raise ImportError(
                    "reading an equilibrium file needs polarfeec: uv pip install "
                    '"polarfeec @ git+https://gitlab.mpcdf.mpg.de/polarplasma/'
                    'polarfeec.jl#subdirectory=python"'
                ) from error
            try:
                equilibrium = polarfeec.load_equilibrium(equilibrium)
            except Exception as error:
                # polarfeec lists the formats it knows when it does not know a file
                if "cannot tell which code" in str(error) and "IMAS" not in str(error):
                    raise ValueError(
                        f"this polarfeec cannot read {os.fspath(equilibrium)!r}: G-EQDSK and "
                        "IMAS files need its tokamak import, which its main branch does not "
                        "have before the merge request polarfeec.jl!104"
                    ) from error
                raise
        rho = np.linspace(0.1, 1.0, 65) if labels is None else real_values(np, labels)
        if (
            rho.ndim != 1
            or rho.size < 4
            or num_angle < 4
            or num_angle != int(num_angle)
        ):
            raise ValueError(
                "the table needs at least 4 labels in one array and a whole number of at "
                f"least 4 angles, got labels of shape {rho.shape} and {num_angle} angles"
            )
        logical = np.zeros((rho.size, int(num_angle), 3))
        logical[..., 0] = rho[:, None]
        logical[..., 1] = np.arange(int(num_angle)) / int(num_angle)  # in turns
        x, y, height = np.moveaxis(equilibrium.to_cartesian(logical), -1, 0)
        radius = np.hypot(x, y)
        turned = logical[-1].copy()
        turned[:, 2] = 0.37  # another poloidal plane, at no symmetry of a stellarator
        x, y, other = equilibrium.to_cartesian(turned).T
        gap = np.hypot(np.hypot(x, y) - radius[-1], other - height[-1])
        if np.max(gap) > 1e-6 * np.ptp(radius[-1]):
            raise ValueError(
                "the equilibrium is not axisymmetric: its flux surfaces have no "
                "single cross-section"
            )
        # the area the last surface encloses is negative when the angle runs clockwise
        area = np.sum(radius[-1] * (np.roll(height[-1], -1) - np.roll(height[-1], 1)))
        if area < 0.0:
            radius, height = (
                np.roll(values[:, ::-1], 1, axis=1) for values in (radius, height)
            )
        return cls(rho, radius, height)

    def _inside(self, s: Any) -> Any:
        """The labels, those within round-off of an end moved onto it; others are refused."""
        module = xp.get_array_module(s)
        s = real_values(module, s)
        low, high = self.labels[0], self.labels[-1]
        slack = 1e-9 * (high - low)
        if bool(module.any(s < low - slack)) or bool(module.any(s > high + slack)):
            raise ValueError(
                f"the map has flux surfaces for s in [{low:g}, {high:g}] only: the "
                "bounds of a hierarchy must lie within its bounds"
            )
        return module.clip(s, low, high)

    # Magnetic field lines -------------------------------------------------------------#
    def field_line_pitch(
        self, field: Callable[..., Any], s: Any, angle: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""$d\theta/d\varphi$ and $d\varphi/d\ell$ of the lines of an axisymmetric field.

        ``field(R, Z)`` gives $(B_R, B_\varphi, B_Z)$, with $B_\varphi$ along the $\varphi$ of the 3D
        map, clockwise seen from above. $\ell$ is the length along $\mathbf B$. A field without
        a toroidal part somewhere, or one that crosses the surfaces, is refused.
        """
        s, angle = np.broadcast_arrays(self._inside(s), real_values(np, angle))
        radius, height = np.moveaxis(self._at(s, angle), -1, 0)
        given = field(radius, height)
        if len(given) != 3:
            raise ValueError("the magnetic field has the components (B_R, B_phi, B_Z)")
        parts = [np.broadcast_to(real_values(np, b), s.shape) for b in given]
        if not all(np.isfinite(b).all() for b in parts):
            raise ValueError("the magnetic field must be finite on the whole map")
        strength = np.sqrt(sum(b * b for b in parts))
        around = parts[1]
        if not (np.all(around > 1e-6 * strength) or np.all(around < -1e-6 * strength)):
            raise ValueError(
                "the magnetic field has no toroidal part, or one of both signs: its lines "
                "do not lead from one poloidal plane to the next"
            )
        plane = np.stack([parts[0], parts[2]], axis=-1)
        along_s, along_angle = self._at(s, angle, (1, 0)), self._at(s, angle, (0, 1))
        normal = _cross(plane, along_angle) / np.hypot(*np.moveaxis(along_angle, -1, 0))
        if np.max(np.abs(normal) / strength) > 1e-3:
            raise ValueError(
                "the magnetic field crosses the surfaces of the map: its part normal to them "
                f"is up to {np.max(np.abs(normal) / strength):.1e} of the field"
            )
        turning = around / radius
        pitch = _cross(along_s, plane) / _cross(along_s, along_angle) / turning
        return pitch, turning / strength

    def straight_field_lines(self, field: Callable[..., Any]) -> FluxSurfaceMap:
        r"""The same surfaces with the angle in which the lines of ``field`` are straight.

        The new angle $\vartheta(s, \theta)$ grows evenly with $\varphi$ along a line, starts
        at the same points $\theta = 0$, and has $d\vartheta/d\varphi = \iota(s)$. ``field`` is
        that of `field_line_pitch`. Its poloidal part must not vanish on a surface.
        """
        shape = self._table
        fine = 4 * shape[1]
        angles = TURN * np.arange(fine) / fine
        grid = np.meshgrid(self.labels, angles, indexing="ij")
        pitch, _ = self.field_line_pitch(field, *grid)
        size = np.abs(pitch).min(axis=1)
        if np.any(np.ptp(np.sign(pitch), axis=1)) or np.any(size < 1e-9):
            raise ValueError(
                "the poloidal field vanishes on a surface: a line there does not go around, "
                "so there is no straight angle"
            )
        rate = 1.0 / pitch
        rate /= rate.mean(axis=1, keepdims=True)
        points = np.empty((*shape, 2))
        even = TURN * np.arange(shape[1]) / shape[1]
        closed = np.append(angles, TURN)
        for row, values in enumerate(rate):
            slope = scipy.interpolate.make_interp_spline(
                closed, np.append(values, values[0]), k=3, bc_type="periodic"
            )
            slope.extrapolate = True  # the round-off of an end point is not outside
            new = slope.antiderivative()
            start = float(new(0.0))  # it is counted from the first knot
            total = float(new(TURN)) - start
            old = np.interp(even, (new(closed) - start) * TURN / total, closed)
            for _ in range(6):  # Newton's method from an error of the spacing squared
                miss = (new(old) - start) * TURN / total - even
                old = old - miss / slope(old)
            points[row] = self._at(np.full_like(old, self.labels[row]), old)
        return type(self)(self.labels, points[..., 0], points[..., 1])

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:  # type: ignore[override]
        r"""The logical box of the map: $[s_0, s_1] \times [0, 2\pi]\,[\times [0, 2\pi]]$."""
        ends = (float(self.labels[0]), float(self.labels[-1]))
        return (ends, (0.0, TURN))

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""$(R, Z)$ of the logical points."""
        radius, height, _ = self._in_plane(logical, False)
        return radius, height

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The analytic derivatives of the splines."""
        module = xp.get_array_module(*logical)
        s = self._inside(logical[0])
        angle = real_values(module, logical[1])
        _, _, jacobian = self._in_plane((s, angle))
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> Any:
        r"""$\partial_s R\,\partial_\theta Z - \partial_\theta R\,\partial_s Z$."""
        module = xp.get_array_module(*logical)
        s = self._inside(logical[0])
        angle = real_values(module, logical[1])
        _, _, jacobian = self._in_plane((s, angle))
        return jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]

    def _along_ray(self, ray: np.ndarray, end: int) -> tuple[np.ndarray, ...]:
        """Where rays from the centre cross an end surface.

        Returns the angle there, the distance of the surface from the centre and the length
        of the ray.
        """
        polar = self._polar[end]
        direction = np.arctan2(ray[:, 1], ray[:, 0])
        direction = polar[0] + _in_turn(np, direction - polar[0])
        angle = np.interp(direction, polar, self._fine_angle)
        s = np.full_like(angle, self.labels[end])
        length = np.hypot(ray[:, 0], ray[:, 1])
        unit = ray / np.where(length > 0.0, length, 1.0)[:, None]
        unit[length == 0.0] = np.cos(polar[0]), np.sin(polar[0])
        for _ in range(4):  # from an error of the fine grid's spacing squared
            radius, height, jacobian = self._in_plane((s, angle))
            edge = np.stack([radius, height], axis=-1) - self.center
            around = np.stack([jacobian[0, 1], jacobian[1, 1]], axis=-1)
            angle = angle - _cross(unit, edge) / _cross(unit, around)
        radius, height, _ = self._in_plane((s, angle))
        edge = np.stack([radius, height], axis=-1) - self.center
        return angle, np.hypot(edge[:, 0], edge[:, 1]), length

    def _newton(self, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The logical points of ``target``, ``(points, 2)``, between the end surfaces."""
        low, high = self.labels[0], self.labels[-1]
        s, angle = self._start[self._tree.query(target)[1]].T.copy()
        active = np.arange(s.size)
        for _ in range(self.max_newton_steps):
            if not active.size:
                break
            here = s[active], angle[active]
            radius, height, jacobian = self._in_plane(here)
            here_points = np.stack([radius, height], axis=-1)
            miss = target[active] - here_points
            along_s = np.stack([jacobian[0, 0], jacobian[1, 0]], axis=-1)
            along_angle = np.stack([jacobian[0, 1], jacobian[1, 1]], axis=-1)
            determinant = _cross(along_s, along_angle)
            new = np.clip(here[0] + _cross(miss, along_angle) / determinant, low, high)
            turn = np.clip(_cross(along_s, miss) / determinant, -0.5, 0.5)
            s[active], angle[active] = new, here[1] + turn
            # quadratic convergence: after a step this small only round-off is left
            moved = np.abs(new - here[0]) / (high - low) + np.abs(turn)
            active = active[moved > 1e-9]
        if active.size:
            raise RuntimeError(
                f"the inverse of the flux-surface map did not converge for {active.size} "
                f"points, the first at (R, Z) = {tuple(target[active[0]].tolist())}"
            )
        return s, angle

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The logical points, by Newton's method from the nearest point of a table.

        A point beyond the last surface gets $s > s_1$ and one in the hole $s < s_0$, on the
        ray through the centre. A point that is not finite gives NaN. The result of a point
        does not depend on the others of the call.
        """
        coordinates = np.broadcast_arrays(*(real_values(np, v) for v in physical))
        radius, height = coordinates
        target = np.stack([radius.ravel(), height.ravel()], axis=-1)
        s, angle = np.full((2, target.shape[0]), np.nan)
        finite = np.isfinite(target).all(axis=1)
        inside = finite.copy()
        ray = target[finite] - self.center
        # the round-off of the coordinates of a point on an end surface
        noise = 1e-15 * np.abs(self.center).sum()
        for end, sign in ((0, -1.0), (-1, 1.0)):
            around, distance, length = self._along_ray(ray, end)
            beyond = sign * (length - distance) > 1e-12 * distance + noise
            index = np.flatnonzero(finite)[beyond]
            s[index] = self.labels[end] * (length / distance)[beyond]
            angle[index] = around[beyond]
            inside[index] = False
        index = np.flatnonzero(inside)
        s[index], angle[index] = self._newton(target[index])
        angle = np.where(np.isnan(angle), angle, _in_turn(np, angle))
        s, angle = s.reshape(radius.shape), angle.reshape(radius.shape)
        return s, angle
