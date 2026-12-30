r"""A generic bicubic table of any 2D coordinate map, with compiled evaluations.

`TableMap` samples a map's `physical` alone on a uniform logical grid, one
bicubic polynomial of $F$ per cell, and evaluates $F$, $DF$, $DF^{-1}$ and the
inverse from that table. The cell edges must include the map's kinks, so each
polynomial stays on one smooth side of them. The inverse starts Newton's
method from a lookup grid over the physical box; no search tree is needed at
call time. NumPy, C++ and CUDA versions of the kernels live in
`patchwork.kernels.map_table_*`, and the shared device functions are in
`patchwork.maps.table.hpp` so other packages can include them.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np
from scipy.spatial import KDTree

from patchwork.kernels.map_table_eval import kernel as _map_table_eval
from patchwork.kernels.map_table_geometry import kernel as _map_table_geometry
from patchwork.kernels.map_table_inverse import kernel as _map_table_inverse
from patchwork.kernels.map_table_inverse_jacobian import (
    kernel as _map_table_inverse_jacobian,
)
from patchwork.kernels.map_table_pullback import kernel as _map_table_pullback
from patchwork.maps.mapping import (
    CoordinateMap,
    _declared_bounds,
    _declared_kinks,
    _declared_periodic,
    register_map,
)

#: The nodes of the cubic interpolation inside each cell. They stay just inside
#: the cell faces so a map evaluated on a kink is taken on the cell's side.
_SAMPLE_NODES = np.array([1.0e-9, 0.25, 0.75, 1.0 - 1.0e-9])
#: The value and slope at both ends of a cell, ``(f(0), f'(0), f(1), f'(1))``, from the
#: coefficients of its cubic, and the coefficients from them (Hermite).
_ENDS = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]], dtype=float)
_HERMITE = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [-3, -2, 3, -1], [2, 1, -2, 1]], dtype=float
)


def _join_cells(
    coefficients: np.ndarray, axis: int, faces: np.ndarray, seam: bool
) -> np.ndarray:
    """The cubics along ``axis`` with one value and one slope at each of ``faces``.

    ``coefficients`` is ``(nx, ny, 4, 4, 2)``. The two cells of face ``f`` (between the
    cells ``f - 1`` and ``f``) take the mean of their values and slopes there; at the
    periodic ``seam`` only the slopes, since the coordinates may differ by a period. The
    errors of the two slopes have opposite signs, so the mean is the better one.
    """
    ends = np.moveaxis(coefficients, (axis, 2 + axis), (0, -1)) @ _ENDS.T
    before, after = ends[faces - 1], ends[faces]
    value = 0.5 * (before[..., 2] + after[..., 0])
    slope = 0.5 * (before[..., 3] + after[..., 1])
    ends[faces - 1, ..., 2], ends[faces, ..., 0] = value, value
    ends[faces - 1, ..., 3], ends[faces, ..., 1] = slope, slope
    if seam:
        slope = 0.5 * (ends[-1, ..., 3] + ends[0, ..., 1])
        ends[-1, ..., 3], ends[0, ..., 1] = slope, slope
    return np.moveaxis(ends @ _HERMITE.T, (0, -1), (axis, 2 + axis))


def _cells_of(cells: int | tuple[int, int]) -> tuple[int, int]:
    """Validate and return the table cell counts."""
    if isinstance(cells, int):
        cells = (cells, cells)
    if len(cells) != 2:
        raise ValueError(f"a 2D table needs two cell counts, got {cells!r}")
    first, second = (int(count) for count in cells)
    if first < 1 or second < 1 or first != cells[0] or second != cells[1]:
        raise ValueError(
            f"the table cell counts must be positive integers, got {cells!r}"
        )
    return first, second


@register_map("table")
class TableMap(CoordinateMap):
    r"""A 2D map stored as one bicubic polynomial of $F$ per cell.

    $F$ and $DF$ are continuous over the cell faces, except across the kinks: a solver
    that iterates over $DF$ converges to round-off also where its points cross a face.

    The table is built deterministically from `physical` alone on a uniform
    grid of ``cells`` cells over ``bounds``. A `CoordinateMap` source gives its
    ``bounds``, ``periodic``, ``kinks`` and ``singular_corners`` by default; a
    plain callable needs explicit ``bounds``. Kink lines must be cell faces.
    The table is immutable and all caches are private, so a solver's layout
    signature does not change when the lookup grid or device copies are used.

    Args:
        source: A `CoordinateMap` or a callable taking a tuple of two logical
            arrays (broadcasting) and returning the two physical coordinates.
        cells: The number of table cells per axis, an integer or a pair.
        bounds: The logical box; defaults to that of a `CoordinateMap` source.
        periodic: The periodic logical axes; defaults to the source's.
        kinks: The kink lines of each logical axis; defaults to the source's.
        singular_corners: Whether the four corners of the box are degenerate;
            defaults to the source's.
        lookup_size: Side of the square lookup grid over the physical box, whose
            nearest table sample starts Newton's method for `inverse`.
    """

    ndim = 2
    #: Newton iterations after which the table inverse reports a point failed.
    max_newton_steps = 30

    def _build_table(self, physical: Any) -> np.ndarray:
        """Sample ``physical`` once per cell and fit the bicubic coefficients."""
        nx, ny = self._cells
        (x0, x1), (y0, y1) = self._bounds
        hx, hy = (x1 - x0) / nx, (y1 - y0) / ny
        nodes = _SAMPLE_NODES
        qx = x0 + hx * (np.arange(nx)[:, None, None, None] + nodes[None, :, None, None])
        qy = y0 + hy * (np.arange(ny)[None, None, :, None] + nodes[None, None, None, :])
        qx, qy = np.broadcast_arrays(qx, qy)
        values = physical((qx, qy))
        if len(values) != 2:
            raise ValueError(
                f"the physical map returned {len(values)} coordinates instead of 2"
            )
        shape = (nx, 4, ny, 4)
        stacked = np.stack(
            [
                np.broadcast_to(np.asarray(value, dtype=float), shape)
                for value in values
            ],
            axis=-1,
        )
        if not np.isfinite(stacked).all():
            raise ValueError("the physical map is not finite on the table")
        vandermonde = np.linalg.inv(np.vander(nodes, 4, increasing=True))
        coefficients = np.einsum(
            "pi,qj,aibjc->abpqc", vandermonde, vandermonde, stacked, optimize=True
        )
        # The polynomials of neighbouring cells differ by the interpolation error, so DF
        # would jump at the cell faces: they are joined there, except at the kinks.
        for axis, cells in enumerate(self._cells):
            lower, upper = self._bounds[axis]
            kinks = {
                round((line - lower) / (upper - lower) * cells) % cells
                for line in self._kinks[axis]
            }
            faces = np.array(
                [face for face in range(1, cells) if face not in kinks], dtype=np.int64
            )
            seam = self._periodic[axis] and 0 not in kinks
            coefficients = _join_cells(coefficients, axis, faces, seam)
        flat = np.ascontiguousarray(coefficients, dtype=np.float64).reshape(-1)
        if not np.isfinite(flat).all():
            raise ValueError("the table coefficients are not finite")
        flat.setflags(write=False)
        return flat

    def _build_lookup(
        self, physical: Any
    ) -> tuple[tuple[float, float], tuple[float, float], np.ndarray]:
        """Sample the map and build the nearest-table-sample guess grid."""
        nx, ny = self._cells
        (x0, x1), (y0, y1) = self._bounds
        axes = []
        for axis, (lower, upper, count) in enumerate(((x0, x1, nx), (y0, y1, ny))):
            levels = np.linspace(lower, upper, 2 * count + 1)
            lines = [line for line in self._kinks[axis] if lower < line < upper]
            if lines:
                levels = np.unique(np.concatenate([levels, np.asarray(lines)]))
            axes.append(levels)
        logical_x, logical_y = np.meshgrid(axes[0], axes[1], indexing="ij")
        values = physical((logical_x, logical_y))
        if len(values) != 2:
            raise ValueError(
                f"the physical map returned {len(values)} coordinates instead of 2"
            )
        sample_physical = np.stack(
            [
                np.broadcast_to(np.asarray(value, dtype=float), logical_x.shape)
                for value in values
            ],
            axis=-1,
        ).reshape(-1, 2)
        if not np.isfinite(sample_physical).all():
            raise ValueError("the physical map is not finite on the table")
        lower_physical = sample_physical.min(axis=0)
        upper_physical = sample_physical.max(axis=0)
        span = upper_physical - lower_physical
        if np.any(span <= 0.0):
            raise ValueError("the physical map has zero extent on the table")
        margin = 1.0e-9 * np.maximum(1.0, span)
        lower_physical = lower_physical - margin
        upper_physical = upper_physical + margin
        size = self._lookup_size
        inverse = size / (upper_physical - lower_physical)
        grid_axes = [
            lower_physical[axis] + (np.arange(size) + 0.5) / inverse[axis]
            for axis in range(2)
        ]
        grid_x, grid_y = np.meshgrid(*grid_axes, indexing="ij")
        targets = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)
        # The boundary samples set the physical box, but the guesses stay inside
        # it: a singular corner, where DF vanishes, makes a poor Newton start.
        interior = (
            (logical_x > x0) & (logical_x < x1) & (logical_y > y0) & (logical_y < y1)
        ).ravel()
        tree = KDTree(sample_physical[interior])
        _, nearest = tree.query(targets)
        logical_samples = np.stack(
            [logical_x.ravel()[interior], logical_y.ravel()[interior]], axis=1
        )
        lower = np.asarray([x0, y0], dtype=float)
        spacing = np.asarray([(x1 - x0) / nx, (y1 - y0) / ny], dtype=float)
        cell_coordinates = (logical_samples - lower) / spacing
        guess = np.ascontiguousarray(cell_coordinates[nearest], dtype=np.float64)
        guess.setflags(write=False)
        return (
            (float(lower_physical[0]), float(lower_physical[1])),
            (float(inverse[0]), float(inverse[1])),
            guess.reshape(-1),
        )

    def __init__(
        self,
        source: Any,
        cells: int | tuple[int, int] = (128, 256),
        *,
        bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
        periodic: tuple[bool, bool] | None = None,
        kinks: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
        singular_corners: bool | None = None,
        lookup_size: int = 256,
    ) -> None:
        """Build the table and the lookup grid from ``source``."""
        if isinstance(source, CoordinateMap):
            if source.ndim != 2:
                raise ValueError(
                    f"the table map is 2D, got a {source.ndim}D coordinate map"
                )
            physical = source.physical
            default_bounds = _declared_bounds(source, 2)
            default_periodic = _declared_periodic(source, 2)
            default_kinks = _declared_kinks(source, 2)
            default_singular = bool(getattr(source, "singular_corners", False))
        elif callable(source):
            physical = source
            default_bounds = None
            default_periodic = (False, False)
            default_kinks = ((), ())
            default_singular = False
        else:
            raise TypeError(
                "the table map takes a CoordinateMap or a physical callable, got "
                f"{type(source).__name__}"
            )
        if bounds is None:
            if default_bounds is None:
                raise ValueError("the table map from a callable needs bounds")
            resolved_bounds = default_bounds
        else:
            resolved_bounds = bounds
        if len(resolved_bounds) != 2:
            raise ValueError("the table map needs two logical bounds pairs")
        box_pairs: list[tuple[float, float]] = []
        for pair in resolved_bounds:
            values = tuple(float(value) for value in pair)
            if len(values) != 2 or values[1] <= values[0]:
                raise ValueError(
                    f"the table bounds must be increasing pairs, got {resolved_bounds!r}"
                )
            box_pairs.append((values[0], values[1]))
        box = tuple(box_pairs)
        if not np.isfinite(box).all():
            raise ValueError("the table bounds must be finite")

        resolved_periodic = default_periodic if periodic is None else periodic
        if len(resolved_periodic) != 2:
            raise ValueError("the table map needs two periodic flags")
        flags = tuple(bool(flag) for flag in resolved_periodic)

        resolved_kinks = default_kinks if kinks is None else kinks
        if not resolved_kinks:
            resolved_kinks = ((), ())
        if len(resolved_kinks) != 2:
            raise ValueError("the table map needs two kink lists")
        lines = tuple(
            tuple(sorted({float(line) for line in axis_lines}))
            for axis_lines in resolved_kinks
        )
        if singular_corners is None:
            singular_corners = default_singular
        if int(lookup_size) != lookup_size or int(lookup_size) < 1:
            raise ValueError(
                f"lookup_size must be a positive integer, got {lookup_size!r}"
            )
        self._bounds: tuple[tuple[float, float], tuple[float, float]] = (
            box[0],
            box[1],
        )
        self._periodic: tuple[bool, bool] = (flags[0], flags[1])
        self._kinks = lines
        self._singular_corners = bool(singular_corners)
        self._cells = _cells_of(cells)
        self._lookup_size = int(lookup_size)

        # Kinks must be cell faces, as in a hierarchy's map check.
        for axis, axis_lines in enumerate(self._kinks):
            lower, upper = self._bounds[axis]
            cells_axis = self._cells[axis]
            for line in axis_lines:
                if line < lower or line > upper:
                    raise ValueError(
                        f"the map has a kink at {line:g} on axis {axis}, outside "
                        f"the table bounds [{lower:g}, {upper:g}]"
                    )
                position = (line - lower) / (upper - lower) * cells_axis
                if abs(position - round(position)) > 1.0e-9:
                    raise ValueError(
                        f"the map has a kink at {line:g} on axis {axis}, which is "
                        f"not a cell face of the {cells_axis} table cells"
                    )

        self._table = self._build_table(physical)
        self._lookup_lower, self._lookup_inverse, self._guess = self._build_lookup(
            physical
        )
        self._device_copies = xp.memory.DeviceCopies()

    def parameters(self) -> dict[str, Any]:
        """The table itself and its lookup grid: the source is not needed again."""
        return {
            "table": self._table,
            "guess": self._guess,
            "lookup_lower": self._lookup_lower,
            "lookup_inverse": self._lookup_inverse,
            "lookup_size": self._lookup_size,
            "cells": self._cells,
            "bounds": self._bounds,
            "periodic": self._periodic,
            "kinks": self._kinks,
            "singular_corners": self._singular_corners,
        }

    @classmethod
    def from_parameters(cls, parameters: dict[str, Any]) -> TableMap:
        """The table with these `parameters`, without sampling a map again."""
        new = cls.__new__(cls)
        for name, value in parameters.items():
            if name in ("table", "guess"):
                value = np.ascontiguousarray(value, dtype=np.float64)
                value.setflags(write=False)
            setattr(new, f"_{name}", value)
        nx, ny = new._cells
        sizes = (new._table.size, new._guess.size)
        if sizes != (32 * nx * ny, 2 * new._lookup_size**2):
            raise ValueError(
                f"the coefficients of a table of {nx} x {ny} cells are incomplete"
            )
        new._device_copies = xp.memory.DeviceCopies()
        return new

    @property
    def bounds(self) -> tuple[tuple[float, float], ...]:  # type: ignore[override]
        """The logical box of the table."""
        return self._bounds

    @property
    def periodic(self) -> tuple[bool, ...]:  # type: ignore[override]
        """The periodic logical axes."""
        return self._periodic

    @property
    def kinks(self) -> tuple[tuple[float, ...], ...]:  # type: ignore[override]
        """The kink lines on each logical axis, all cell faces."""
        return self._kinks

    @property
    def singular_corners(self) -> bool:  # type: ignore[override]
        """Whether the four corners of the logical box are degenerate."""
        return self._singular_corners

    @property
    def cells(self) -> tuple[int, int]:
        """The number of table cells per logical axis."""
        return self._cells

    @property
    def table(self) -> np.ndarray:
        """The coefficients, ``(nx, ny, 4, 4, 2)``, read-only."""
        view = self._table.reshape(self._cells + (4, 4, 2))
        view.setflags(write=False)
        return view

    @property
    def lookup_size(self) -> int:
        """The side of the lookup grid that starts Newton's method."""
        return self._lookup_size

    def _arrays(
        self, logical: tuple[Any, ...]
    ) -> tuple[Any, Any, tuple[int, ...], bool]:
        """The module, ``(2, N)`` positions, the broadcast shape and the GPU flag."""
        if len(logical) != 2:
            raise ValueError(
                f"a 2D table map takes two coordinates, got {len(logical)}"
            )
        module = xp.get_array_module(*logical)
        values = [module.asarray(value, dtype=float) for value in logical]
        broadcast = module.broadcast_arrays(*values)
        shape = tuple(int(length) for length in broadcast[0].shape)
        positions = module.stack([value.ravel() for value in broadcast])
        positions = xp.kernels.as_kernel_array(positions, like=positions, dtype=float)
        on_gpu = bool(xp.is_gpu(positions))
        return module, positions, shape, on_gpu

    def _geometry_args(self) -> tuple[Any, ...]:
        """The scalars shared by the compiled table kernels."""
        x_lo, x_hi = self._bounds[0]
        y_lo, y_hi = self._bounds[1]
        nx, ny = self._cells
        return (
            nx,
            ny,
            float(x_lo),
            float(y_lo),
            float(nx / (x_hi - x_lo)),
            float(ny / (y_hi - y_lo)),
            int(self._periodic[0]),
            int(self._periodic[1]),
        )

    def _device_table(self, on_gpu: bool) -> Any:
        """The table on the side of the call."""
        if not on_gpu:
            return self._table
        return self._device_copies.get("table", self._table)

    def _device_guess(self, on_gpu: bool) -> Any:
        """The lookup guess grid on the side of the call."""
        if not on_gpu:
            return self._guess
        return self._device_copies.get("guess", self._guess)

    def _evaluate(self, logical: tuple[Any, ...]) -> tuple[Any, Any, tuple[int, ...]]:
        """Evaluate F and DF at logical points: values ``(2, N)``, J ``(4, N)``."""
        module, positions, shape, on_gpu = self._arrays(logical)
        count = positions.shape[1]
        values = module.empty((2, count), dtype=float)
        jacobian = module.empty((4, count), dtype=float)
        if count:
            nx, ny, x_lo, y_lo, inv_x, inv_y, periodic_x, periodic_y = (
                self._geometry_args()
            )
            _map_table_eval(
                self._device_table(on_gpu),
                positions,
                values,
                jacobian,
                nx,
                ny,
                x_lo,
                y_lo,
                inv_x,
                inv_y,
                periodic_x,
                periodic_y,
            )
        return values, jacobian, shape

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The physical coordinates of the logical points, interpolated from the table."""
        values, _, shape = self._evaluate(logical)
        return tuple(values[axis].reshape(shape) for axis in range(2))

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ at the logical points from the table: ``(2, 2) + shape``."""
        _, jacobian, shape = self._evaluate(logical)
        return jacobian.reshape((2, 2) + shape)

    def inverse_jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF^{-1}$ at the logical points from the table: ``(2, 2) + shape``."""
        module, positions, shape, on_gpu = self._arrays(logical)
        count = positions.shape[1]
        inverse = module.empty((4, count), dtype=float)
        if count:
            nx, ny, x_lo, y_lo, inv_x, inv_y, periodic_x, periodic_y = (
                self._geometry_args()
            )
            _map_table_inverse_jacobian(
                self._device_table(on_gpu),
                positions,
                inverse,
                nx,
                ny,
                x_lo,
                y_lo,
                inv_x,
                inv_y,
                periodic_x,
                periodic_y,
            )
        return inverse.reshape((2, 2) + shape)

    def _derived(self, logical: tuple[Any, ...]) -> tuple[Any, Any, tuple[int, ...]]:
        """Evaluate det, metric, inverse metric and cofactor in one table pass."""
        module, positions, shape, on_gpu = self._arrays(logical)
        count = positions.shape[1]
        packed = module.empty((11, count), dtype=float)
        if count:
            nx, ny, x_lo, y_lo, inv_x, inv_y, periodic_x, periodic_y = (
                self._geometry_args()
            )
            _map_table_geometry(
                self._device_table(on_gpu),
                positions,
                packed,
                nx,
                ny,
                x_lo,
                y_lo,
                inv_x,
                inv_y,
                periodic_x,
                periodic_y,
            )
        return module, packed, shape

    def geometry(
        self,
        logical: tuple[Any, ...],
        *,
        metric: bool = True,
        inverse_metric: bool = True,
        cofactor: bool = True,
    ) -> tuple[Any, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        r"""$\det DF$, the metric $G = DF^\top DF$, $G^{-1}$ and $\mathrm{cof}(DF)$.

        All come from one pass over the table; ``None`` stands for what was not
        asked. The shapes are ``shape`` for the determinant and
        ``(2, 2) + shape`` for the matrices.
        """
        module, packed, shape = self._derived(logical)
        rows = packed.reshape((11,) + shape)
        metric_values = (
            module.stack(
                [
                    module.stack([rows[1], rows[2]], axis=0),
                    module.stack([rows[2], rows[3]], axis=0),
                ],
                axis=0,
            )
            if metric
            else None
        )
        inverse_values = (
            module.stack(
                [
                    module.stack([rows[4], rows[5]], axis=0),
                    module.stack([rows[5], rows[6]], axis=0),
                ],
                axis=0,
            )
            if inverse_metric
            else None
        )
        cofactor_values = rows[7:11].reshape((2, 2) + shape) if cofactor else None
        return rows[0], metric_values, inverse_values, cofactor_values

    def det(self, logical: tuple[Any, ...]) -> Any:
        r"""$\det DF$ at the logical points from the table."""
        _, packed, shape = self._derived(logical)
        return packed[0].reshape(shape)

    def metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The metric tensor $G = DF^\top DF$ from the table, ``(2, 2) + shape``."""
        module, packed, shape = self._derived(logical)
        rows = packed.reshape((11,) + shape)
        return module.stack(
            [
                module.stack([rows[1], rows[2]], axis=0),
                module.stack([rows[2], rows[3]], axis=0),
            ],
            axis=0,
        )

    def inverse_metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$G^{-1}$ at the logical points from the table, ``(2, 2) + shape``."""
        module, packed, shape = self._derived(logical)
        rows = packed.reshape((11,) + shape)
        return module.stack(
            [
                module.stack([rows[4], rows[5]], axis=0),
                module.stack([rows[5], rows[6]], axis=0),
            ],
            axis=0,
        )

    def cofactor(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\mathrm{cof}(DF)$ at the logical points from the table, ``(2, 2) + shape``."""
        _, packed, shape = self._derived(logical)
        return packed[7:11].reshape((2, 2) + shape)

    def apply_inverse_jacobian(
        self, positions: Any, vectors: Any, out: Any = None
    ) -> Any:
        r"""Apply $DF^{-1}$ of the table to vectors at logical ``(2, N)`` positions.

        Both arrays are component-major ``(2, N)``; the result is ``(2, N)`` and
        lives on the same side (NumPy or CuPy) as the inputs. ``out`` may be a
        preallocated C-contiguous float64 array of that shape. This is the hot
        path of the map table, in NumPy, C++ and CUDA.
        """
        shape = tuple(int(length) for length in positions.shape)
        if len(shape) != 2 or shape[0] != 2:
            raise ValueError(f"positions must have shape (2, N), got {shape}")
        vector_shape = tuple(int(length) for length in vectors.shape)
        if vector_shape != shape:
            raise ValueError(f"vectors must have shape {shape}, got {vector_shape}")
        module = xp.get_array_module(positions, vectors)
        if out is not None:
            if tuple(int(length) for length in out.shape) != shape:
                raise ValueError(f"out must have shape {shape}, got {out.shape}")
            flags = getattr(out, "flags", None)
            if out.dtype != np.float64 or (
                flags is not None and not flags.c_contiguous
            ):
                raise ValueError("out must be a C-contiguous float64 array")
            if xp.get_array_module(out) is not module:
                raise ValueError("out must live on the same side as the inputs")
            result = out
        else:
            result = module.empty(shape, dtype=float)
        pos = module.asarray(positions, dtype=float)
        pos = xp.kernels.as_kernel_array(pos, like=pos, dtype=float)
        vec = module.asarray(vectors, dtype=float)
        vec = xp.kernels.as_kernel_array(vec, like=pos, dtype=float)
        if shape[1]:
            on_gpu = bool(xp.is_gpu(pos))
            table = self._device_table(on_gpu)
            nx, ny, x_lo, y_lo, inv_x, inv_y, periodic_x, periodic_y = (
                self._geometry_args()
            )
            _map_table_pullback(
                table,
                pos,
                vec,
                result,
                nx,
                ny,
                x_lo,
                y_lo,
                inv_x,
                inv_y,
                periodic_x,
                periodic_y,
            )
        return result

    def _invert(self, positions: Any, into_box: bool = False) -> tuple[Any, Any]:
        """The logical points ``(2, N)`` of physical ones, and which have failed (int32).

        ``into_box`` clips them to the box, for a map that is defined only there, and counts
        points that are not finite as failed.
        """
        module = xp.get_array_module(positions)
        count = positions.shape[1]
        logical = module.empty((2, count), dtype=float)
        failed = module.zeros(count, dtype=np.int32)
        if count:
            on_gpu = bool(xp.is_gpu(positions))
            nx, ny, x_lo, y_lo, inv_x, inv_y, periodic_x, periodic_y = (
                self._geometry_args()
            )
            _map_table_inverse(
                self._device_table(on_gpu),
                self._device_guess(on_gpu),
                positions,
                logical,
                failed,
                nx,
                ny,
                x_lo,
                y_lo,
                inv_x,
                inv_y,
                float(self._lookup_lower[0]),
                float(self._lookup_lower[1]),
                float(self._lookup_inverse[0]),
                float(self._lookup_inverse[1]),
                self._lookup_size,
                periodic_x,
                periodic_y,
                int(self.max_newton_steps),
                int(into_box),
                self._bounds[0][1],
                self._bounds[1][1],
            )
        return logical, failed

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical coordinates from the table, by Newton from the lookup grid.

        A finite point that does not converge in ``max_newton_steps`` raises
        `RuntimeError` naming the number of failed points and the first one. A
        non-finite point gives NaN, as the flux-surface map does.
        """
        if len(physical) != 2:
            raise ValueError(
                f"a 2D table map takes two coordinates, got {len(physical)}"
            )
        _, positions, shape, _ = self._arrays(physical)
        logical, failed = self._invert(positions)
        failed_host = np.asarray(xp.to_numpy(failed))
        bad = int(failed_host.sum())
        if bad:
            first = int(np.flatnonzero(failed_host)[0])
            point = tuple(float(value) for value in xp.to_numpy(positions[:, first]))
            raise RuntimeError(
                f"the inverse of the table map did not converge for {bad} "
                f"points, the first at {point}"
            )
        return tuple(logical[axis].reshape(shape) for axis in range(2))
