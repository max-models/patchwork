r"""Coordinate maps from the logical to the physical space of a hierarchy.

A mapped hierarchy keeps patches, levels, lattices and kernels in the uniform
*logical* coordinate, as a graded axis does, and one smooth map $F$ takes the
logical point to the physical one. Every leaf cell is then the image of a
logical box, and the geometry enters the measures and the mass matrices as the
Jacobian $DF$, its determinant and the metric tensor $G = DF^\top DF$.

A map is right-handed ($\det DF > 0$) and may not touch an axis or any other
place where $\det DF$ vanishes. The first map is the annulus (polar
coordinates) in 2D and 3D; the identity map is the default of a hierarchy and
keeps the Cartesian code path bit for bit.

The map is evaluated at logical points of any shape: the methods take one array
per logical axis (they broadcast) and return arrays of that shape, or the
Jacobian with two leading axes.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import cunumpy as xp
import numpy as np

from patchwork.kernels.core_disc_map import kernel as _core_disc_map
from patchwork.kernels.map_points import KINDS as _KINDS
from patchwork.kernels.map_points import kernel as _map_points
from patchwork.kernels.torus_points import kernel as _torus_points


def _declared_bounds(mapping: Any, ndim: int) -> tuple[tuple[float, float], ...]:
    """The logical bounds of a map, the unit box when it declares none."""
    declared = getattr(mapping, "bounds", ())
    if not declared:
        return ((0.0, 1.0),) * ndim
    if len(declared) != ndim:
        raise ValueError(
            f"a {ndim}D map needs {ndim} pairs of bounds, got {declared!r}"
        )
    pairs: list[tuple[float, float]] = []
    for pair in declared:
        values = tuple(float(value) for value in pair)
        if len(values) != 2:
            raise ValueError(
                f"a {ndim}D map needs {ndim} pairs of bounds, got {declared!r}"
            )
        pairs.append((values[0], values[1]))
    if any(hi <= lo for lo, hi in pairs):
        raise ValueError("each upper bound of a map must exceed its lower bound")
    return tuple(pairs)


def _declared_periodic(mapping: Any, ndim: int) -> tuple[bool, ...]:
    """The periodic axes a map declares; all false when it declares none."""
    declared = getattr(mapping, "periodic", ())
    if not declared:
        return (False,) * ndim
    if len(declared) != ndim:
        raise ValueError(f"a {ndim}D map needs {ndim} periodic flags, got {declared!r}")
    return tuple(bool(flag) for flag in declared)


def _declared_kinks(mapping: Any, ndim: int) -> tuple[tuple[float, ...], ...]:
    """The kink lines a map declares, one tuple per logical axis."""
    declared = getattr(mapping, "kinks", ())
    if not declared:
        return ((),) * ndim
    if len(declared) != ndim:
        raise ValueError(f"a {ndim}D map needs {ndim} kink lists, got {declared!r}")
    return tuple(tuple(float(line) for line in lines) for lines in declared)


def _lagrange_derivative_weights(z: np.ndarray) -> np.ndarray:
    """Derivative weights of the 7-point Lagrange stencil at nodes -3, ..., 3."""
    nodes = np.arange(-3, 4)
    weights = []
    for j in nodes:
        denominator = 1.0
        for m in nodes:
            if m != j:
                denominator *= j - m
        numerator = np.zeros_like(z)
        for first in nodes:
            if first == j:
                continue
            term = np.ones_like(z)
            for m in nodes:
                if m != j and m != first:
                    term = term * (z - m)
            numerator = numerator + term
        weights.append(numerator / denominator)
    return np.stack(weights, axis=0)


def _solve_jacobian(jacobian: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """Solve ``J delta = residual`` at every point by an explicit inverse.

    Elementwise arithmetic only, so a point's result does not depend on the
    other points of the call.
    """
    ndim = jacobian.shape[0]
    if ndim == 1:
        return residual / jacobian[0, 0]
    if ndim == 2:
        a, b = jacobian[0, 0], jacobian[0, 1]
        c, d = jacobian[1, 0], jacobian[1, 1]
        determinant = a * d - b * c
        return np.stack(
            [
                (d * residual[0] - b * residual[1]) / determinant,
                (-c * residual[0] + a * residual[1]) / determinant,
            ]
        )
    a, b, c = jacobian[0, 0], jacobian[0, 1], jacobian[0, 2]
    d, e, f = jacobian[1, 0], jacobian[1, 1], jacobian[1, 2]
    g, h, i = jacobian[2, 0], jacobian[2, 1], jacobian[2, 2]
    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    inverse = np.stack(
        [
            (e * i - f * h) / determinant,
            (c * h - b * i) / determinant,
            (b * f - c * e) / determinant,
            (f * g - d * i) / determinant,
            (a * i - c * g) / determinant,
            (c * d - a * f) / determinant,
            (d * h - e * g) / determinant,
            (b * g - a * h) / determinant,
            (a * e - b * d) / determinant,
        ]
    ).reshape((3, 3) + residual.shape[1:])
    return np.stack(
        [
            inverse[row, 0] * residual[0]
            + inverse[row, 1] * residual[1]
            + inverse[row, 2] * residual[2]
            for row in range(3)
        ]
    )


def _derived_jacobian(mapping: Any, logical: tuple[Any, ...]) -> np.ndarray:
    r"""$DF$ of a map from `physical` alone, by 6th-order differences.

    Each axis is differentiated on a 7-point stencil kept inside the interval
    between its bounds and kinks, so a kink never crosses a stencil. Periodic
    axes wrap the stencil back into the domain.
    """
    ndim = mapping.ndim
    if len(logical) != ndim:
        raise ValueError(f"a {ndim}D map takes {ndim} logical coordinates")
    q = tuple(
        np.asarray(value, dtype=float)
        for value in np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in logical))
    )
    shape = q[0].shape
    bounds = _declared_bounds(mapping, ndim)
    periodic = _declared_periodic(mapping, ndim)
    kinks = _declared_kinks(mapping, ndim)
    # differentiate at the wrapped point of a periodic axis
    working = []
    for axis in range(ndim):
        lo, hi = bounds[axis]
        values = q[axis]
        if periodic[axis]:
            values = lo + np.mod(values - lo, hi - lo)
        working.append(values)
    working = tuple(working)
    jacobian = np.zeros((ndim, ndim) + shape)
    for axis in range(ndim):
        lo, hi = bounds[axis]
        span = hi - lo
        cuts = [lo] + sorted(line for line in kinks[axis] if lo < line < hi) + [hi]
        edges = np.asarray(cuts, dtype=float)
        points = working[axis]
        index = np.searchsorted(edges, points, side="right") - 1
        index = np.clip(index, 0, edges.size - 2)
        left = edges[index]
        right = edges[index + 1]
        width = right - left
        step = np.minimum(2.0e-3 * span, width / 6.02)
        center = np.clip(points, left + 3.01 * step, right - 3.01 * step)
        shift = center - points
        z = -shift / step
        weights = _lagrange_derivative_weights(z)
        derivative = np.zeros((ndim,) + shape)
        for number, offset in enumerate(range(-3, 4)):
            stencil = list(working)
            stencil[axis] = points + shift + offset * step
            for other in range(ndim):
                if periodic[other]:
                    low, high = bounds[other]
                    stencil[other] = low + np.mod(stencil[other] - low, high - low)
            physical = mapping.physical(tuple(stencil))
            if len(physical) != ndim:
                raise ValueError(
                    f"the map returned {len(physical)} coordinates for {ndim} axes"
                )
            for component in range(ndim):
                values = np.broadcast_to(
                    np.asarray(physical[component], dtype=float), shape
                )
                derivative[component] = derivative[component] + weights[number] * values
        jacobian[:, axis] = derivative / step
    return jacobian


def _derived_inverse(mapping: Any, physical: tuple[Any, ...]) -> tuple[Any, ...]:
    """The logical points of a map from `physical` alone, by Newton's method.

    The starting points are the nearest samples of a fixed grid over the
    logical domain (cached privately on the map). A finite point that does not
    converge in ``max_newton_steps`` raises `RuntimeError`; a non-finite point
    gives NaN, as the flux-surface map does.
    """
    ndim = mapping.ndim
    if len(physical) != ndim:
        raise ValueError(f"a {ndim}D map takes {ndim} physical coordinates")
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in physical))
    shape = arrays[0].shape
    target = np.stack([np.asarray(values).ravel().copy() for values in arrays])
    count = target.shape[1]
    result = np.full((ndim, count), np.nan)
    if count == 0:
        return tuple(result[axis].reshape(shape) for axis in range(ndim))
    bounds = _declared_bounds(mapping, ndim)
    periodic = _declared_periodic(mapping, ndim)
    kinks = _declared_kinks(mapping, ndim)
    cache = getattr(mapping, "_derived_inverse_lookup", None)
    if cache is None or cache[0] != (bounds, periodic, kinks):
        from scipy.spatial import KDTree  # noqa: PLC0415

        axes = []
        for axis in range(ndim):
            lo, hi = bounds[axis]
            lines = [line for line in kinks[axis] if lo < line < hi]
            grid = np.unique(np.concatenate([np.linspace(lo, hi, 41), lines]))
            axes.append(grid)
        mesh = np.meshgrid(*axes, indexing="ij")
        logical = np.stack([values.ravel() for values in mesh])
        sample = np.stack(
            [
                np.asarray(values, dtype=float).ravel()
                for values in mapping.physical(tuple(logical))
            ]
        )
        finite_sample = np.isfinite(sample).all(axis=0)
        if not finite_sample.any():
            raise ValueError("the physical map is not finite on its domain")
        tree = KDTree(sample[:, finite_sample].T)
        cache = ((bounds, periodic, kinks), logical[:, finite_sample], tree)
        mapping._derived_inverse_lookup = cache
    _, logical_grid, tree = cache
    finite = np.isfinite(target).all(axis=0)
    active = finite.copy()
    if not active.any():
        return tuple(result[axis].reshape(shape) for axis in range(ndim))
    found = np.flatnonzero(finite)
    guess = tree.query(target[:, found].T)[1]
    result[:, found] = logical_grid[:, guess]
    width = np.array([hi - lo for lo, hi in bounds], dtype=float)
    steps = int(getattr(mapping, "max_newton_steps", 50))
    for _ in range(steps):
        if not active.any():
            break
        chosen = np.flatnonzero(active)
        logical = result[:, chosen]
        here = mapping.physical(tuple(logical))
        residual = (
            np.stack([np.asarray(values, dtype=float) for values in here])
            - target[:, chosen]
        )
        jacobian = mapping.jacobian(tuple(logical))
        delta = _solve_jacobian(jacobian, residual)
        logical = logical - delta
        for axis in range(ndim):
            if periodic[axis]:
                lo, hi = bounds[axis]
                logical[axis] = lo + np.mod(logical[axis] - lo, hi - lo)
        result[:, chosen] = logical
        moved = np.max(np.abs(delta) / width[:, None], axis=0)
        converged = moved <= 1.0e-13
        active[chosen[converged]] = False
    if active.any():
        first = np.flatnonzero(active)[0]
        point = tuple(float(values) for values in target[:, first])
        raise RuntimeError(
            f"the inverse of the map did not converge for {int(active.sum())} "
            f"points, the first at {point}"
        )
    for axis in range(ndim):
        if periodic[axis]:
            lo, hi = bounds[axis]
            result[axis] = lo + np.mod(result[axis] - lo, hi - lo)
    return tuple(result[axis].reshape(shape) for axis in range(ndim))


def _constructor_parameters(cls: type) -> dict[str, inspect.Parameter]:
    """The named arguments of a map's constructor."""
    if cls.__init__ is object.__init__:
        return {}
    given = inspect.signature(cls).parameters
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    return {name: p for name, p in given.items() if p.kind not in variadic}


class CoordinateMap:
    """A smooth, right-handed map from logical to physical coordinates.

    Subclasses implement `physical`; `jacobian` and `inverse` follow from it by
    differences and Newton's method unless a map overrides them with a closed
    form. The other derivatives follow from the Jacobian. ``ndim`` is the
    number of logical and physical axes (they are the same). ``bounds`` is the
    logical box of the map, ``periodic`` marks the logical axes that close,
    ``kinks`` lists on each axis the lines where the Jacobian jumps (they must
    be cell faces; the lower bound of a periodic axis stands for a jump at its seam) and ``singular_corners`` marks the four degenerate corners
    of the core-disc maps. An empty declaration takes the unit box and no
    periodic or kink lines. A hierarchy inverts a 2D map, also as the ``inner``
    of another, by a compiled table once it was asked for ``table_after`` points,
    about where the time to build the table is won back; a class with its own
    ``inverse`` sets the number for it, or leaves it out if the inverse is a
    cheap formula.

    The formulas of the built-in maps are compiled (`patchwork.kernels.map_points`), a
    ``physical`` written in Python runs as it is. To compile one, add it to
    ``patchwork/maps/formulas.hpp`` and to the NumPy version of that kernel, and return its
    name and parameters from ``_formula``; ``physical`` is then
    ``compiled_points(self._formula(), logical)``.
    """

    ndim: int
    bounds: tuple[tuple[float, float], ...] = ()
    periodic: tuple[bool, ...] = ()
    kinks: tuple[tuple[float, ...], ...] = ()
    singular_corners: bool = False
    table_after: int | None = 7_000

    @property
    def is_identity(self) -> bool:
        """Whether the map leaves the coordinates unchanged (`IdentityMap`)."""
        return False

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The physical points of logical ones, one array per axis."""
        raise NotImplementedError

    def _formula(self) -> tuple[str, Any] | None:
        """The name and parameters of a compiled formula of ``physical``, if there is one."""
        return None

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ at the logical points: ``(ndim, ndim) + shape``.

        A map that does not override it gets the derivative of `physical` by
        6th-order differences that respect its bounds, kinks and periodic axes.
        """
        return _derived_jacobian(self, logical)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical points of physical ones, one array per axis.

        A map that does not override it is inverted by Newton's method from a
        lookup grid over its logical domain. ``max_newton_steps`` bounds the
        iterations; a finite point that has not converged raises `RuntimeError`.
        """
        return _derived_inverse(self, physical)

    # What a file keeps of a map ------------------------------------------------#
    def parameters(self) -> dict[str, Any]:
        """The arguments of `from_parameters` that build this map again.

        They are numbers, strings, tuples of them, arrays, or maps. By default they are
        the arguments of the constructor, read from the attributes of the same names; a
        map that does not keep one of them overrides this.
        """
        names = _constructor_parameters(type(self))
        missing = [name for name in names if not hasattr(self, name)]
        if missing:
            raise TypeError(
                f"{type(self).__qualname__} does not keep its arguments {missing}: store "
                "them as attributes of the same names, or override parameters()"
            )
        return {name: getattr(self, name) for name in names}

    @classmethod
    def from_parameters(cls, parameters: dict[str, Any]) -> CoordinateMap:
        """The map with these `parameters`: by default the constructor called with them."""
        return cls(**parameters)

    # Derivatives that follow from the Jacobian ---------------------------------#
    def inverse_jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF^{-1}$ at the logical points: ``(ndim, ndim) + shape``."""
        jacobian = self.jacobian(logical)
        moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
        return np.moveaxis(np.linalg.inv(moved), (-2, -1), (0, 1))

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\det DF$ at the logical points; positive where the map is valid."""
        jacobian = self.jacobian(logical)
        moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
        return np.linalg.det(moved)

    def metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The metric tensor $G = DF^\top DF$: ``(ndim, ndim) + shape``."""
        jacobian = self.jacobian(logical)
        return np.einsum("ai...,aj...->ij...", jacobian, jacobian)

    def inverse_metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$G^{-1}$ at the logical points: ``(ndim, ndim) + shape``."""
        metric = self.metric(logical)
        moved = np.moveaxis(metric, (0, 1), (-2, -1))
        return np.moveaxis(np.linalg.inv(moved), (-2, -1), (0, 1))

    def cofactor(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\mathrm{cof}(DF) = \det(DF)\,DF^{-\top}$: ``(ndim, ndim) + shape``.

        Column ``a`` is the area vector of a face normal to logical axis ``a``:
        its magnitude is the physical area per unit logical area, and its
        direction the physical normal.
        """
        return self.det(logical)[None, None, ...] * np.swapaxes(
            self.inverse_jacobian(logical), 0, 1
        )

    def geometry(
        self,
        logical: tuple[Any, ...],
        *,
        metric: bool = True,
        inverse_metric: bool = True,
        cofactor: bool = True,
    ) -> tuple[Any, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        r"""$\det DF$, the metric, its inverse and the cofactor, as asked.

        A map that can evaluate several of them from one pass over the map
        overrides this, as `TableMap` does. The default calls the separate
        derivatives and returns ``None`` for what was not asked.
        """
        determinant = self.det(logical)
        metric_values = self.metric(logical) if metric else None
        inverse_values = self.inverse_metric(logical) if inverse_metric else None
        cofactor_values = self.cofactor(logical) if cofactor else None
        return determinant, metric_values, inverse_values, cofactor_values

    def show(self, **options: Any) -> Any:
        """Draw the domain in physical space, with lines of constant logical coordinates.

        A 2D domain is a Matplotlib figure, a 3D one a Plotly surface to rotate, a torus
        open for a quarter. The options are those of
        ``plasma_plots.mapped_domains.plot_mapped_domain``: ``cells`` (how many lie between
        the lines), ``cut`` (the logical ranges left out, ``None`` for nothing), ``title``,
        ``ax``, ``backend``. Returns its ``PlotResult``, to ``save``. Needs the ``plot``
        extra. `AMRHierarchy.show` draws the cells of a mesh.

        Examples:
        --------
        >>> TokamakMap(3).show()
        >>> TokamakMap(3).show(cut={"zeta": (0.0, 1.6)}).save("tokamak.html")
        """
        from patchwork._show import show  # noqa: PLC0415

        return show(self, **options)


class IdentityMap(CoordinateMap):
    """The map that leaves the coordinates unchanged: the Cartesian hierarchy."""

    def __init__(self, ndim: int) -> None:
        """The identity on ``ndim`` axes."""
        if int(ndim) != ndim or not 1 <= int(ndim) <= 3:
            raise ValueError("a map has one, two or three axes")
        self.ndim = int(ndim)
        self.bounds = ((0.0, 1.0),) * self.ndim
        self.periodic = (False,) * self.ndim
        self.kinks = ((),) * self.ndim

    @property
    def is_identity(self) -> bool:
        """Whether the map leaves the coordinates unchanged."""
        return True

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical points themselves."""
        return logical

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The physical points themselves."""
        return physical

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The identity matrix at every point."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(
            np.eye(self.ndim).reshape((self.ndim, self.ndim) + (1,) * len(shape)),
            (self.ndim, self.ndim) + shape,
        )

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """One at every point."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.ones(shape)

    def metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The identity matrix at every point."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(
            np.eye(self.ndim).reshape((self.ndim, self.ndim) + (1,) * len(shape)),
            (self.ndim, self.ndim) + shape,
        )

    def inverse_metric(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The identity matrix at every point."""
        return self.metric(logical)


def _check_inner(inner: Any, outer: str) -> CoordinateMap:
    """Check that ``inner`` is a 2D `CoordinateMap` for a composition."""
    if not isinstance(inner, CoordinateMap):
        raise TypeError(
            f"a {outer} map takes a CoordinateMap, got {type(inner).__name__}"
        )
    if inner.ndim != 2:
        raise ValueError(f"a {outer} map takes a 2D map, got a {inner.ndim}D one")
    return inner


def _real(module: Any, values: Any) -> Any:
    """``values`` as float64 arrays of ``module``; complex values are refused."""
    values = module.asarray(values)
    if values.dtype.kind == "c":
        raise TypeError("the values must be real, got complex ones")
    return values.astype(float, copy=False)


def _formula_of(mapping: CoordinateMap) -> tuple[str, Any] | None:
    """The compiled formula of a map, None if it has none or a subclass wrote another ``physical``."""
    for cls in type(mapping).__mro__:
        if "_formula" in vars(cls):
            return mapping._formula()
        if "physical" in vars(cls):
            return None
    return None


def formula_values(
    formula: tuple[str, Any], points: Any, shape: tuple[float, ...] = ()
) -> Any:
    """The physical points ``(2, N)`` of logical ones, C-contiguous float64 arrays.

    ``formula`` is the name and the parameters of one of `patchwork.kernels.map_points`,
    ``shape`` the major and minor radius, elongation and triangularity of a `Shaped` map.
    """
    module = xp.get_array_module(points)
    values = module.empty(points.shape, dtype=float)
    if points.shape[1]:
        name, own = formula
        parameters = module.asarray(np.array([*(shape or (0.0,) * 4), *own], float))
        _map_points(points, values, parameters, _KINDS.index(name), int(bool(shape)))
    return values


def compiled_points(
    formula: tuple[str, Any], logical: tuple[Any, ...], shape: tuple[float, ...] = ()
) -> tuple[Any, Any]:
    """`formula_values` for arrays that broadcast, on the CPU or the GPU, one array per axis."""
    module = xp.get_array_module(*logical)
    first, second = module.broadcast_arrays(*(_real(module, v) for v in logical[:2]))
    points = module.stack([first.ravel(), second.ravel()])
    values = formula_values(formula, points, shape)
    return values[0].reshape(first.shape)[()], values[1].reshape(first.shape)[()]


class Extruded(CoordinateMap):
    r"""A 2D map extended along a third logical axis, left unchanged.

    The logical axes are those of ``inner`` followed by an axis of length $[0, 1]$,
    and the map is $(\xi, \eta, z) \mapsto (F(\xi, \eta), z)$. The bounds, periodic
    axes, kink lines and singular corners of the first two axes are those of
    ``inner``; the third axis is bounded and not periodic, and may be given another
    range in the hierarchy.
    """

    def __init__(self, inner: CoordinateMap) -> None:
        """The map of ``inner`` on three axes, the third the identity."""
        self.inner = _check_inner(inner, "extruded")
        self.ndim = 3
        self.bounds = _declared_bounds(self.inner, 2) + ((0.0, 1.0),)
        self.periodic = _declared_periodic(self.inner, 2) + (False,)
        self.kinks = _declared_kinks(self.inner, 2) + ((),)
        self.singular_corners = bool(self.inner.singular_corners)

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The point $(F(\xi, \eta), z)$."""
        if len(logical) != 3:
            raise ValueError(
                f"a 3D extruded map takes 3 coordinates, got {len(logical)}"
            )
        module = xp.get_array_module(*logical)
        values = module.broadcast_arrays(*(_real(module, value) for value in logical))
        first, second = self.inner.physical((values[0], values[1]))
        return first, second, values[2]

    def _to_inner(self, physical: tuple[Any, ...]) -> tuple[tuple, tuple]:
        """The physical points of ``inner``, and the third logical coordinate."""
        if len(physical) != 3:
            raise ValueError(
                f"a 3D extruded map takes 3 coordinates, got {len(physical)}"
            )
        module = xp.get_array_module(*physical)
        values = module.broadcast_arrays(*(_real(module, value) for value in physical))
        return (values[0], values[1]), (values[2],)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point $(F^{-1}(x, y), z)$."""
        plane, third = self._to_inner(physical)
        return (*self.inner.inverse(plane), *third)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ of ``inner`` in the upper 2x2 block, one below."""
        logical = tuple(_real(np, value) for value in logical)
        shape = np.broadcast_shapes(*(np.shape(value) for value in logical))
        jacobian = np.zeros((3, 3) + shape)
        jacobian[:2, :2] = self.inner.jacobian(tuple(logical[:2]))
        jacobian[2, 2] = 1.0
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\det DF$ of ``inner``, broadcast over the third coordinate."""
        logical = tuple(_real(np, value) for value in logical)
        shape = np.broadcast_shapes(*(np.shape(value) for value in logical))
        return np.broadcast_to(self.inner.det(tuple(logical[:2])), shape)

    @property
    def axisymmetric(self) -> bool:
        """Whether the metric is independent of the third axis: true when extruded."""
        return True


def torus_jacobian(poloidal: np.ndarray, radius: Any, angle: Any) -> np.ndarray:
    r"""$DF$ of the torus $(R\cos\varphi, -R\sin\varphi, Z)$ over a map of the poloidal plane.

    ``poloidal`` is the 2D Jacobian of $(R, Z)$, ``(2, 2) + shape``, ``radius`` is $R$ and
    ``angle`` the toroidal angle $\varphi$, the third logical axis.
    """
    cosine, sine = np.cos(angle), np.sin(angle)
    shape = np.broadcast_shapes(poloidal.shape[2:], np.shape(radius), np.shape(angle))
    jacobian = np.zeros((3, 3) + shape)
    for axis in range(2):
        jacobian[0, axis] = poloidal[0, axis] * cosine
        jacobian[1, axis] = -poloidal[0, axis] * sine
        jacobian[2, axis] = poloidal[1, axis]
    jacobian[0, 2] = -radius * sine
    jacobian[1, 2] = -radius * cosine
    return jacobian


def _torus(given: tuple[Any, ...], to_plane: bool) -> tuple[Any, ...]:
    r"""The points $(x, y, z)$ of $(R, Z, \varphi)$, or the other way, for arrays that broadcast."""
    module = xp.get_array_module(*given)
    rows = module.broadcast_arrays(*(_real(module, values) for values in given))
    points = module.stack([values.ravel() for values in rows])
    values = module.empty(points.shape, dtype=float)
    if points.shape[1]:
        _torus_points(points, values, int(to_plane))
    return tuple(row.reshape(rows[0].shape)[()] for row in values)


class Torus(CoordinateMap):
    r"""A 2D map of the poloidal plane bent into a torus along a periodic third axis.

    With ``inner`` giving $(R, \xi_2) \mapsto (R, Z)$ and the third logical axis the
    toroidal angle $\varphi \in [0, 2\pi)$,

    $$
    F(\xi, \xi_2, \varphi) = (R\cos\varphi, -R\sin\varphi, Z),
    $$

    right-handed because $\varphi$ runs clockwise seen from above, with
    $\det DF = R\,\det D F_\text{inner}$. The first two axes take their bounds,
    periodicity, kinks and singular corners from ``inner``; the third is periodic.
    """

    def __init__(self, inner: CoordinateMap) -> None:
        """The torus of the poloidal map ``inner``."""
        self.inner = _check_inner(inner, "torus")
        self.ndim = 3
        self.bounds = _declared_bounds(self.inner, 2) + ((0.0, 2.0 * np.pi),)
        self.periodic = _declared_periodic(self.inner, 2) + (True,)
        self.kinks = _declared_kinks(self.inner, 2) + ((),)
        self.singular_corners = bool(self.inner.singular_corners)

    @property
    def axisymmetric(self) -> bool:
        """Whether the metric is independent of the third axis: true for every torus."""
        return True

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The torus point $(R\cos\varphi, -R\sin\varphi, Z)$."""
        module = xp.get_array_module(*logical)
        values = module.broadcast_arrays(*(_real(module, value) for value in logical))
        return _torus((*self.inner.physical((values[0], values[1])), values[2]), False)

    def _to_inner(self, physical: tuple[Any, ...]) -> tuple[tuple, tuple]:
        """The physical points of ``inner``, and the toroidal angle."""
        radius, height, angle = _torus(physical, True)
        return (radius, height), (angle,)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The poloidal point of $R = \sqrt{x^2+y^2}$, then the toroidal angle."""
        plane, angle = self._to_inner(physical)
        return (*self.inner.inverse(plane), *angle)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$DF$ of ``inner`` turned by the toroidal angle, with $\partial_\varphi F$."""
        logical = tuple(_real(np, value) for value in logical)
        poloidal = self.inner.jacobian(tuple(logical[:2]))
        radius = self.inner.physical(tuple(logical[:2]))[0]
        return torus_jacobian(poloidal, radius, logical[2])

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$R \det D F_\text{inner}$."""
        logical = tuple(_real(np, value) for value in logical)
        shape = np.broadcast_shapes(*(np.shape(value) for value in logical))
        radius = self.inner.physical(tuple(logical[:2]))[0]
        return np.broadcast_to(self.inner.det(tuple(logical[:2])) * radius, shape)


class Shaped(CoordinateMap):
    r"""A 2D map of a disc shaped to an elongated, triangular cross-section.

    A point $(p, q)$ of ``inner`` goes to the poloidal plane by

    $$
    R = R_0 + a\,(p - \delta q^2), \qquad Z = \kappa a\, q,
    $$

    with the major radius $R_0$, minor radius $a$, elongation $\kappa$ and
    triangularity $\delta$. The map has the constant determinant $\kappa a^2$
    and the bounds, periodicity, kinks and singular corners of ``inner``.
    """

    def __init__(
        self,
        inner: CoordinateMap,
        major_radius: float = 0.0,
        minor_radius: float = 1.0,
        elongation: float = 1.0,
        triangularity: float = 0.0,
    ) -> None:
        """The map of ``inner`` shaped by the major and minor radius, elongation and triangularity."""
        self.inner = _check_inner(inner, "shaped")
        shape = (major_radius, minor_radius, elongation, triangularity)
        if not np.isfinite(shape).all():
            raise ValueError(f"the shaping parameters must be finite, got {shape}")
        if not minor_radius > 0.0 or not elongation > 0.0:
            raise ValueError("the minor radius and the elongation must be positive")
        if not -1.0 < triangularity < 1.0:
            raise ValueError("the triangularity must be in (-1, 1)")
        self.major_radius = float(major_radius)
        self.minor_radius = float(minor_radius)
        self.elongation = float(elongation)
        self.triangularity = float(triangularity)
        self.ndim = 2
        self.bounds = _declared_bounds(self.inner, 2)
        self.periodic = _declared_periodic(self.inner, 2)
        self.kinks = _declared_kinks(self.inner, 2)
        self.singular_corners = bool(self.inner.singular_corners)

    @property
    def axisymmetric(self) -> bool:
        """Whether the metric is independent of the third axis: that of ``inner``."""
        return bool(getattr(self.inner, "axisymmetric", False))

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The shaped point $(R, Z)$."""
        a = self.minor_radius
        formula = _formula_of(self.inner)
        if formula is not None:
            shape = (self.major_radius, a, self.elongation, self.triangularity)
            return compiled_points(formula, logical, shape)
        p, q = self.inner.physical(logical)
        return (
            self.major_radius + a * (p - self.triangularity * q * q),
            self.elongation * a * q,
        )

    def _to_inner(self, physical: tuple[Any, ...]) -> tuple[tuple, tuple]:
        """The physical points of ``inner``: the shaping inverted analytically."""
        module = xp.get_array_module(*physical)
        radius, height = _real(module, physical[0]), _real(module, physical[1])
        q = height / (self.elongation * self.minor_radius)
        p = (radius - self.major_radius) / self.minor_radius
        p = p + self.triangularity * q * q
        return (p, q), ()

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The shaping inverted analytically, then the inner map's inverse."""
        return self.inner.inverse(self._to_inner(physical)[0])

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """``DF`` of ``inner`` times the shaping's, by the chain rule."""
        _, q = self.inner.physical(logical)
        disc = self.inner.jacobian(logical)
        a = self.minor_radius
        return np.stack(
            [
                a * (disc[0] - 2.0 * self.triangularity * q * disc[1]),
                self.elongation * a * disc[1],
            ]
        )

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""$\kappa a^2$ times the determinant of ``inner``."""
        return self.elongation * self.minor_radius**2 * self.inner.det(logical)


class AnnulusMap(CoordinateMap):
    r"""Polar coordinates: the annulus (or a sector of it) without the axis.

    The logical axes are $(r, \theta)$ and

    $$
    F(r, \theta) = (r \cos\theta, r \sin\theta).
    $$

    $\det DF = r$, so the map is right-handed for $r > 0$ and the axis itself
    is not part of the domain (the hierarchy refuses a lower radius of zero).
    The angle is periodic; the map closes at $\theta = 2\pi$. On three axes
    the map is `Extruded` along $z$.
    """

    def __new__(cls, ndim: int = 2) -> Any:
        """The 2D polar map, or its extrusion on three axes."""
        if int(ndim) not in (2, 3):
            raise ValueError("the annulus map is the 2D or the 3D polar one")
        if int(ndim) == 3:
            return Extruded(cls(2))
        return super().__new__(cls)

    def __init__(self, ndim: int = 2) -> None:
        """The polar map on two axes."""
        self.ndim = 2
        self.bounds = ((1.0, 2.0), (0.0, 2.0 * np.pi))
        self.periodic = (False, True)
        self.kinks = ((), ())

    def _formula(self) -> tuple[str, Any]:
        return "annulus", ()

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The Cartesian point $(r\cos\theta, r\sin\theta)$."""
        return compiled_points(self._formula(), logical)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The polar Jacobian: $\cos\theta, -r\sin\theta, \sin\theta, r\cos\theta$."""
        radius, angle = logical[0], logical[1]
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        jacobian = np.zeros((2, 2) + shape)
        jacobian[0, 0] = np.cos(angle)
        jacobian[0, 1] = -radius * np.sin(angle)
        jacobian[1, 0] = np.sin(angle)
        jacobian[1, 1] = radius * np.cos(angle)
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        r"""The radius, $\det DF = r$."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        return np.broadcast_to(np.asarray(logical[0], dtype=float), shape)

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        r"""The polar point $(\sqrt{x^2+y^2}, \operatorname{atan2}(y, x))$."""
        x, y = physical[0], physical[1]
        radius = np.hypot(x, y)
        angle = np.mod(np.arctan2(y, x), 2.0 * np.pi)
        return radius, angle


class ColellaMap(CoordinateMap):
    r"""The smooth, non-affine Colella map of the unit square onto a rectangle.

    $$
    x = L_x\,(\xi + \alpha \sin 2\pi\xi \sin 2\pi\eta), \qquad
    y = L_y\,(\eta + \alpha \sin 2\pi\xi \sin 2\pi\eta),
    $$

    the logical box $[0, 1]^2$ onto $[0, L_x] \times [0, L_y]$ with its sides on the
    straight sides of the rectangle and curved coordinate lines inside; in 3D the
    third axis is the identity. $\det DF = L_x L_y (1 + 2\pi\alpha \sin 2\pi(\xi + \eta))$
    is positive for $|\alpha| < 1 / (2\pi)$. The map is the model of the smooth
    non-affine tests of Struphy (free streaming and pushes on the Colella domain). It is
    periodic as a map (the Jacobian repeats with the period 1, $F(\xi + 1) = F + L_x e_x$),
    which a periodic box of markers can use; the hierarchy takes it on a bounded box.
    The inverse is found by Newton's method.
    """

    table_after = 140_000

    def __new__(
        cls,
        ndim: int = 2,
        amplitude: float = 0.05,
        lengths: tuple[float, float] = (1.0, 1.0),
    ) -> Any:
        """The 2D Colella map, or its extrusion on three axes."""
        if int(ndim) not in (2, 3):
            raise ValueError("the Colella map is the 2D or the 3D one")
        if int(ndim) == 3:
            return Extruded(cls(2, amplitude, lengths))
        return super().__new__(cls)

    def __init__(
        self,
        ndim: int = 2,
        amplitude: float = 0.05,
        lengths: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """The Colella map on two axes with ``amplitude`` (alpha)."""
        if not abs(amplitude) < 1.0 / (2.0 * np.pi):
            raise ValueError("the amplitude must satisfy |alpha| < 1 / (2 pi)")
        if not all(length > 0.0 for length in lengths):
            raise ValueError("the lengths must be positive")
        self.ndim = 2
        self.amplitude = float(amplitude)
        self.lengths = (float(lengths[0]), float(lengths[1]))
        self.bounds = ((0.0, 1.0), (0.0, 1.0))
        self.periodic = (False, False)
        self.kinks = ((), ())

    def _bump(self, xi: Any, eta: Any) -> Any:
        return self.amplitude * np.sin(2.0 * np.pi * xi) * np.sin(2.0 * np.pi * eta)

    def _formula(self) -> tuple[str, Any]:
        return "colella", (self.amplitude, *self.lengths)

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The Colella point of the logical one."""
        return compiled_points(self._formula(), logical)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The Jacobian: the derivatives of the two coordinates along the logical axes."""
        xi, eta = logical[0], logical[1]
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        tau = 2.0 * np.pi
        a = tau * self.amplitude
        s1, c1 = np.sin(tau * xi), np.cos(tau * xi)
        s2, c2 = np.sin(tau * eta), np.cos(tau * eta)
        lx, ly = self.lengths
        jacobian = np.zeros((2, 2) + shape)
        jacobian[0, 0] = lx * (1.0 + a * c1 * s2)
        jacobian[0, 1] = lx * a * s1 * c2
        jacobian[1, 0] = ly * a * c1 * s2
        jacobian[1, 1] = ly * (1.0 + a * s1 * c2)
        return jacobian

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """``L_x L_y (1 + 2 pi alpha sin 2 pi (xi + eta))``."""
        shape = np.broadcast_shapes(*(np.shape(values) for values in logical))
        tau = 2.0 * np.pi
        values = self.lengths[0] * self.lengths[1]
        values = values * (
            1.0 + tau * self.amplitude * np.sin(tau * (logical[0] + logical[1]))
        )
        return np.broadcast_to(np.asarray(values, dtype=float), shape).copy()

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point of a physical one, by Newton's method from the affine guess."""
        x, y = (
            np.asarray(physical[0], dtype=float),
            np.asarray(physical[1], dtype=float),
        )
        xi, eta = x / self.lengths[0], y / self.lengths[1]
        # a converged point stays as it is, so its value does not depend on the others
        active = np.ones(np.broadcast_shapes(x.shape, y.shape), dtype=bool)
        for _ in range(60):
            bump = self._bump(xi, eta)
            fx, fy = self.lengths[0] * (xi + bump), self.lengths[1] * (eta + bump)
            rx, ry = fx - x, fy - y
            jacobian = self.jacobian((xi, eta))
            det = jacobian[0, 0] * jacobian[1, 1] - jacobian[0, 1] * jacobian[1, 0]
            dxi = (jacobian[1, 1] * rx - jacobian[0, 1] * ry) / det
            deta = (-jacobian[1, 0] * rx + jacobian[0, 0] * ry) / det
            xi, eta = np.where(active, xi - dxi, xi), np.where(active, eta - deta, eta)
            active &= np.abs(dxi) + np.abs(deta) >= 1e-15
            if not active.any():
                break
        return xi, eta


class CoreDiscMap(CoordinateMap):
    r"""A disc of radius $R$ on one logical square, with a Cartesian core and no axis.

    The logical square $[0, 1]^2$ (axes $\xi, \eta$, and $z$ as the identity in 3D) is
    $u = 2\xi - 1$, $v = 2\eta - 1 \in [-1, 1]$. The core $|u|, |v| \le c$ is the square
    $[-a, a]^2$ by a scaling, so its cells are Cartesian and uniform. The frame around
    it is four blocks in a pinwheel, each a rotation by a quarter turn of the right block
    $u \in [c, 1]$, $v \in [-c, 1]$; the right block is the Coons patch of its four edges:
    the core's side (and the ray from the core's corner out to the circle at $45^\circ$)
    on the left, the ray from the other corner out to the circle at $-45^\circ$ at the
    bottom, and the circle itself on the top and the right (angle linear in the logical
    coordinate). Every kink of the map (the Jacobian jumps there) lies on one of the lines
    $u, v = \pm c$, which must be cell faces of the base lattice: with that, a finite-element
    solve is second order, as on a smooth map (a kink inside a cell makes it first order).

    $\det DF > 0$ inside, but vanishes at the four corners of the logical square: the
    boundary is a smooth circle there and the square's $90^\circ$ corner maps to $180^\circ$
    (as in the elliptic square-to-disc map). The hierarchy accepts that
    (``singular_corners``); the cells at the corners are degenerate.
    """

    singular_corners = True

    #: how far inside the square a corner is evaluated for the Jacobian (a fraction of the half width)
    corner_margin = 1e-3

    table_after = 3_000

    def __new__(
        cls,
        ndim: int = 2,
        core: float = 1.0 / 3.0,
        half_side: float = 0.45,
        radius: float = 1.0,
    ) -> Any:
        """The 2D core disc, or its extrusion on three axes."""
        if int(ndim) not in (2, 3):
            raise ValueError("the core-disc map is the 2D or the 3D one")
        if int(ndim) == 3:
            return Extruded(cls(2, core, half_side, radius))
        return super().__new__(cls)

    def __init__(
        self,
        ndim: int = 2,
        core: float = 1.0 / 3.0,
        half_side: float = 0.45,
        radius: float = 1.0,
    ) -> None:
        """The disc of ``radius`` whose core, ``core`` of the logical half width, is ``[-half_side, half_side]^2``."""
        if not 0.0 < core < 1.0:
            raise ValueError("the core's logical half width must be in (0, 1)")
        if not 0.0 < half_side < radius / np.sqrt(2.0):
            raise ValueError(
                "the square must lie inside the circle: 0 < half_side < radius / sqrt(2)"
            )
        self.ndim = 2
        self.core = float(core)
        self.half_side = float(half_side)
        self.radius = float(radius)
        self.bounds = ((0.0, 1.0), (0.0, 1.0))
        self.periodic = (False, False)
        # the logical positions of the kinks: the lines u, v = +-c of [0, 1]
        lines = ((1.0 - self.core) / 2.0, (1.0 + self.core) / 2.0)
        self.kinks = (lines, lines)

    def _right(self, u: Any, v: Any) -> tuple[Any, ...]:
        """The right block: the point and the derivatives along ``u`` and ``v``."""
        c, a, big = self.core, self.half_side, self.radius
        quarter = 0.25 * np.pi
        theta = quarter * c
        s = (u - c) / (1.0 - c)
        t = (v + c) / (1.0 + c)
        k = big / np.sqrt(2.0)
        # the edges and their derivatives along their own coordinate
        weight = np.clip((v - c) / (1.0 - c), 0.0, None)
        below = v <= c
        left_x = np.where(below, a, a + weight * (k - a))
        left_y = np.where(below, a * v / c, a + weight * (k - a))
        left_dx = np.where(below, 0.0, (k - a) / (1.0 - c))
        left_dy = np.where(below, a / c, (k - a) / (1.0 - c))
        wb = (u - c) / (1.0 - c)
        bottom_x, bottom_y = a + wb * (k - a), -a + wb * (a - k)
        bottom_dx, bottom_dy = (k - a) / (1.0 - c), (a - k) / (1.0 - c)
        phi_r = -quarter + (theta + quarter) * (v + c) / (1.0 + c)
        right_x, right_y = big * np.cos(phi_r), big * np.sin(phi_r)
        rate_r = (theta + quarter) / (1.0 + c)
        right_dx, right_dy = -right_y * rate_r, right_x * rate_r
        phi_t = quarter - quarter * (u - c)
        top_x, top_y = big * np.cos(phi_t), big * np.sin(phi_t)
        top_dx, top_dy = top_y * quarter, -top_x * quarter
        corners = (
            (a, -a),
            (k, -k),
            (k, k),
            (big * np.cos(theta), big * np.sin(theta)),
        )
        (c00x, c00y), (c10x, c10y), (c01x, c01y), (c11x, c11y) = (
            corners[0],
            corners[1],
            corners[2],
            corners[3],
        )
        bilinear_x = (
            (1 - s) * (1 - t) * c00x
            + s * (1 - t) * c10x
            + (1 - s) * t * c01x
            + s * t * c11x
        )
        bilinear_y = (
            (1 - s) * (1 - t) * c00y
            + s * (1 - t) * c10y
            + (1 - s) * t * c01y
            + s * t * c11y
        )
        sx = -(1 - t) * c00x + (1 - t) * c10x - t * c01x + t * c11x
        sy = -(1 - t) * c00y + (1 - t) * c10y - t * c01y + t * c11y
        tx = -(1 - s) * c00x - s * c10x + (1 - s) * c01x + s * c11x
        ty = -(1 - s) * c00y - s * c10y + (1 - s) * c01y + s * c11y
        x = (1 - s) * left_x + s * right_x + (1 - t) * bottom_x + t * top_x - bilinear_x
        y = (1 - s) * left_y + s * right_y + (1 - t) * bottom_y + t * top_y - bilinear_y
        fu_x = (right_x - left_x - sx) / (1 - c) + (1 - t) * bottom_dx + t * top_dx
        fu_y = (right_y - left_y - sy) / (1 - c) + (1 - t) * bottom_dy + t * top_dy
        fv_x = (1 - s) * left_dx + s * right_dx + (top_x - bottom_x - tx) / (1 + c)
        fv_y = (1 - s) * left_dy + s * right_dy + (top_y - bottom_y - ty) / (1 + c)
        return x, y, fu_x, fu_y, fv_x, fv_y

    def _in_plane(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The in-plane point and Jacobian: ``x``, ``y`` and ``DF`` with respect to the logical axes."""
        module = xp.get_array_module(*logical)
        values = [module.asarray(value, dtype=float) for value in logical]
        broadcast = module.broadcast_arrays(*values)
        shape = tuple(int(length) for length in broadcast[0].shape)
        positions = module.stack([value.ravel() for value in broadcast])
        positions = xp.kernels.as_kernel_array(positions, like=positions, dtype=float)
        count = positions.shape[1]
        point = module.empty((2, count), dtype=float)
        jacobian = module.empty((4, count), dtype=float)
        if count:
            _core_disc_map(
                positions,
                point,
                jacobian,
                self.core,
                self.half_side,
                self.radius,
            )
        return (
            point[0].reshape(shape),
            point[1].reshape(shape),
            jacobian.reshape((2, 2) + shape),
        )

    def _formula(self) -> tuple[str, Any]:
        return "core_disc", (self.core, self.half_side, self.radius)

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The point of the disc."""
        return compiled_points(self._formula(), logical)

    def _off_corners(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The points, the ones in a corner of the square moved ``corner_margin`` inside.

        ``DF`` is singular at the four corners, so its inverse (the metric of a lumped
        edge mass) is not defined there; a corner node is evaluated just inside, and
        every other point exactly.
        """
        module = xp.get_array_module(*logical)
        x = module.asarray(logical[0], dtype=float)
        y = module.asarray(logical[1], dtype=float)
        edge = 0.5 * (1.0 - self.corner_margin)
        corner = (module.abs(x - 0.5) > edge) & (module.abs(y - 0.5) > edge)
        x = module.where(corner, 0.5 + module.clip(x - 0.5, -edge, edge), x)
        y = module.where(corner, 0.5 + module.clip(y - 0.5, -edge, edge), y)
        return (x, y)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """``DF`` by the closed form of the Coons patch, rotated for each block."""
        _, _, in_plane = self._in_plane(self._off_corners(logical))
        return in_plane

    def det(self, logical: tuple[Any, ...]) -> np.ndarray:
        """The in-plane determinant (at the corner nodes: just inside, see ``jacobian``)."""
        _, _, jac = self._in_plane(self._off_corners(logical))
        return jac[0, 0] * jac[1, 1] - jac[0, 1] * jac[1, 0]

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point of a physical one: Newton from the sector's guess.

        A point beyond the circle goes beyond the square, on the ray through the
        logical centre, so that it is found outside the domain. Every point is
        iterated by itself: its result does not depend on the others in the arrays.
        """
        x = np.asarray(physical[0], dtype=float)
        y = np.asarray(physical[1], dtype=float)
        a, big, c = self.half_side, self.radius, self.core
        theta = np.arctan2(y, x)
        sector = np.floor((theta + 0.25 * np.pi) / (0.5 * np.pi))
        angle = theta - sector * 0.5 * np.pi  # the angle in the right sector
        inner = a / np.cos(angle)
        radius = np.hypot(x, y)
        u = c + (1.0 - c) * np.clip((radius - inner) / (big - inner), 0.0, 1.0)
        v = np.clip(angle / (0.25 * np.pi), -1.0, 1.0)
        # Newton in the right block of the point's sector, restarted from a few other
        # guesses where it has not converged (near a corner det DF is small)
        ang = sector * 0.5 * np.pi
        cq, sq = np.cos(ang), np.sin(ang)
        target_x = np.cos(-ang) * x - np.sin(-ang) * y
        target_y = np.sin(-ang) * x + np.cos(-ang) * y
        # beyond the circle (more than round-off) the point of the circle is found first
        beyond = np.where(radius > big * (1.0 + 1e-12), radius / big, 1.0)
        target_x, target_y = target_x / beyond, target_y / beyond
        ur, vr = np.clip(u, c, 1.0), np.clip(v, -c, 1.0)
        best = None
        # the core has a closed form (below), and is no part of the block: Newton would never end
        in_core = (np.abs(x) <= a) & (np.abs(y) <= a)
        active = np.array(~in_core)
        for scale in (1.0, 0.7, 0.4, 0.15):
            if best is not None:
                bad = (best[2] > 1e-12) & ~in_core
                if not bad.any():
                    break
                start_u = c + (1.0 - c) * scale * (0.5 + 0.5 * np.sign(ur))
                ur = np.where(bad, np.clip(start_u, c, 1.0), best[0])
                vr = np.where(bad, np.clip(vr * scale, -c, 1.0), best[1])
                active = np.array(bad)
            for _ in range(80):
                bx, by, fux, fuy, fvx, fvy = self._right(ur, vr)
                rx, ry = bx - target_x, by - target_y
                det = fux * fvy - fvx * fuy
                det = np.where(np.abs(det) < 1e-300, 1e-300, det)
                dur = (fvy * rx - fvx * ry) / det
                dvr = (-fuy * rx + fux * ry) / det
                ur = np.where(active, np.clip(ur - dur, c, 1.0), ur)
                vr = np.where(active, np.clip(vr - dvr, -c, 1.0), vr)
                active = active & (np.abs(dur) + np.abs(dvr) >= 1e-15)
                if not active.any():
                    break
            bx, by = self._right(ur, vr)[:2]
            error = np.hypot(bx - target_x, by - target_y)
            if best is None:
                best = (ur, vr, error)
            else:
                better = error < best[2]
                best = (
                    np.where(better, ur, best[0]),
                    np.where(better, vr, best[1]),
                    np.minimum(error, best[2]),
                )
        ur, vr = best[0], best[1]
        u_full = cq * ur - sq * vr
        v_full = sq * ur + cq * vr
        u_core, v_core = x * c / a, y * c / a
        u_full = np.where(in_core, u_core, u_full)
        v_full = np.where(in_core, v_core, v_full)
        # and then moved beyond the square by the same factor
        u_full, v_full = u_full * beyond, v_full * beyond
        # the turn back from the sector rounds: a point of the wall stays on it
        inside = beyond == 1.0
        u_full = np.where(inside, np.clip(u_full, -1.0, 1.0), u_full)
        v_full = np.where(inside, np.clip(v_full, -1.0, 1.0), v_full)
        xi, eta = 0.5 * (u_full + 1.0), 0.5 * (v_full + 1.0)
        return xi, eta


class TokamakMap(Shaped):
    r"""A D-shaped tokamak cross-section on one logical square, without an axis singularity.

    The map is a `Shaped` `CoreDiscMap`; in 3D it is the `Torus` of that map, with the
    toroidal angle $\varphi$ on $[0, 2\pi)$:

    $$
    R = R_0 + a\,(p - \delta q^2), \qquad Z = \kappa a\, q, \qquad
    F(\xi, \eta, \varphi) = (R\cos\varphi, -R\sin\varphi, Z).
    $$

    The circle $(\cos\theta, \sin\theta)$ of the `CoreDiscMap` becomes the usual D: its
    top and bottom lie at $R = R_0 - \delta a$, $Z = \pm\kappa a$. It is Miller's boundary
    $R = R_0 + a\cos(\theta + \delta\sin\theta)$ to first order in $\delta$.

    In 2D the physical axes are $(R, Z)$ and the measure is $dR\,dZ$: the weight $R$ of
    the torus is the caller's, as a coefficient of the solver. The boundary of the domain
    is the D, but the logical lines inside do not follow flux surfaces, and the magnetic
    axis is an ordinary point of the core. The kinks and the four degenerate cells at the
    boundary are those of the `CoreDiscMap`: the lines of its core must be cell faces of
    the base lattice.
    """

    singular_corners = True

    def __new__(
        cls,
        ndim: int = 2,
        major_radius: float = 3.0,
        minor_radius: float = 1.0,
        elongation: float = 1.7,
        triangularity: float = 0.33,
        core: float = 1.0 / 3.0,
        half_side: float = 0.45,
    ) -> Any:
        """The 2D D-shaped section, or its torus on three axes."""
        if int(ndim) not in (2, 3):
            raise ValueError("the tokamak map is the 2D or the 3D one")
        if int(ndim) == 3:
            return Torus(
                cls(
                    2,
                    major_radius,
                    minor_radius,
                    elongation,
                    triangularity,
                    core,
                    half_side,
                )
            )
        return super().__new__(cls)

    def __init__(
        self,
        ndim: int = 2,
        major_radius: float = 3.0,
        minor_radius: float = 1.0,
        elongation: float = 1.7,
        triangularity: float = 0.33,
        core: float = 1.0 / 3.0,
        half_side: float = 0.45,
    ) -> None:
        """The D of the given shape; ``core`` and ``half_side`` are those of the unit disc."""
        if not minor_radius > 0.0 or not elongation > 0.0:
            raise ValueError("the minor radius and the elongation must be positive")
        if not -1.0 < triangularity < 1.0:
            raise ValueError("the triangularity must be in (-1, 1)")
        # the innermost point of the boundary: cos(theta) - delta sin(theta)^2 is
        # smallest at theta = pi, or off the midplane for delta > 1/2
        reach = 1.0
        if triangularity > 0.5:
            reach = triangularity + 0.25 / triangularity
        if not major_radius > reach * minor_radius:
            raise ValueError("the cross-section must not reach the axis R = 0")
        self.ndim = 2
        self.core = float(core)
        self.half_side = float(half_side)
        super().__init__(
            CoreDiscMap(2, core=core, half_side=half_side),
            major_radius,
            minor_radius,
            elongation,
            triangularity,
        )


class SquareRingMap(CoordinateMap):
    r"""A ring between two squares whose middle line is a circle, to join Cartesian meshes.

    The logical coordinates are $s \in [0, 2]$ outwards and $t \in [0, 4]$ around, one unit
    of $t$ per side of the squares, from the corner at $-45^\circ$ counterclockwise. The line
    $s = 0$ is the square of half side $a$, $s = 1$ the circle of radius $r$ and $s = 2$ the
    square of half side $b$, with straight lines between them. On the right side, with
    $u = 2t - 1$:

    $$
    F = (1 - w)\,r\,\Big(\cos\frac{\pi u}{4}, \sin\frac{\pi u}{4}\Big) + w\,L\,(1, u), \qquad
    (w, L) = \begin{cases} (1 - s, a) & s \le 1 \\ (s - 1, b) & s \ge 1, \end{cases}
    $$

    and the other three sides follow by quarter turns. Cells uniform in $t$ put equally
    spaced nodes on both squares, where they coincide with those of Cartesian meshes
    inside and outside (`JoinedPoisson`). The ring needs no axis. The Jacobian jumps at $s = 1$
    and on the diagonals (integer $t$), which must be cell faces of the base lattice (``kinks``).
    """

    table_after = 60_000

    def __init__(
        self,
        ndim: int = 2,
        inner: float = 0.5,
        radius: float = 0.8,
        outer: float = 1.0,
        center: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        """The ring between the squares of half sides ``inner`` and ``outer`` around ``center``."""
        if int(ndim) != 2:
            raise ValueError("the square-ring map is a 2D one")
        if not np.isfinite([outer, *center]).all():
            raise ValueError("the outer half side and the center must be finite")
        if not 0.0 < np.sqrt(2.0) * inner < radius < outer:
            raise ValueError(
                "the circle must lie between the squares: "
                "0 < sqrt(2) inner < radius < outer"
            )
        self.ndim = 2
        self.inner = float(inner)
        self.radius = float(radius)
        self.outer = float(outer)
        self.center = (float(center[0]), float(center[1]))
        self.bounds = ((0.0, 2.0), (0.0, 4.0))
        self.periodic = (False, True)
        self.kinks = ((1.0,), (0.0, 1.0, 2.0, 3.0))

    @staticmethod
    def _turn(side: np.ndarray, x: Any, y: Any) -> tuple[Any, Any]:
        """The vector turned by ``side`` quarter turns (exactly: no sine of a multiple of pi)."""
        cosine = np.array([1.0, 0.0, -1.0, 0.0])[side]
        sine = np.array([0.0, 1.0, 0.0, -1.0])[side]
        return cosine * x - sine * y, sine * x + cosine * y

    def _parts(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The side, the weight and half side of the square, its slope, and ``u``."""
        s, t = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in logical))
        around = np.mod(t, 4.0)
        side = np.minimum(np.floor(around).astype(int), 3)
        inside = s <= 1.0
        weight = np.where(inside, 1.0 - s, s - 1.0)
        half = np.where(inside, self.inner, self.outer)
        return (
            side,
            weight,
            half,
            np.where(inside, -1.0, 1.0),
            2.0 * (around - side) - 1.0,
        )

    def _formula(self) -> tuple[str, Any]:
        return "square_ring", (self.inner, self.radius, self.outer, *self.center)

    def physical(self, logical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The blend of the circle and the square."""
        return compiled_points(self._formula(), logical)

    def jacobian(self, logical: tuple[Any, ...]) -> np.ndarray:
        """Outwards from the circle to the square (or back), and along both."""
        side, weight, half, slope, u = self._parts(logical)
        cosine, sine = np.cos(np.pi / 4.0 * u), np.sin(np.pi / 4.0 * u)
        out = self._turn(
            side,
            slope * (half - self.radius * cosine),
            slope * (half * u - self.radius * sine),
        )
        arc = (1.0 - weight) * self.radius * np.pi / 2.0
        along = self._turn(side, -arc * sine, arc * cosine + 2.0 * weight * half)
        return np.stack([np.stack([out[0], along[0]]), np.stack([out[1], along[1]])])

    def inverse(self, physical: tuple[Any, ...]) -> tuple[Any, ...]:
        """The logical point, from one scalar equation for ``u`` on the point's side.

        For a given ``u`` the abscissa fixes the weight, and the error of the
        ordinate changes sign between the two diagonals: bisection cannot fail.
        A point inside the inner square gets ``s < 0``, one outside the outer ``s > 2``.
        """
        x, y = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in physical))
        x, y = x - self.center[0], y - self.center[1]
        side = np.where(
            np.abs(x) >= np.abs(y), np.where(x >= 0.0, 0, 2), np.where(y >= 0.0, 1, 3)
        )
        inside = np.hypot(x, y) <= self.radius
        half = np.where(inside, self.inner, self.outer)
        x, y = self._turn((4 - side) % 4, x, y)
        low, high = np.full(x.shape, -1.0), np.ones(x.shape)
        for _ in range(54):  # down to the spacing of the doubles
            u = 0.5 * (low + high)
            cosine, sine = np.cos(np.pi / 4.0 * u), np.sin(np.pi / 4.0 * u)
            weight = (x - self.radius * cosine) / (half - self.radius * cosine)
            above = (1.0 - weight) * self.radius * sine + weight * half * u > y
            low, high = np.where(above, low, u), np.where(above, u, high)
        u = 0.5 * (low + high)
        cosine = np.cos(np.pi / 4.0 * u)
        weight = (x - self.radius * cosine) / (half - self.radius * cosine)
        return (
            np.where(inside, 1.0 - weight, 1.0 + weight),
            np.mod(side + 0.5 * (u + 1.0), 4.0),
        )


#: The registered maps (`register_map`): a hierarchy takes them by name, a file keeps them.
MAPS: dict[str, type[CoordinateMap]] = {
    "identity": IdentityMap,
    "annulus": AnnulusMap,
    "colella": ColellaMap,
    "core_disc": CoreDiscMap,
    "tokamak": TokamakMap,
    "square_ring": SquareRingMap,
    "extruded": Extruded,
    "torus": Torus,
    "shaped": Shaped,
}


def quadrature(order: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Gauss–Legendre points on ``[0, 1]`` and their weights.

    ``order`` points integrate polynomials of degree ``2 order - 1`` exactly;
    three points per axis are enough for the annulus, whose Jacobian is linear
    in the radius.
    """
    if int(order) != order or order < 1:
        raise ValueError("the quadrature order must be a positive integer")
    points, weights = np.polynomial.legendre.leggauss(int(order))
    return 0.5 * (points + 1.0), 0.5 * weights


def cell_measures(
    mapping: CoordinateMap,
    lower: tuple[Any, ...],
    span: tuple[Any, ...],
    order: int = 3,
) -> np.ndarray:
    r"""$\int \det DF\, d\xi$ over logical cells: ``lower`` and ``span`` per axis.

    ``lower`` and ``span`` hold one array per logical axis, broadcastable against
    each other; the result has their common shape. The integral is the physical
    volume of the mapped cell.
    """
    xi, weights = quadrature(order)
    lower = tuple(np.asarray(value, dtype=float) for value in lower)
    span = tuple(np.asarray(value, dtype=float) for value in span)
    shape = np.broadcast_shapes(
        *(np.shape(value) for value in lower),
        *(np.shape(value) for value in span),
    )
    logical = np.ones(shape)
    for axis in range(mapping.ndim):
        logical = logical * span[axis]
    volume = np.zeros(shape)
    for index in np.ndindex(*(xi.size,) * mapping.ndim):
        points = tuple(
            lower[axis] + span[axis] * xi[index[axis]] for axis in range(mapping.ndim)
        )
        weight = float(np.prod([weights[i] for i in index]))
        volume += weight * mapping.det(points) * logical
    return volume


def face_measures(
    mapping: CoordinateMap,
    axis: int,
    position: tuple[Any, ...],
    span: tuple[Any, ...],
    order: int = 3,
) -> np.ndarray:
    r"""$\int \sqrt{\det G\, G^{-1}_{aa}}\, d\xi_\perp$ over logical faces.

    ``position`` is the logical position of the face along ``axis`` (an array per
    axis, broadcastable), ``span`` the logical extents of the face along the
    other axes. The result is the physical area of the mapped face.
    """
    xi, weights = quadrature(order)
    position = tuple(np.asarray(value, dtype=float) for value in position)
    span = tuple(np.asarray(value, dtype=float) for value in span)
    others = [other for other in range(mapping.ndim) if other != axis]
    shape = np.broadcast_shapes(
        *(np.shape(value) for value in position),
        *(np.shape(span[other]) for other in others),
    )
    logical = np.ones(shape)
    for other in others:
        logical = logical * span[other]
    area = np.zeros(shape)
    for index in np.ndindex(*(xi.size,) * len(others)):
        points = list(position)
        for k, other in enumerate(others):
            points[other] = position[other] + span[other] * xi[index[k]]
        points = tuple(points)
        if type(mapping).geometry is not CoordinateMap.geometry:
            determinant, _, inverse, _ = mapping.geometry(
                points, metric=False, inverse_metric=True, cofactor=False
            )
            assert inverse is not None
        else:
            determinant = mapping.det(points)
            inverse = mapping.inverse_metric(points)
        jacobian = determinant * np.sqrt(inverse[axis, axis])
        weight = float(np.prod([weights[i] for i in index]))
        area += weight * jacobian * logical
    return area


_Map = TypeVar("_Map", bound=type[CoordinateMap])


def register_map(name: str) -> Callable[[_Map], _Map]:
    """A class decorator that registers a map under ``name``.

    `AMRHierarchy` then takes the map by its name, and `AMRHierarchy.load` builds it again
    from the `CoordinateMap.parameters` in the file:

        @register_map("miller_ring")
        class MillerRing(CoordinateMap): ...

    The program that loads the file has to register the map too, for example by importing
    the module that defines it. A class defined again (a notebook cell that runs twice)
    replaces the one before; a name of another class is refused.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"a map is registered under a name, got {name!r}")

    def register(cls: _Map) -> _Map:
        if not isinstance(cls, type) or not issubclass(cls, CoordinateMap):
            raise TypeError(f"only a CoordinateMap can be registered, got {cls!r}")
        there = MAPS.get(name)
        if there is not None and (there.__module__, there.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            raise ValueError(
                f"the name {name!r} is taken by the map {there.__qualname__}"
            )
        MAPS[name] = cls
        return cls

    return register


def _map_by_name(name: str, ndim: int) -> CoordinateMap:
    """The registered map ``name`` with its default parameters."""
    if name not in MAPS:
        raise ValueError(f"map must be one of {sorted(MAPS)}, got {name!r}")
    accepted = _constructor_parameters(MAPS[name])
    needed = [
        key
        for key, parameter in accepted.items()
        if parameter.default is inspect.Parameter.empty and key != "ndim"
    ]
    if needed:
        raise ValueError(
            f"the map {name!r} has no default for {needed}: pass a "
            f"{MAPS[name].__qualname__} instead of its name"
        )
    return MAPS[name](**({"ndim": ndim} if "ndim" in accepted else {}))


def map_of(value: Any, ndim: int) -> CoordinateMap | None:
    """The map given by ``value``: ``None``, a `CoordinateMap`, or its name."""
    if value is None:
        return None
    if isinstance(value, str):
        value = _map_by_name(value, ndim)
    if not isinstance(value, CoordinateMap):
        raise ValueError(f"map must be a CoordinateMap, got {type(value).__name__}")
    for name in ("physical", "jacobian", "inverse"):
        if not callable(getattr(value, name, None)):
            raise ValueError(f"the map must provide {name}()")
    if value.ndim != ndim:
        raise ValueError(
            f"a {ndim}D hierarchy needs a {ndim}D map, got a {value.ndim}D one"
        )
    return value
