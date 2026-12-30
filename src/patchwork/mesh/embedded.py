"""Embedded bodies on patches and the cut-cell measures of Cartesian boxes.

An `EmbeddedBody` is a solid body to subtract from the fluid domain: a
simgeometry shape (`from_simgeometry`), an analytic signed level-set callback
(`implicit_body`) or a Boolean membership callback (`membership_body`). A body
is closed where its level set is non-positive (or where its membership test is
true); it has finite bounds and may be inverted. `embedded_body` dispatches to
the adapters.

`measure_boxes` integrates the body indicator over axis-aligned boxes (leaf
cells, faces or sub-boxes): it returns the body volume fraction and the body's
centroid, clipped to non-negative values, with no NaN. On a box where the body
is entirely inside or entirely outside, the fraction is exactly one or zero.
Otherwise the box is split at the body bounds and at the body's crossings of
the box edges, and integrated by Gauss-Legendre in all but one transverse
direction and by exact root finding of the inside intervals along the last
direction: second order or better for a smooth curved boundary, exact to
round-off where an aligned box lies wholly inside or outside, and resolved
even for tiny corner slivers. `order` Gauss points per transverse axis and
`samples` sub-intervals along a line set the resolution; features thinner than
a sampling interval can still be missed.

All callbacks receive host NumPy coordinates ``(ndim, n)`` in component-major
order and return host arrays of length ``n``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import cunumpy as xp
import numpy as np

#: Tolerance of a normalized line parameter in root finding.
_ROOT_TOL = 1e-15
#: Most root-finding steps (Illinois/secant while the bracket narrows, then bisection).
_MAX_ROOT_STEPS = 60
#: Fraction near zero or one snapped after integration (tiny slivers down to 1e-12 stay).
_SNAP = 1e-14


def _bounds(
    ndim: int,
    lower_bound: Sequence[float],
    upper_bound: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Validate a pair of finite coordinate bounds for ``ndim`` axes."""
    if int(ndim) != ndim or not 1 <= int(ndim) <= 3:
        raise ValueError("an embedded body needs 1, 2 or 3 dimensions")
    ndim = int(ndim)
    lower = np.asarray(lower_bound, dtype=float)
    upper = np.asarray(upper_bound, dtype=float)
    if lower.shape != (ndim,) or upper.shape != (ndim,):
        raise ValueError(
            f"bounds need {ndim} entries per axis, got {lower.shape} and {upper.shape}"
        )
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError("bounds must be finite")
    if np.any(upper < lower):
        raise ValueError("each upper bound must not be below its lower bound")
    return tuple(float(v) for v in lower), tuple(float(v) for v in upper)


class EmbeddedBody:
    """A closed solid body in 1D, 2D or 3D with finite bounds.

    Attributes:
        ndim: Number of dimensions.
        lower_bound, upper_bound: Finite coordinate bounds of the body.
        has_level_set: Whether ``level_set`` is available (negative inside).
        lipschitz: Known Lipschitz constant of ``level_set`` (``1.0`` for
            simgeometry level sets), or ``None`` when unknown. Used only for
            quick full/outside classification.
        inverted: Whether the body is the complement of its geometry. The
            constructor applies it to both callbacks exactly once: membership
            is closed by a non-positive level set when one is given, otherwise
            it is the ``contains`` callback, negated for an inverted body.
        level_set_exact: Whether ``level_set`` is an exact signed distance
            (unit gradient), carried as metadata from simgeometry shapes.
    """

    def __init__(
        self,
        ndim: int,
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        contains: Callable[[np.ndarray], np.ndarray],
        *,
        level_set: Callable[[np.ndarray], np.ndarray] | None = None,
        lipschitz: float | None = None,
        inverted: bool = False,
        name: str = "",
        level_set_exact: bool = False,
    ) -> None:
        """Build a body from a membership callback and an optional level set."""
        if not callable(contains):
            raise TypeError("contains must be callable")
        if level_set is not None and not callable(level_set):
            raise TypeError("level_set must be callable or None")
        if lipschitz is not None and (not np.isfinite(lipschitz) or lipschitz <= 0.0):
            raise ValueError("lipschitz must be a positive finite number or None")
        self.ndim = int(ndim)
        self.lower_bound, self.upper_bound = _bounds(ndim, lower_bound, upper_bound)
        self._contains_callback = contains
        self._level_set_callback = level_set
        self.lipschitz = None if lipschitz is None else float(lipschitz)
        self.inverted = bool(inverted)
        self.name = name
        self.level_set_exact = bool(level_set_exact)

    @property
    def has_level_set(self) -> bool:
        """Whether the body provides a signed level set."""
        return self._level_set_callback is not None

    @property
    def bounding_box(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The ``(lower, upper)`` bounds."""
        return self.lower_bound, self.upper_bound

    def _check_points(self, points: Any) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[0] != self.ndim:
            raise ValueError(
                f"expected points of shape ({self.ndim}, n), got {points.shape}"
            )
        return points

    def contains_points(self, points: Any) -> np.ndarray:
        """Body membership at the ``(ndim, n)`` host points.

        With a level set the body is closed at its non-positive set, including
        the boundary; without one the ``contains`` callback decides (negated
        when inverted).
        """
        points = self._check_points(points)
        if points.shape[1] == 0:
            return np.zeros(0, dtype=bool)
        if self._level_set_callback is not None:
            return self.level_set(points) <= 0.0
        mask = np.asarray(self._contains_callback(points), dtype=bool)
        if mask.shape != (points.shape[1],):
            raise ValueError(
                f"contains callback must return ({points.shape[1]},) values, "
                f"got {mask.shape}"
            )
        return ~mask if self.inverted else mask

    def level_set(self, points: Any) -> np.ndarray:
        """Signed level-set values (negative inside), ``(n,)``."""
        callback = self._level_set_callback
        if callback is None:
            raise NotImplementedError(f"{type(self).__name__} has no level set")
        points = self._check_points(points)
        if points.shape[1] == 0:
            return np.zeros(0, dtype=float)
        values = np.asarray(callback(points), dtype=float)
        if values.shape != (points.shape[1],):
            raise ValueError(
                f"level_set callback must return ({points.shape[1]},) values, "
                f"got {values.shape}"
            )
        return -values if self.inverted else values

    def contains(self, coords: Sequence[float]) -> bool:
        """Whether one coordinate tuple is inside the body."""
        point = np.asarray(coords, dtype=float)
        if point.shape != (self.ndim,):
            raise ValueError(
                f"expected {self.ndim} coordinates, got shape {point.shape}"
            )
        return bool(self.contains_points(point[:, None])[0])

    @classmethod
    def from_shape(cls, shape: Any, *, ndim: int | None = None) -> EmbeddedBody:
        """Adapt a simgeometry shape (or any object with its geometry interface)."""
        return from_simgeometry(shape, ndim=ndim)

    @classmethod
    def from_level_set(
        cls,
        level_set: Callable[[np.ndarray], np.ndarray],
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        *,
        ndim: int | None = None,
        lipschitz: float | None = None,
        inverted: bool = False,
        exact: bool = False,
    ) -> EmbeddedBody:
        """Build a body from a signed level set (negative inside)."""
        return implicit_body(
            level_set,
            lower_bound,
            upper_bound,
            ndim=ndim,
            lipschitz=lipschitz,
            inverted=inverted,
            exact=exact,
        )

    @classmethod
    def from_membership(
        cls,
        inside: Callable[[np.ndarray], np.ndarray],
        lower_bound: Sequence[float],
        upper_bound: Sequence[float],
        *,
        ndim: int | None = None,
        inverted: bool = False,
    ) -> EmbeddedBody:
        """Build a body from a Boolean membership callback."""
        return membership_body(
            inside,
            lower_bound,
            upper_bound,
            ndim=ndim,
            inverted=inverted,
        )


def _shape_ndim(shape: Any) -> int:
    ndim = getattr(shape, "ndim", None)
    if ndim is None or int(ndim) != ndim or not 1 <= int(ndim) <= 3:
        raise ValueError(f"a shape needs ndim in (1, 2, 3), got {ndim!r}")
    return int(ndim)


def _shape_bounds(shape: Any, ndim: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lower = getattr(shape, "lower_bound", None)
    upper = getattr(shape, "upper_bound", None)
    if lower is None or upper is None:
        box = getattr(shape, "bounding_box", None)
        if box is not None:
            lower = getattr(box, "lower_bound", lower)
            upper = getattr(box, "upper_bound", upper)
    if lower is None or upper is None:
        raise ValueError("a shape needs lower_bound and upper_bound")
    lower_values = np.asarray(lower, dtype=float)
    upper_values = np.asarray(upper, dtype=float)
    return _bounds(
        ndim,
        tuple(float(value) for value in lower_values),
        tuple(float(value) for value in upper_values),
    )


def from_simgeometry(shape: Any, *, ndim: int | None = None) -> EmbeddedBody:
    """Adapt a simgeometry shape to an `EmbeddedBody`.

    Accepts any object with ``ndim``, finite ``lower_bound``/``upper_bound`` and
    ``contains_points`` (component-major ``(ndim, n)`` points) or scalar
    ``contains``, plus an optional level set (``has_level_set`` and
    ``level_set``). A simgeometry level set is a signed distance or a bound on
    it and is treated as 1-Lipschitz. An empty shape (a missing shape or a
    `GeometryCollection` without objects) raises ``ValueError``; a shape whose
    dimension differs from ``ndim`` raises ``ValueError``. Zero-volume bounds
    (lower equal to upper) are accepted.
    """
    if shape is None:
        raise ValueError("empty shape: got None")
    named = getattr(shape, "named_objects", None)
    if named is not None and len(named) == 0:
        raise ValueError("empty shape: GeometryCollection has no objects")
    shape_dim = _shape_ndim(shape)
    if ndim is not None and shape_dim != int(ndim):
        raise ValueError(f"shape is {shape_dim}D but the hierarchy is {int(ndim)}D")
    lower, upper = _shape_bounds(shape, shape_dim)
    inverted = bool(getattr(shape, "inverted", False))
    has_level = bool(getattr(shape, "has_level_set", False)) and callable(
        getattr(shape, "level_set", None)
    )
    vectorized = callable(getattr(shape, "contains_points", None))
    scalar = callable(getattr(shape, "contains", None))
    if not (vectorized or scalar):
        raise ValueError(
            f"{type(shape).__name__} has neither contains_points nor contains"
        )

    def _contains(points: np.ndarray) -> np.ndarray:
        if vectorized:
            result = shape.contains_points(points)
            mask = np.asarray(xp.to_numpy(result), dtype=bool)
        else:
            mask = np.array(
                [
                    bool(shape.contains(tuple(points[:, i])))
                    for i in range(points.shape[1])
                ],
                dtype=bool,
            )
        return ~mask if inverted else mask

    level_callback: Callable[[np.ndarray], np.ndarray] | None = None
    if has_level:

        def _shape_level(points: np.ndarray) -> np.ndarray:
            result = xp.to_numpy(shape.level_set(points))
            values = np.asarray(result, dtype=float)
            return -values if inverted else values

        level_callback = _shape_level

    return EmbeddedBody(
        shape_dim,
        lower,
        upper,
        _contains,
        level_set=level_callback,
        lipschitz=1.0 if has_level else None,
        inverted=inverted,
        name=type(shape).__name__,
        level_set_exact=bool(getattr(shape, "level_set_exact", False))
        if has_level
        else False,
    )


def implicit_body(
    level_set: Callable[[np.ndarray], np.ndarray],
    lower_bound: Sequence[float],
    upper_bound: Sequence[float],
    *,
    ndim: int | None = None,
    lipschitz: float | None = None,
    inverted: bool = False,
    exact: bool = False,
) -> EmbeddedBody:
    """Build an `EmbeddedBody` from an analytic signed level-set callback.

    ``level_set(points)`` maps host component-major points ``(ndim, n)`` to
    ``(n,)`` signed values, negative inside the body. If ``lipschitz`` is given
    the callback is assumed to be that Lipschitz and is used for quick
    classification; if ``None``, no quick classification is done and every box
    near the bounds is integrated. ``inverted`` swaps inside and outside.
    """
    if not callable(level_set):
        raise TypeError("level_set must be callable")
    lower = np.asarray(lower_bound, dtype=float)
    if ndim is None:
        ndim = int(lower.shape[0]) if lower.ndim == 1 else 0
    if int(ndim) != ndim or not 1 <= int(ndim) <= 3:
        raise ValueError("an embedded body needs 1, 2 or 3 dimensions")
    dim = int(ndim)
    lower, upper = _bounds(dim, lower_bound, upper_bound)

    def _level(points: np.ndarray) -> np.ndarray:
        raw = np.asarray(level_set(points), dtype=float)
        if raw.shape != (points.shape[1],):
            raise ValueError(
                f"level_set callback must return ({points.shape[1]},) values, "
                f"got {raw.shape}"
            )
        return raw

    def _contains(points: np.ndarray) -> np.ndarray:
        return _level(points) <= 0.0

    return EmbeddedBody(
        dim,
        lower,
        upper,
        _contains,
        level_set=_level,
        lipschitz=lipschitz,
        inverted=inverted,
        name="implicit",
        level_set_exact=exact,
    )


def membership_body(
    inside: Callable[[np.ndarray], np.ndarray],
    lower_bound: Sequence[float],
    upper_bound: Sequence[float],
    *,
    ndim: int | None = None,
    inverted: bool = False,
) -> EmbeddedBody:
    """Build an `EmbeddedBody` from a Boolean membership callback.

    ``inside(points)`` maps host component-major points ``(ndim, n)`` to
    ``(n,)`` truth values. ``inverted`` swaps inside and outside.
    """
    if not callable(inside):
        raise TypeError("inside must be callable")
    lower = np.asarray(lower_bound, dtype=float)
    if ndim is None:
        ndim = int(lower.shape[0]) if lower.ndim == 1 else 0
    if int(ndim) != ndim or not 1 <= int(ndim) <= 3:
        raise ValueError("an embedded body needs 1, 2 or 3 dimensions")
    dim = int(ndim)
    lower, upper = _bounds(dim, lower_bound, upper_bound)

    def _contains(points: np.ndarray) -> np.ndarray:
        mask = np.asarray(inside(points), dtype=bool)
        if mask.shape != (points.shape[1],):
            raise ValueError(
                f"inside callback must return ({points.shape[1]},) values, "
                f"got {mask.shape}"
            )
        return mask

    return EmbeddedBody(
        dim,
        lower,
        upper,
        _contains,
        level_set=None,
        lipschitz=None,
        inverted=inverted,
        name="membership",
    )


def embedded_body(
    source: Any,
    lower_bound: Sequence[float] | None = None,
    upper_bound: Sequence[float] | None = None,
    *,
    kind: str = "membership",
    lipschitz: float | None = None,
    inverted: bool = False,
    ndim: int | None = None,
    exact: bool = False,
) -> EmbeddedBody:
    """Factory: an `EmbeddedBody`, a simgeometry shape, or a callback body.

    With no bounds, ``source`` is adapted as a shape (`from_simgeometry`). With
    bounds, ``source`` is a callable: ``kind="membership"`` (the default) wraps
    a Boolean membership callback and ``kind="level_set"`` an analytic signed
    level set (``negative`` inside, optionally with ``lipschitz``). ``inverted``
    and ``ndim`` are passed through.
    """
    if isinstance(source, EmbeddedBody):
        if lower_bound is not None or upper_bound is not None:
            raise ValueError("an EmbeddedBody already has its bounds")
        return source
    if lower_bound is None and upper_bound is None:
        if kind != "membership" or lipschitz is not None or inverted or exact:
            raise ValueError(
                "shape adaptation takes no kind, lipschitz, inverted or exact arguments"
            )
        return from_simgeometry(source, ndim=ndim)
    if lower_bound is None or upper_bound is None:
        raise ValueError("give both lower_bound and upper_bound for a callable body")
    if kind == "membership":
        if lipschitz is not None or exact:
            raise ValueError("a membership body has no level set to bound")
        return membership_body(
            source,
            lower_bound,
            upper_bound,
            ndim=ndim,
            inverted=inverted,
        )
    if kind == "level_set":
        return implicit_body(
            source,
            lower_bound,
            upper_bound,
            ndim=ndim,
            lipschitz=lipschitz,
            inverted=inverted,
            exact=exact,
        )
    raise ValueError("kind must be 'membership' or 'level_set'")


def _periodic_body(
    body: EmbeddedBody,
    lower_bound: Sequence[float],
    upper_bound: Sequence[float],
    periodic: Sequence[bool],
) -> EmbeddedBody:
    """Repeat ``body`` periodically inside the domain ``lower_bound..upper_bound``.

    A non-inverted body on periodic axes is evaluated at every image whose
    bounds overlap the domain, and the union of the images is the body. An
    inverted body on a periodic axis has no bounded periodic extension and is
    refused.
    """
    periodic = tuple(bool(flag) for flag in periodic)
    if not any(periodic):
        return body
    if body.inverted:
        raise ValueError(
            "a periodic domain cannot repeat an inverted embedded body: "
            "its complement is unbounded; use an explicit shape"
        )
    lower = np.asarray(lower_bound, dtype=float)
    upper = np.asarray(upper_bound, dtype=float)
    domain = upper - lower
    body_lower = np.asarray(body.lower_bound, dtype=float)
    body_upper = np.asarray(body.upper_bound, dtype=float)
    shifts_per_axis: list[np.ndarray] = []
    for axis in range(body.ndim):
        if not periodic[axis]:
            shifts_per_axis.append(np.array([0.0]))
            continue
        period = float(domain[axis])
        if period <= 0.0:
            raise ValueError("periodic domain length must be positive")
        k_lo = int(np.floor((lower[axis] - body_upper[axis]) / period)) - 1
        k_hi = int(np.ceil((upper[axis] - body_lower[axis]) / period)) + 1
        shifts_per_axis.append(np.arange(k_lo, k_hi + 1) * period)
    count = int(np.prod([len(values) for values in shifts_per_axis]))
    if count == 0:
        raise ValueError("no periodic image of the body overlaps the domain")
    if count > 4096:
        raise ValueError(
            f"the body needs {count} periodic images across the domain: "
            "the body is much wider than the periodic domain"
        )
    shifts = [np.asarray(values) for values in itertools.product(*shifts_per_axis)]
    shift_array = np.array(shifts, dtype=float)  # (k, ndim)
    # bounds of the union of image boxes clipped to the domain
    image_lower = body_lower[None, :] + shift_array
    image_upper = body_upper[None, :] + shift_array
    overlaps = np.all((image_upper >= lower) & (image_lower <= upper), axis=1)
    if not np.any(overlaps):
        # no image intersects the domain: an empty body
        empty_lower = tuple(float(v) for v in lower)
        empty_upper = tuple(float(v) for v in lower)

        def _empty(points: np.ndarray) -> np.ndarray:
            return np.zeros(points.shape[1], dtype=bool)

        return EmbeddedBody(
            body.ndim,
            empty_lower,
            empty_upper,
            _empty,
            name=f"{body.name}[empty]",
        )
    relevant = shift_array[overlaps]
    image_lower = image_lower[overlaps]
    image_upper = image_upper[overlaps]
    union_lower = np.maximum(np.min(image_lower, axis=0), lower)
    union_upper = np.minimum(np.max(image_upper, axis=0), upper)
    # keep bounds ordered even for degenerate bodies
    union_upper = np.maximum(union_upper, union_lower)

    level_callback: Callable[[np.ndarray], np.ndarray] | None = None
    if body.has_level_set:

        def _level(points: np.ndarray) -> np.ndarray:
            values = np.full(points.shape[1], np.inf)
            for shift in relevant:
                values = np.minimum(values, body.level_set(points - shift[:, None]))
            return values

        level_callback = _level

        def _contains_level(points: np.ndarray) -> np.ndarray:
            return _level(points) <= 0.0

        _contains = _contains_level
    else:

        def _contains_points(points: np.ndarray) -> np.ndarray:
            mask = np.zeros(points.shape[1], dtype=bool)
            for shift in relevant:
                mask |= body.contains_points(points - shift[:, None])
            return mask

        _contains = _contains_points

    return EmbeddedBody(
        body.ndim,
        tuple(float(v) for v in union_lower),
        tuple(float(v) for v in union_upper),
        _contains,
        level_set=level_callback,
        lipschitz=body.lipschitz,
        inverted=False,
        name=f"{body.name}[periodic]",
        level_set_exact=body.level_set_exact,
    )


# --------------------------------------------------------------------------- #
# Gauss-Legendre and line integration
# --------------------------------------------------------------------------- #


def _gauss_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes in ``[0, 1]`` and weights summing to one."""
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return 0.5 * (nodes + 1.0), 0.5 * weights


def _refine_level_roots(
    body: EmbeddedBody,
    start: np.ndarray,
    step: np.ndarray,
    ta: np.ndarray,
    tb: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
) -> np.ndarray:
    """Roots of the level-set sign change between ``ta`` and ``tb``.

    The bracket has one non-positive endpoint (inside the closed body) and one
    positive endpoint. Zero values are treated as inside, so an edge lying in a
    flat face of the body (where the exact distance is zero along a whole
    interval) finds the edge of that face instead of mistaking every sample on
    it for a crossing.
    """
    root = 0.5 * (ta + tb)
    lo, hi = ta.astype(float).copy(), tb.astype(float).copy()
    flo, fhi = fa.astype(float).copy(), fb.astype(float).copy()
    low_inside = flo <= 0.0
    high_inside = fhi <= 0.0
    if np.any(low_inside == high_inside):
        # Defensive: no sign or zero status change; keep the endpoint that is
        # inside, or the midpoint if neither is.
        bad = low_inside == high_inside
        root[bad] = np.where(
            low_inside[bad],
            lo[bad],
            np.where(high_inside[bad], hi[bad], 0.5 * (lo[bad] + hi[bad])),
        )
    active = low_inside != high_inside
    for iteration in range(_MAX_ROOT_STEPS):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        low = lo[idx]
        high = hi[idx]
        f_low = flo[idx]
        f_high = fhi[idx]
        strictly = (f_low * f_high) < 0.0
        if iteration < 16:
            denominator = f_high - f_low
            secant = np.where(
                denominator != 0.0,
                (low * f_high - high * f_low)
                / np.where(denominator != 0.0, denominator, 1.0),
                0.5 * (low + high),
            )
            interior = strictly & (secant > low) & (secant < high)
            t = np.where(interior, secant, 0.5 * (low + high))
        else:
            t = 0.5 * (low + high)
        points = start[:, idx] + step[:, idx] * t
        f_new = body.level_set(points)
        inside_new = f_new <= 0.0
        follows_low = inside_new == low_inside[idx]
        root[idx] = t
        lo[idx] = np.where(follows_low, t, low)
        flo[idx] = np.where(follows_low, f_new, f_low)
        hi[idx] = np.where(follows_low, high, t)
        fhi[idx] = np.where(follows_low, f_high, f_new)
        width = hi[idx] - lo[idx]
        scale = np.maximum(1.0, np.maximum(np.abs(lo[idx]), np.abs(hi[idx])))
        done = width <= _ROOT_TOL * scale
        active[idx[done]] = False
    return root


def _refine_membership_roots(
    body: EmbeddedBody,
    start: np.ndarray,
    step: np.ndarray,
    ta: np.ndarray,
    tb: np.ndarray,
    inside_a: np.ndarray,
) -> np.ndarray:
    """Roots of a membership change between ``ta`` and ``tb`` by bisection."""
    count = ta.shape[0]
    root = 0.5 * (ta + tb)
    lo = ta.astype(float).copy()
    hi = tb.astype(float).copy()
    side_a = np.asarray(inside_a, dtype=bool).copy()
    active = np.ones(count, dtype=bool)
    # 46 bisections are below 2**-46 of the edge.
    for _ in range(46):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        mid = 0.5 * (lo[idx] + hi[idx])
        points = start[:, idx] + step[:, idx] * mid
        inside = body.contains_points(points)
        same = inside == side_a[idx]
        lo[idx] = np.where(same, mid, lo[idx])
        hi[idx] = np.where(same, hi[idx], mid)
        root[idx] = 0.5 * (lo[idx] + hi[idx])
        width = hi[idx] - lo[idx]
        scale = np.maximum(1.0, np.maximum(np.abs(lo[idx]), np.abs(hi[idx])))
        active[idx[width <= _ROOT_TOL * scale]] = False
    return root


def _segment_samples(
    body: EmbeddedBody,
    start: np.ndarray,
    step: np.ndarray,
    samples: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Inside statuses at ``samples + 1`` fractions along each segment ``start + t step``."""
    count = start.shape[1]
    if count == 0:
        empty = np.zeros((0, samples + 1), dtype=bool)
        return empty, (np.zeros((0, samples + 1)) if body.has_level_set else None)
    t_grid = np.linspace(0.0, 1.0, samples + 1)
    points = (start[:, :, None] + step[:, :, None] * t_grid[None, None, :]).reshape(
        body.ndim, -1
    )
    values: np.ndarray | None = None
    if body.has_level_set:
        values = body.level_set(points).reshape(count, samples + 1)
        inside = values <= 0.0
    else:
        inside = body.contains_points(points).reshape(count, samples + 1)
    return inside, values


def _sample_crossings(
    body: EmbeddedBody,
    start: np.ndarray,
    step: np.ndarray,
    inside: np.ndarray,
    values: np.ndarray | None,
    samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Crossing fractions along segments: ``(segment index, fraction)``."""
    t_grid = np.linspace(0.0, 1.0, samples + 1)
    differing = inside[:, :-1] != inside[:, 1:]
    rows, cols = np.nonzero(differing)
    if rows.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    ta = t_grid[cols]
    tb = t_grid[cols + 1]
    sub_start = start[:, rows]
    sub_step = step[:, rows]
    if body.has_level_set:
        assert values is not None
        fa = values[rows, cols]
        fb = values[rows, cols + 1]
        fractions = _refine_level_roots(body, sub_start, sub_step, ta, tb, fa, fb)
    else:
        fractions = _refine_membership_roots(
            body, sub_start, sub_step, ta, tb, inside[rows, cols]
        )
    return rows, fractions


def _line_fractions(
    body: EmbeddedBody,
    start: np.ndarray,
    end: np.ndarray,
    samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inside moments ``int_inside t^k dt`` for ``k = 0, 1, 2`` along segments.

    ``start`` and ``end`` are ``(ndim, L)``; returns three ``(L,)`` arrays:
    ``dt = int_inside dt`` (the fraction of the segment inside),
    ``t_dt = int_inside t dt`` and ``t2_dt = int_inside t^2 dt``.
    """
    count = start.shape[1]
    if count == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    step = end - start
    inside, values = _segment_samples(body, start, step, samples)
    t_grid = np.linspace(0.0, 1.0, samples + 1)
    dt = np.zeros(count)
    t_dt = np.zeros(count)
    t2_dt = np.zeros(count)
    # intervals with the same status
    both = inside[:, :-1] & inside[:, 1:]
    if np.any(both):
        ta = np.broadcast_to(t_grid[:-1], both.shape)
        tb = np.broadcast_to(t_grid[1:], both.shape)
        dt += np.sum(np.where(both, tb - ta, 0.0), axis=1)
        t_dt += np.sum(np.where(both, 0.5 * (tb * tb - ta * ta), 0.0), axis=1)
        t2_dt += np.sum(np.where(both, (tb**3 - ta**3) / 3.0, 0.0), axis=1)
    # intervals with a crossing
    differing = inside[:, :-1] != inside[:, 1:]
    rows, cols = np.nonzero(differing)
    if rows.size:
        ta = t_grid[cols]
        tb = t_grid[cols + 1]
        sub_start = start[:, rows]
        sub_step = step[:, rows]
        if body.has_level_set:
            assert values is not None
            fractions = _refine_level_roots(
                body,
                sub_start,
                sub_step,
                ta,
                tb,
                values[rows, cols],
                values[rows, cols + 1],
            )
        else:
            fractions = _refine_membership_roots(
                body, sub_start, sub_step, ta, tb, inside[rows, cols]
            )
        a_inside = inside[rows, cols]
        # inside part is [ta, root] if a is inside, else [root, tb]
        lo = np.where(a_inside, ta, fractions)
        hi = np.where(a_inside, fractions, tb)
        np.add.at(dt, rows, hi - lo)
        np.add.at(t_dt, rows, 0.5 * (hi * hi - lo * lo))
        np.add.at(t2_dt, rows, (hi**3 - lo**3) / 3.0)
    return dt, t_dt, t2_dt


def _subbox_edges(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    axes: Sequence[int],
    fixed: dict[int, np.ndarray],
    samples: int = 8,
) -> list[list[np.ndarray]]:
    """Edge-crossing coordinates along each subspace axis for boxes ``lower..upper``.

    Returns ``breaks[axis_index]`` as a list with one array of extra coordinates
    per box (strictly inside the box range).
    """
    count, m = lower.shape
    breaks: list[list[np.ndarray]] = [
        [np.zeros(0, dtype=float) for _ in range(count)] for _ in range(m)
    ]
    if m <= 1 or count == 0:
        return breaks
    ndim = body.ndim
    combos = list(itertools.product((0, 1), repeat=m - 1))
    # fixed full-coordinate template per box
    base = np.empty((ndim, count), dtype=float)
    for axis, value in fixed.items():
        base[axis] = value
    for j, full_axis in enumerate(axes):
        base[full_axis] = lower[:, j]  # placeholder
    for j, full_axis in enumerate(axes):
        starts_parts, ends_parts = [], []
        for combo in combos:
            start = base.copy()
            end = base.copy()
            start[full_axis] = lower[:, j]
            end[full_axis] = upper[:, j]
            other = [k for k in range(m) if k != j]
            for k, side in zip(other, combo, strict=True):
                value = lower[:, k] if side == 0 else upper[:, k]
                start[axes[k]] = value
                end[axes[k]] = value
            starts_parts.append(start)
            ends_parts.append(end)
        starts = np.concatenate(starts_parts, axis=1)
        ends = np.concatenate(ends_parts, axis=1)
        step = ends - starts
        inside, values = _segment_samples(body, starts, step, samples)
        rows, fractions = _sample_crossings(body, starts, step, inside, values, samples)
        if rows.size:
            box = rows % count
            low = lower[box, j]
            high = upper[box, j]
            coords = low + fractions * (high - low)
            keep = (coords > low) & (coords < high)
            for box_index, coord in zip(box[keep], coords[keep], strict=True):
                breaks[j][int(box_index)] = np.append(breaks[j][int(box_index)], coord)
    return breaks


def _integrate_lines(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    axes: Sequence[int],
    fixed: dict[int, np.ndarray],
    order: int,
    samples: int,
    *,
    exact_col: int | None = None,
    weight_axis: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the body indicator over boxes by Gauss in all but one direction.

    ``lower`` and ``upper`` are ``(N, m)`` in the full coordinates ``axes``
    (other full coordinates ``fixed`` as ``(N,)`` arrays). The box is integrated
    exactly along the ``exact_col`` subspace axis (inside intervals by root
    finding) and by Gauss-Legendre of ``order`` points along the other
    directions. With ``weight_axis`` (a full axis among ``axes``) the measure
    carries the linear density ``x[weight_axis]``, as for axisymmetric rings in
    cylindrical coordinates; fractions are relative to the weighted box
    measure and centroids are weighted by it. Returns body fractions ``(N,)``
    and body centroids ``(N, ndim)``. ``exact_col`` defaults to the last column
    (1D: 0, 2D: 1) and may be chosen per call for 3D box orientation.
    """
    count, m = lower.shape
    ndim = body.ndim
    width = upper - lower
    if exact_col is None:
        exact_index = 0 if m == 1 else m - 1
    else:
        exact_index = int(exact_col)
    if not 0 <= exact_index < m:
        raise ValueError(f"exact_col {exact_index} is not in 0..{m - 1}")
    gauss_cols = [j for j in range(m) if j != exact_index]
    if m == 0:
        points = np.empty((ndim, count), dtype=float)
        for axis, value in fixed.items():
            points[axis] = value
        inside = body.contains_points(points).astype(float)
        return inside, points.T.copy()
    if gauss_cols:
        nodes, weights = _gauss_rule(order)
        combos_list = list(itertools.product(nodes, repeat=len(gauss_cols)))
        weight_list = list(itertools.product(weights, repeat=len(gauss_cols)))
        combos = np.asarray(combos_list, dtype=float)
        combo_weights = np.prod(np.asarray(weight_list, dtype=float), axis=1)
    else:
        combos = np.empty((1, 0), dtype=float)
        combo_weights = np.ones(1, dtype=float)
    q_count = combo_weights.shape[0]
    exact_axis = axes[exact_index]
    starts = np.empty((ndim, count * q_count), dtype=float)
    ends = np.empty((ndim, count * q_count), dtype=float)
    for axis, value in fixed.items():
        repeated = np.repeat(np.asarray(value, dtype=float), q_count)
        starts[axis] = repeated
        ends[axis] = repeated
    for slot, column in enumerate(gauss_cols):
        full_axis = axes[column]
        values = lower[:, column, None] + width[:, column, None] * combos[None, :, slot]
        starts[full_axis] = values.reshape(-1)
        ends[full_axis] = values.reshape(-1)
    starts[exact_axis] = np.repeat(lower[:, exact_index], q_count)
    ends[exact_axis] = np.repeat(upper[:, exact_index], q_count)
    dt, t_dt, t2_dt = _line_fractions(body, starts, ends, samples)
    dt = dt.reshape(count, q_count)
    t_dt = t_dt.reshape(count, q_count)
    t2_dt = t2_dt.reshape(count, q_count)
    weight_col = None if weight_axis is None else list(axes).index(int(weight_axis))
    if weight_col is not None and weight_col == exact_index:
        # the linear density varies along the exact line
        w0 = np.repeat(lower[:, exact_index], q_count).reshape(count, q_count)
        dw = np.repeat(width[:, exact_index], q_count).reshape(count, q_count)
        measured = w0 * dt + dw * t_dt
        second = w0 * t_dt + dw * t2_dt
        box_measure = (lower[:, exact_index] + 0.5 * width[:, exact_index])[:, None]
        weights = combo_weights[None, :]
        numerator = np.sum(weights * measured, axis=1)
        denominator = np.sum(weights * dt, axis=1)
        # only used where the body is present, where numerator > 0
        scale = np.where(numerator > 0.0, numerator, 1.0)
        values_scale = np.where(numerator > 0.0, measured, dt)
        fraction = np.where(
            box_measure[:, 0] != 0.0, numerator / box_measure[:, 0], 0.0
        )
        fraction = np.where(numerator > 0.0, fraction, 0.0)
    elif weight_col is not None:
        # the linear density is evaluated at the transverse Gauss points
        slot_w = gauss_cols.index(weight_col)
        w_nodes = (
            lower[:, weight_col, None]
            + width[:, weight_col, None] * combos[None, :, slot_w]
        )
        weights = combo_weights[None, :] * w_nodes
        box_measure = lower[:, weight_col] + 0.5 * width[:, weight_col]
        weighted_sum = np.sum(weights * dt, axis=1)
        fraction = np.where(
            box_measure > 0.0,
            weighted_sum / np.where(box_measure > 0.0, box_measure, 1.0),
            0.0,
        )
        measured = None
        second = None
        scale = None
        values_scale = dt
        denominator = weighted_sum
        numerator = weighted_sum
    else:
        weights = combo_weights[None, :]
        numerator = np.sum(weights * dt, axis=1)
        fraction = numerator
        measured = None
        second = None
        scale = None
        values_scale = dt
        denominator = numerator
    centroid = np.empty((ndim, count), dtype=float)
    for axis, value in fixed.items():
        centroid[axis] = value
    for slot, column in enumerate(gauss_cols):
        full_axis = axes[column]
        values = lower[:, column, None] + width[:, column, None] * combos[None, :, slot]
        if weight_col == exact_index:
            line_moment = weights * values * values_scale
        else:
            line_moment = weights * values * dt
        moment = np.sum(line_moment, axis=1)
        if weight_col is not None and weight_col == exact_index:
            centroid[full_axis] = np.where(
                numerator > 0.0,
                moment / scale,
                lower[:, column] + 0.5 * width[:, column],
            )
        elif weight_col is not None:
            centroid[full_axis] = np.where(
                denominator > 0.0,
                moment / np.where(denominator > 0.0, denominator, 1.0),
                lower[:, column] + 0.5 * width[:, column],
            )
        else:
            centroid[full_axis] = np.where(
                denominator > 0.0,
                moment / np.where(denominator > 0.0, denominator, 1.0),
                lower[:, column] + 0.5 * width[:, column],
            )
    h = width[:, exact_index][:, None]
    origin = lower[:, exact_index][:, None]
    if weight_col is not None and weight_col == exact_index:
        exact_moment = weights * (origin * measured + h * second)
        moment = np.sum(exact_moment, axis=1)
        centroid[exact_axis] = np.where(
            numerator > 0.0,
            moment / scale,
            lower[:, exact_index] + 0.5 * width[:, exact_index],
        )
    else:
        exact_moment = weights * (origin * dt + h * t_dt)
        moment = np.sum(exact_moment, axis=1)
        centroid[exact_axis] = np.where(
            denominator > 0.0,
            moment / np.where(denominator > 0.0, denominator, 1.0),
            lower[:, exact_index] + 0.5 * width[:, exact_index],
        )
    return fraction, centroid.T


def _exact_columns(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    axes: Sequence[int],
    fixed: dict[int, np.ndarray],
) -> np.ndarray:
    """Pick the exact-line column of each 3D box (or the default for 1D/2D).

    Prefer an axis along which the body's membership changes across the box
    (the level set changes sign between the centres of the two faces normal to
    it): a line along a cylinder's axis is constant in membership and would
    turn the remaining two Gauss directions into a 2-D tensor rule over the
    circle. Ties and boxes without a crossing use the largest level-set change
    per unit length, then the last column.
    """
    count, m = lower.shape
    if m == 1:
        return np.zeros(count, dtype=np.int8)
    if m == 2:
        return np.ones(count, dtype=np.int8)
    if not body.has_level_set:
        return np.ones(count, dtype=np.int8)
    ndim = body.ndim
    width = upper - lower
    centre_local = 0.5 * (lower + upper)
    full_centre = np.empty((count, ndim), dtype=float)
    for axis, value in fixed.items():
        full_centre[:, axis] = value
    for j, axis in enumerate(axes):
        full_centre[:, axis] = centre_local[:, j]
    signs_change = np.zeros((count, m), dtype=int)
    step = 0.5 * width
    for j, axis in enumerate(axes):
        low_point = full_centre.copy()
        high_point = full_centre.copy()
        low_point[:, axis] -= step[:, j]
        high_point[:, axis] += step[:, j]
        pair = np.concatenate([low_point.T, high_point.T], axis=1)
        values = body.level_set(pair)
        f_low = values[:count]
        f_high = values[count:]
        signs_change[:, j] = ((f_low <= 0.0) != (f_high <= 0.0)).astype(int)
    choices = np.argmax(signs_change, axis=1).astype(np.int8)
    no_change = signs_change.max(axis=1) == 0
    choices[no_change] = 1
    return choices


def _integrate_grouped(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    axes: Sequence[int],
    fixed: dict[int, np.ndarray],
    order: int,
    samples: int,
    weight_axis: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate boxes with the per-box exact-line orientation of `_exact_columns`."""
    count = lower.shape[0]
    ndim = body.ndim
    if count == 0:
        return np.zeros(0), np.zeros((0, ndim))
    choices = _exact_columns(body, lower, upper, axes, fixed)
    fraction = np.empty(count, dtype=float)
    centroid = np.empty((count, ndim), dtype=float)
    for choice in np.unique(choices):
        selected = np.flatnonzero(choices == choice)
        sub_fixed = {axis: value[selected] for axis, value in fixed.items()}
        f, c = _integrate_lines(
            body,
            lower[selected],
            upper[selected],
            axes,
            sub_fixed,
            order,
            samples,
            exact_col=int(choice),
            weight_axis=weight_axis,
        )
        fraction[selected] = f
        centroid[selected] = c
    return fraction, centroid


def _possible_surface(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    candidates: np.ndarray | None,
) -> np.ndarray:
    """Boxes that may hold part of the body's level-set zero surface.

    A box is ruled out when it misses the body's bounds or, with a known
    Lipschitz constant, when the level set at its centre is larger than the
    Lipschitz bound over the box (the constant times the half-diagonal); the
    level set then cannot vanish in the box. ``candidates`` are always kept.
    """
    count, ndim = lower.shape
    keep = np.ones(count, dtype=bool)
    body_lower = np.asarray(body.lower_bound, dtype=float)
    body_upper = np.asarray(body.upper_bound, dtype=float)
    scale = np.maximum(1.0, np.maximum(np.abs(body_lower), np.abs(body_upper)))
    tolerance = 1e-12 * scale
    keep &= np.all(lower <= body_upper + tolerance, axis=1)
    keep &= np.all(upper >= body_lower - tolerance, axis=1)
    if body.lipschitz is not None:
        near = np.flatnonzero(keep)
        if near.size:
            centre = 0.5 * (lower[near] + upper[near])
            widths = upper[near] - lower[near]
            half_diagonal = 0.5 * np.sqrt(np.sum(widths * widths, axis=1))
            values = body.level_set(centre.T)
            slack = 1e-12 * float(np.max(scale))
            keep[near] = (
                np.abs(values) <= body.lipschitz * half_diagonal * (1.0 + 1e-9) + slack
            )
    if candidates is not None:
        keep |= candidates
    return keep


def _box_surface(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    order: int,
    samples: int,
    *,
    collect: bool,
    refine: bool = True,
    candidates: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
]:
    """Area, moment and optional interface quadrature samples of boxes."""
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.ndim != 2 or upper.shape != lower.shape:
        raise ValueError("lower and upper must be matching (N, ndim) arrays")
    if not body.has_level_set:
        empty_none: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if collect:
            empty_none = (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, lower.shape[1])),
                np.zeros((0, lower.shape[1])),
                np.zeros(0),
            )
        return np.zeros(lower.shape[0]), np.zeros(lower.shape), empty_none
    count, ndim = lower.shape
    candidate_array: np.ndarray | None = None
    if candidates is not None:
        candidate_array = np.asarray(candidates, dtype=bool)
        if candidate_array.shape != (count,):
            raise ValueError(
                f"candidates must have shape ({count},), got {candidate_array.shape}"
            )
    if count == 0:
        empty_none = None
        if collect:
            empty_none = (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, ndim)),
                np.zeros((0, ndim)),
                np.zeros(0),
            )
        return np.zeros(0), np.zeros((0, ndim)), empty_none
    index = np.flatnonzero(_possible_surface(body, lower, upper, candidate_array))
    if index.size == 0:
        empty_none = None
        if collect:
            empty_none = (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, ndim)),
                np.zeros((0, ndim)),
                np.zeros(0),
            )
        return np.zeros(count), np.zeros((count, ndim)), empty_none
    lower = lower[index]
    upper = upper[index]
    if candidate_array is not None:
        candidate_array = candidate_array[index]
    sub_count = index.size
    widths = upper - lower
    area = np.zeros(sub_count)
    moment = np.zeros((sub_count, ndim))
    sample_cells: list[np.ndarray] = []
    sample_points: list[np.ndarray] = []
    sample_normals: list[np.ndarray] = []
    sample_weights: list[np.ndarray] = []
    nodes, weights = _gauss_rule(order)
    nbox = sub_count
    for axis in range(ndim):
        others = [j for j in range(ndim) if j != axis]
        if others:
            combos = np.asarray(
                list(itertools.product(nodes, repeat=len(others))), dtype=float
            )
            combo_weights = np.prod(
                np.asarray(
                    list(itertools.product(weights, repeat=len(others))), dtype=float
                ),
                axis=1,
            )
        else:
            combos = np.empty((1, 0), dtype=float)
            combo_weights = np.ones(1, dtype=float)
        q_count = combo_weights.size
        start = np.empty((ndim, nbox * q_count), dtype=float)
        end = np.empty((ndim, nbox * q_count), dtype=float)
        box_index = np.repeat(np.arange(nbox), q_count)
        for j in others:
            vals = (
                lower[:, j, None]
                + widths[:, j, None] * combos[None, :, others.index(j)]
            )
            start[j] = vals.reshape(-1)
            end[j] = vals.reshape(-1)
        start[axis] = np.repeat(lower[:, axis], q_count)
        end[axis] = np.repeat(upper[:, axis], q_count)
        step = end - start
        inside, values = _segment_samples(body, start, step, samples)
        rows, fractions = _sample_crossings(body, start, step, inside, values, samples)
        if rows.size == 0:
            continue
        roots = start[:, rows] + step[:, rows] * fractions[None, :]
        cell_width = np.min(widths[box_index[rows]], axis=1)
        delta = 1e-5 * np.maximum(cell_width, 1e-14)

        def level(points: np.ndarray) -> np.ndarray:
            return body.level_set(points)

        gradient = np.zeros((roots.shape[1], ndim), dtype=float)
        for comp in range(ndim):
            offset = np.zeros((ndim, roots.shape[1]), dtype=float)
            offset[comp] = delta
            derivative = (level(roots + offset) - level(roots - offset)) / (2.0 * delta)
            gradient[:, comp] = derivative
        gradient_norm = np.sqrt(np.sum(gradient * gradient, axis=1))
        d_axis = np.abs(gradient[:, axis])
        valid = gradient_norm > 1e-12
        weight = np.zeros(roots.shape[1])
        weight[valid] = d_axis[valid] / gradient_norm[valid]
        trans_width = np.prod(widths[:, others], axis=1) if others else np.ones(nbox)
        line_weight = np.repeat(trans_width, q_count) * np.tile(combo_weights, nbox)
        contrib = line_weight[rows] * weight
        np.add.at(area, box_index[rows], contrib)
        for comp in range(ndim):
            np.add.at(
                moment[:, comp],
                box_index[rows],
                contrib * roots[comp],
            )
        positive = contrib > 0.0
        if np.any(positive):
            normals = np.zeros_like(gradient)
            normals[valid] = gradient[valid] / gradient_norm[valid, None]
            sample_cells.append(box_index[rows][positive])
            sample_points.append(roots[:, positive].T.copy())
            sample_normals.append(normals[positive].copy())
            sample_weights.append(contrib[positive].copy())
        del valid
    if sample_cells:
        flat_cells = np.concatenate(sample_cells).astype(np.int64)
        flat_points = np.concatenate(sample_points)
        flat_normals = np.concatenate(sample_normals)
        flat_weights = np.concatenate(sample_weights)
    else:
        flat_cells = np.zeros(0, dtype=np.int64)
        flat_points = np.zeros((0, ndim))
        flat_normals = np.zeros((0, ndim))
        flat_weights = np.zeros(0)
    # Surface patches that end inside a box (sharp corners, truncated arcs,
    # bodies wholly inside a cell) need the transverse Gauss rule split at
    # the edge crossings of the interface.
    if refine and (flat_cells.size or candidate_array is not None):
        active = np.zeros(sub_count, dtype=bool)
        if flat_cells.size:
            active[flat_cells] = True
        if candidate_array is not None:
            active |= candidate_array
        boxes = np.flatnonzero(active)
        raw_breaks = _subbox_edges(
            body,
            lower[boxes],
            upper[boxes],
            tuple(range(ndim)),
            {},
            samples,
        )
        body_lower = np.asarray(body.lower_bound, dtype=float)
        body_upper = np.asarray(body.upper_bound, dtype=float)
        sub_lower_parts: list[np.ndarray] = []
        sub_upper_parts: list[np.ndarray] = []
        owner_parts: list[np.ndarray] = []
        for position, box in enumerate(boxes):
            lo = lower[box]
            hi = upper[box]
            interior: list[np.ndarray] = []
            for j in range(ndim):
                tolerance = 1e-8 * max(hi[j] - lo[j], 1e-300)
                values = np.concatenate(
                    (
                        raw_breaks[j][position],
                        np.asarray([body_lower[j], body_upper[j]], dtype=float),
                    )
                )
                values = np.sort(
                    values[(values > lo[j] + tolerance) & (values < hi[j] - tolerance)]
                )
                if values.size > 1:
                    keep = np.concatenate(([True], np.diff(values) > tolerance))
                    values = values[keep]
                if values.size > 1:
                    values = np.unique(values)
                interior.append(values)
            if not any(values.size for values in interior):
                continue
            intervals = [
                np.concatenate(([lo[j]], interior[j], [hi[j]])) for j in range(ndim)
            ]
            choices = np.asarray(
                list(
                    itertools.product(*[range(values.size - 1) for values in intervals])
                ),
                dtype=np.int64,
            )
            lowers = np.column_stack([intervals[j][choices[:, j]] for j in range(ndim)])
            uppers = np.column_stack(
                [intervals[j][choices[:, j] + 1] for j in range(ndim)]
            )
            sub_lower_parts.append(lowers)
            sub_upper_parts.append(uppers)
            owner_parts.append(np.full(choices.shape[0], box, dtype=np.int64))
        if owner_parts:
            sub_lower = np.concatenate(sub_lower_parts)
            sub_upper = np.concatenate(sub_upper_parts)
            owner = np.concatenate(owner_parts)
            refined_boxes = np.unique(owner)
            sub_area, sub_moment, sub_quad = _box_surface(
                body,
                sub_lower,
                sub_upper,
                order,
                samples,
                collect=True,
                refine=False,
                candidates=None,
            )
            assert sub_quad is not None
            area[refined_boxes] = 0.0
            moment[refined_boxes] = 0.0
            np.add.at(area, owner, sub_area)
            for comp in range(ndim):
                np.add.at(moment[:, comp], owner, sub_moment[:, comp])
            keep = ~np.isin(flat_cells, refined_boxes)
            flat_cells = flat_cells[keep]
            flat_points = flat_points[keep]
            flat_normals = flat_normals[keep]
            flat_weights = flat_weights[keep]
            if sub_quad[0].size:
                new_cells = owner[sub_quad[0]]
                flat_cells = np.concatenate([flat_cells, new_cells])
                flat_points = np.concatenate([flat_points, sub_quad[1]])
                flat_normals = np.concatenate([flat_normals, sub_quad[2]])
                flat_weights = np.concatenate([flat_weights, sub_quad[3]])
    quadrature: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if collect:
        quadrature = (index[flat_cells], flat_points, flat_normals, flat_weights)
    full_area = np.zeros(count)
    full_area[index] = area
    full_moment = np.zeros((count, ndim))
    full_moment[index] = moment
    return full_area, full_moment, quadrature


def box_surface_measures(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    order: int = 6,
    samples: int = 8,
    candidates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Surface area and first moment of the body interface inside boxes.

    ``lower`` and ``upper`` are ``(N, ndim)`` cell boxes. Uses the coarea
    formula on the level set: Gauss-Legendre in the transverse axes and
    level-set roots along each coordinate axis, weighted by the squared
    direction cosine of the level-set normal (summed over the axes, so every
    surface patch is counted once; roots at box boundaries catch interfaces
    lying on grid faces). Returns ``(area, moment)`` with ``moment =
    int x dA``, both ``(N,)`` and ``(N, ndim)``. Boxes without a level set get
    zero area.  ``candidates`` optionally marks boxes that should be refined at
    their edge crossings even when the initial sampling found no crossing.
    """
    area, moment, _ = _box_surface(
        body, lower, upper, order, samples, collect=False, candidates=candidates
    )
    return area, moment


def box_surface_quadrature(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    order: int = 6,
    samples: int = 8,
    candidates: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quadrature samples of the body interface inside boxes.

    Returns ``(cell, point, normal, weight)`` with one row per sample: the
    box index, the surface point in full coordinates, the outward body unit
    normal (into the fluid) and the positive area weight, so a smooth ``f``
    has ``sum(weight * f(point)) = int_interface f dA`` up to the quadrature
    error. Boxes without a level set give empty arrays.  ``candidates``
    optionally marks boxes to refine at their edge crossings even if the
    initial sampling found no crossing.
    """
    _, _, quadrature = _box_surface(
        body, lower, upper, order, samples, collect=True, candidates=candidates
    )
    assert quadrature is not None
    return quadrature


def _measure_nonperiodic(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    axes: tuple[int, ...],
    fixed: dict[int, np.ndarray],
    order: int,
    samples: int,
    weight_axis: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Body fractions and body centroids for boxes on ``axes`` (full coordinates)."""
    count, m = lower.shape
    ndim = body.ndim
    width = upper - lower
    weight_col: int | None = None
    if weight_axis is not None and weight_axis in axes:
        weight_col = axes.index(weight_axis)
    if count == 0:
        return np.zeros(0), np.zeros((0, ndim))
    if m == 0:
        return _integrate_lines(body, lower, upper, axes, fixed, order, samples)
    # full geometric centres; under a linear density the box centroid is shifted
    centres = np.empty((count, ndim), dtype=float)
    for axis, value in fixed.items():
        centres[:, axis] = value
    for j, axis in enumerate(axes):
        centres[:, axis] = 0.5 * (lower[:, j] + upper[:, j])
    weighted_centres = centres.copy()
    if weight_col is not None:
        first = lower[:, weight_col]
        second = upper[:, weight_col]
        total = first + second
        weighted_centres[:, axes[weight_col]] = np.where(
            total != 0.0,
            (2.0 / 3.0)
            * (first * first + first * second + second * second)
            / np.where(total != 0.0, total, 1.0),
            0.5 * total,
        )
    half_diagonal = 0.5 * np.sqrt(np.sum(width * width, axis=1))
    fractions = np.full(count, np.nan)
    centroids = centres.copy()
    classified = np.zeros(count, dtype=bool)
    if body.has_level_set and body.lipschitz is not None:
        values = body.level_set(centres.T)
        bound = body.lipschitz * half_diagonal
        outside = values > bound
        inside = values < -bound
        fractions[outside] = 0.0
        fractions[inside] = 1.0
        centroids[inside] = weighted_centres[inside]
        classified = outside | inside
    uncertain = np.flatnonzero(~classified)
    if uncertain.size == 0:
        return fractions, centroids
    box_lower = lower[uncertain]
    box_upper = upper[uncertain]
    box_count = uncertain.size
    unc_fixed = {
        axis: np.asarray(value, dtype=float)[uncertain] for axis, value in fixed.items()
    }
    # Interior breakpoints per box and subspace axis: the body's bounds and the
    # crossings of the box edges split a box into intervals. Most boxes have
    # none and stay whole; only split boxes go through the interval product.
    extra_breaks: list[dict[int, list[float]]] = [{} for _ in range(m)]
    if m > 1:
        body_lower = np.asarray(body.lower_bound, dtype=float)
        body_upper = np.asarray(body.upper_bound, dtype=float)
        for j, axis in enumerate(axes):
            lo_b, hi_b = float(body_lower[axis]), float(body_upper[axis])
            if not (np.isfinite(lo_b) and np.isfinite(hi_b)):
                continue
            low_cut = (box_lower[:, j] < lo_b) & (lo_b < box_upper[:, j])
            high_cut = (
                (box_lower[:, j] < hi_b) & (hi_b < box_upper[:, j]) & (hi_b != lo_b)
            )
            for rows, value in (
                (np.flatnonzero(low_cut), lo_b),
                (np.flatnonzero(high_cut), hi_b),
            ):
                for i in rows:
                    extra_breaks[j].setdefault(int(i), []).append(value)
        edge_breaks = _subbox_edges(
            body, box_lower, box_upper, axes, unc_fixed, samples
        )
        for j in range(m):
            for i, extra in enumerate(edge_breaks[j]):
                if not extra.size:
                    continue
                low, high = box_lower[i, j], box_upper[i, j]
                extra = extra[(extra > low) & (extra < high)]
                if extra.size:
                    extra_breaks[j].setdefault(i, []).extend(float(v) for v in extra)
    # form subboxes from the sorted intervals
    split_boxes = sorted({i for per_axis in extra_breaks for i in per_axis})
    split = np.zeros(box_count, dtype=bool)
    split[split_boxes] = True
    whole = np.flatnonzero(~split)
    sub_low_parts = [box_lower[whole]]
    sub_high_parts = [box_upper[whole]]
    owner_parts = [whole.astype(np.int64)]
    for i in split_boxes:
        intervals = []
        for j in range(m):
            values = np.asarray(extra_breaks[j].get(i, ()), dtype=float)
            points = np.unique(
                np.concatenate(([box_lower[i, j]], values, [box_upper[i, j]]))
            )
            if points.size < 2:
                points = np.array([box_lower[i, j], box_upper[i, j]], dtype=float)
            intervals.append(list(zip(points[:-1], points[1:], strict=True)))
        for choice in itertools.product(*intervals):
            lo = [pair[0] for pair in choice]
            hi = [pair[1] for pair in choice]
            if any(b <= a for a, b in zip(lo, hi, strict=True)):
                continue
            sub_low_parts.append(np.asarray([lo], dtype=float))
            sub_high_parts.append(np.asarray([hi], dtype=float))
            owner_parts.append(np.asarray([i], dtype=np.int64))
    sub_lower = np.concatenate(sub_low_parts, axis=0).reshape(-1, m)
    sub_upper = np.concatenate(sub_high_parts, axis=0).reshape(-1, m)
    owner = np.concatenate(owner_parts, axis=0)
    sub_count = owner.size
    sub_width = sub_upper - sub_lower
    sub_measure = np.prod(sub_width, axis=1)
    if weight_col is not None:
        sub_measure = (
            sub_measure * 0.5 * (sub_lower[:, weight_col] + sub_upper[:, weight_col])
        )
    sub_centre = 0.5 * (sub_lower + sub_upper)
    sub_fraction = np.full(sub_count, np.nan)
    sub_centroid_sub = sub_centre.copy()
    if weight_col is not None:
        first = sub_lower[:, weight_col]
        second = sub_upper[:, weight_col]
        total = first + second
        sub_centroid_sub[:, weight_col] = np.where(
            total != 0.0,
            (2.0 / 3.0)
            * (first * first + first * second + second * second)
            / np.where(total != 0.0, total, 1.0),
            0.5 * total,
        )
    sub_classified = np.zeros(sub_count, dtype=bool)
    if body.has_level_set and body.lipschitz is not None and sub_count:
        full_centres = np.empty((sub_count, ndim), dtype=float)
        for axis, value in unc_fixed.items():
            full_centres[:, axis] = value[owner]
        for j, axis in enumerate(axes):
            full_centres[:, axis] = sub_centre[:, j]
        values = body.level_set(full_centres.T)
        bound = body.lipschitz * 0.5 * np.sqrt(np.sum(sub_width * sub_width, axis=1))
        sub_outside = values > bound
        sub_inside = values < -bound
        sub_fraction[sub_outside] = 0.0
        sub_fraction[sub_inside] = 1.0
        sub_classified = sub_outside | sub_inside
    sub_uncertain = np.flatnonzero(~sub_classified)
    if sub_uncertain.size:
        sub_fixed = {
            axis: value[owner[sub_uncertain]] for axis, value in unc_fixed.items()
        }
        frac_u, centroid_u = _integrate_grouped(
            body,
            sub_lower[sub_uncertain],
            sub_upper[sub_uncertain],
            axes,
            sub_fixed,
            order,
            samples,
            weight_axis=None if weight_col is None else axes[weight_col],
        )
        sub_fraction[sub_uncertain] = frac_u
        sub_centroid_sub[sub_uncertain] = centroid_u[:, axes]
    # full centroids of every subbox
    sub_centroid_full = np.empty((sub_count, ndim), dtype=float)
    for axis, value in unc_fixed.items():
        sub_centroid_full[:, axis] = value[owner]
    for j, axis in enumerate(axes):
        sub_centroid_full[:, axis] = sub_centroid_sub[:, j]
    # aggregate subboxes per uncertain original box
    body_volume = np.zeros(box_count, dtype=float)
    moments = np.zeros((box_count, ndim), dtype=float)
    box_volume = np.prod(box_upper - box_lower, axis=1)
    if weight_col is not None:
        box_volume = (
            box_volume * 0.5 * (box_lower[:, weight_col] + box_upper[:, weight_col])
        )
    contrib = sub_measure * sub_fraction
    np.add.at(body_volume, owner, contrib)
    np.add.at(
        moments,
        owner,
        contrib[:, None] * sub_centroid_full,
    )
    local_fraction = np.where(
        box_volume > 0.0, body_volume / np.where(box_volume > 0.0, box_volume, 1.0), 0.0
    )
    local_centroid = centres[uncertain].copy()
    has_body = body_volume > 0.0
    if np.any(has_body):
        local_centroid[has_body] = moments[has_body] / body_volume[has_body, None]
    fractions[uncertain] = local_fraction
    centroids[uncertain] = local_centroid
    return fractions, centroids


def measure_boxes(
    body: EmbeddedBody,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    axes: Sequence[int] | None = None,
    fixed: (
        Sequence[tuple[int, float | np.ndarray]] | dict[int, float | np.ndarray] | None
    ) = None,
    order: int = 6,
    samples: int = 8,
    weight_axis: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Body volume fraction and centroid over axis-aligned boxes.

    ``lower`` and ``upper`` are ``(N, m)`` arrays in the full coordinates
    ``axes`` (default all axes, in order); the other full coordinates are given
    in ``fixed`` as ``{axis: value}`` with a scalar or a ``(N,)`` array per box
    (a face normal to one axis has ``m = ndim - 1``). Returns ``(fraction, centroid)``: body fractions ``(N,)`` in
    ``[0, 1]`` and body centroids ``(N, ndim)`` in full coordinates (the
    geometric centre of the box where the body fraction is zero). Values of
    fraction within ``1e-12`` of zero or one are snapped so full and empty
    cells are exact; no NaN is returned.

    With ``weight_axis`` the measure carries the linear density
    ``x[weight_axis]``, as for axisymmetric rings in cylindrical coordinates:
    fractions and centroids are weighted by it, and ``x`` outside the box
    axes (a fixed coordinate) is a constant factor that cancels.
    """
    body = body if isinstance(body, EmbeddedBody) else from_simgeometry(body)
    if not 1 <= int(order) <= 12:
        raise ValueError("order must be an integer from 1 to 12")
    if int(samples) != samples or int(samples) < 1:
        raise ValueError("samples must be a positive integer")
    order = int(order)
    samples = int(samples)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if lower.ndim != 2 or upper.shape != lower.shape:
        raise ValueError(
            f"lower and upper must both be (N, m) arrays, got {lower.shape} and {upper.shape}"
        )
    count = lower.shape[0]
    m = lower.shape[1]
    if axes is None:
        if m != body.ndim:
            raise ValueError(f"a {body.ndim}D body needs {body.ndim} box axes, got {m}")
        axes_tuple = tuple(range(body.ndim))
    else:
        axes_tuple = tuple(int(axis) for axis in axes)
        if len(axes_tuple) != m or len(set(axes_tuple)) != m:
            raise ValueError("axes must name one distinct axis per box column")
        if any(axis < 0 or axis >= body.ndim for axis in axes_tuple):
            raise ValueError(f"axes {axes_tuple} are not all in 0..{body.ndim - 1}")
        if len(set(axes_tuple)) != len(axes_tuple):
            raise ValueError("axes must be distinct")
    fixed_map: dict[int, np.ndarray] = {}
    if fixed is not None:
        items = fixed.items() if isinstance(fixed, dict) else fixed
        for axis, value in items:
            axis = int(axis)
            if axis in axes_tuple:
                raise ValueError(f"axis {axis} is both a box axis and fixed")
            if not 0 <= axis < body.ndim:
                raise ValueError(f"fixed axis {axis} is not an axis of the body")
            values = np.asarray(value, dtype=float)
            if values.ndim == 0:
                values = np.full(count, float(values))
            elif values.shape != (count,):
                raise ValueError(
                    f"fixed coordinate on axis {axis} needs shape ({count},), "
                    f"got {values.shape}"
                )
            fixed_map[axis] = values
    missing = set(range(body.ndim)) - set(axes_tuple) - set(fixed_map)
    if missing:
        raise ValueError(f"missing coordinates for axes {sorted(missing)}")
    if count == 0:
        return np.zeros(0), np.zeros((0, body.ndim))
    if np.any(upper < lower):
        raise ValueError("each upper box bound must not be below its lower bound")
    if weight_axis is not None:
        if isinstance(weight_axis, bool) or int(weight_axis) != weight_axis:
            raise ValueError("weight_axis must be an integer axis")
        weight_axis = int(weight_axis)
        if not 0 <= weight_axis < body.ndim:
            raise ValueError(f"weight_axis {weight_axis} is not an axis of the body")
    fractions, centroids = _measure_nonperiodic(
        body, lower, upper, axes_tuple, fixed_map, order, samples, weight_axis
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    fractions = np.where(fractions < _SNAP, 0.0, fractions)
    fractions = np.where(fractions > 1.0 - _SNAP, 1.0, fractions)
    # centroids: fall back to the geometric centres where fraction is zero
    geom = np.empty((count, body.ndim), dtype=float)
    for axis, values in fixed_map.items():
        geom[:, axis] = values
    for j, axis in enumerate(axes_tuple):
        geom[:, axis] = 0.5 * (lower[:, j] + upper[:, j])
    bad = ~np.all(np.isfinite(centroids), axis=1)
    empty = fractions <= 0.0
    if np.any(bad | empty):
        centroids = np.where((bad | empty)[:, None], geom, centroids)
    return fractions, centroids


def _clamp_inside_fraction(fraction: np.ndarray) -> np.ndarray:
    """Clip fractions to ``[0, 1]`` and snap within ``1e-12`` of zero or one."""
    values = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    values = np.where(values < _SNAP, 0.0, values)
    return np.where(values > 1.0 - _SNAP, 1.0, values)
