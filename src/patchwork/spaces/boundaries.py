"""The conditions on a hierarchy's boundary and on bodies inside it.

The faces of the domain's bounding box (`faces_of`), the conditions on them
(`Dirichlet`, `Neumann`), and the bodies inside the domain (`EmbeddedDirichlet`,
`EmbeddedNeumann`, `EmbeddedFloating`) with the location of their surfaces on mesh edges
(`_surface_crossing`). The spaces (`patchwork.spaces.nodes`,
`patchwork.spaces.cells`) number their unknowns against them; the solvers
(`patchwork.solvers`) build their equations from them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from methodcard import method

#: The faces of the domain's bounding box, as ``(axis, side)`` with side 0 the
#: lower one. A 1D domain has the two ``x`` faces, a 2D one also the ``y`` faces
#: (see `faces_of`).
FACES = {
    "x_lower": (0, 0),
    "x_upper": (0, 1),
    "y_lower": (1, 0),
    "y_upper": (1, 1),
    "z_lower": (2, 0),
    "z_upper": (2, 1),
}


def faces_of(ndim: int) -> dict[str, tuple[int, int]]:
    """The faces of the bounding box of a domain of ``ndim`` dimensions."""
    return {face: where for face, where in FACES.items() if where[0] < ndim}


#: The rest of the boundary of a domain that does not fill its rectangle
#: (``AMRHierarchy(base_boxes=...)``): the edges inside the rectangle.
INNER = "inner"

Value = float | Callable[..., Any]


@dataclass(frozen=True)
class Dirichlet:
    """A prescribed potential on a domain face: a number or ``value(x, ...)``, one array per axis."""

    value: Value = 0.0


@dataclass(frozen=True)
class Neumann:
    """A prescribed outward normal derivative on a domain face.

    ``gradient`` is a number or ``gradient(x, y)`` (``gradient(x)`` in 1D),
    evaluated at the middle of every cell edge on the face (at the face's node
    in 1D); zero is the natural condition.
    """

    gradient: Value = 0.0


@dataclass(frozen=True)
class EmbeddedDirichlet:
    """A body inside the domain held at one potential.

    ``inside(points)`` takes coordinates ``(ndim, n)`` inside the domain and returns
    which of them the body contains. Nodes inside are fixed at ``value``. On a
    mesh edge from a node outside to a node inside, the surface is located by
    bisection of ``inside`` (or by ``fraction(outside, inside)``, the fraction
    of the edge from the outside node at which the surface crosses it; across a
    periodic face ``inside`` is then the node's image beyond the face), and the
    equation of the outside node uses the distance to the surface instead of
    the mesh spacing: the Shortley-Weller stencil at nodes with four equal
    cells around them, a two-point flux to the surface elsewhere. On a mapped
    hierarchy and with ``NodalPoisson(mass="centered")`` the nodes inside next to
    the surface are extrapolated through it instead (`patchwork.spaces.ghosts`);
    ``fraction`` is then also called for lines across a cell and along the normal.
    """

    inside: Callable[[np.ndarray], Any]
    value: float = 0.0
    fraction: Callable[[np.ndarray, np.ndarray], Any] | None = None


@dataclass(frozen=True)
class EmbeddedNeumann:
    r"""A body inside the domain with a prescribed normal derivative on its surface.

    ``inside`` and ``fraction`` are those of `EmbeddedDirichlet`. ``gradient``
    is $\partial_n\phi$ along the surface normal pointing out of the body
    into the domain (zero: an insulator, no flux through the surface). Nodes
    inside are no unknowns: their value is zero and nothing couples to them.
    On a cut edge the derivative along the edge at the surface is taken as
    ``gradient`` times the cosine between the edge and the normal; the
    gradient along the surface is left out, which is exact where the
    potential's gradient is normal to the surface and costs accuracy where it
    is not. ``normal(points)`` gives the unit normals ``(ndim, k)`` at surface
    points ``(ndim, k)``; by default they are estimated from ``inside``
    (`_surface_normals`).
    """

    inside: Callable[[np.ndarray], Any]
    gradient: float = 0.0
    fraction: Callable[[np.ndarray, np.ndarray], Any] | None = None
    normal: Callable[[np.ndarray], Any] | None = None


#: The directions around a surface point that `_surface_normals` probes, per dimension.
_NORMAL_PROBES = {1: 2, 2: 64, 3: 256}


def _probe_directions(ndim: int) -> np.ndarray:
    """Unit vectors ``(ndim, m)`` spread evenly over the circle or the sphere."""
    count = _NORMAL_PROBES[ndim]
    if ndim == 1:
        return np.array([[-1.0, 1.0]])
    if ndim == 2:
        angle = 2.0 * np.pi * (np.arange(count) + 0.5) / count
        return np.stack((np.cos(angle), np.sin(angle)))
    # a Fibonacci sphere
    k = np.arange(count) + 0.5
    polar = np.arccos(1.0 - 2.0 * k / count)
    azimuth = np.pi * (1.0 + 5.0**0.5) * k
    return np.stack(
        (
            np.cos(azimuth) * np.sin(polar),
            np.sin(azimuth) * np.sin(polar),
            np.cos(polar),
        )
    )


def _rough_normals(
    inside: Callable[[np.ndarray], Any],
    points: np.ndarray,
    radius: np.ndarray,
    wrap: Callable[[np.ndarray], np.ndarray],
    required: bool = True,
) -> np.ndarray:
    """Unit normals to within a few degrees: the mean direction to the outside probes.

    The probes are a circle (sphere) of ``radius`` around each point. Where they
    show no side (a plate without thickness) it raises, or gives NaN if the
    normal is not ``required``.
    """
    ndim, count = points.shape
    directions = _probe_directions(ndim)
    probes = points[:, :, None] + radius[None, :, None] * directions[:, None, :]
    hit = np.asarray(inside(wrap(probes.reshape(ndim, -1))), dtype=bool)
    outside = ~hit.reshape(count, directions.shape[1])
    normal = (directions[:, None, :] * outside[None]).sum(axis=2)
    length = np.linalg.norm(normal, axis=0)
    # opposite directions cancel to round-off
    none = length < 1.0e-9 * directions.shape[1]
    if not required:
        return np.where(none, np.nan, normal / np.where(none, 1.0, length))
    if np.any(none):
        raise ValueError(
            "no surface normal found at a point of an embedded Neumann body: "
            "pass EmbeddedNeumann(normal=...)"
        )
    return normal / length


def _tangents(normal: np.ndarray) -> list[np.ndarray]:
    """Unit vectors ``(ndim, k)`` that span the plane normal to each ``normal``."""
    ndim = normal.shape[0]
    if ndim == 2:
        return [np.stack((-normal[1], normal[0]))]
    # the axis least aligned with the normal, made orthogonal to it
    axis = np.argmin(np.abs(normal), axis=0)
    unit = np.zeros_like(normal)
    unit[axis, np.arange(normal.shape[1])] = 1.0
    first = np.cross(normal, unit, axis=0)
    first /= np.linalg.norm(first, axis=0)
    return [first, np.cross(normal, first, axis=0)]


#: The halvings of an edge that locate an embedded surface on it: the fraction
#: is known to 2**-48 of the edge.
_SURFACE_BISECTIONS = 48

#: The cost of a call of a body's ``inside`` in points: a call with this many
#: points costs about twice an empty one. `_surface_crossing` evaluates
#: several bisection steps in one call while the points are cheaper than the call.
_POINTS_PER_CALL = 10_000


def _section_bits(count: int) -> int:
    """The bisection steps per call of ``inside`` for ``count`` edges: a divisor of 48."""
    return min(
        (1, 2, 3, 4, 6, 8),
        key=lambda bits: (
            (_SURFACE_BISECTIONS // bits) * (_POINTS_PER_CALL + count * (2**bits - 1))
        ),
    )


def _surface_crossing(
    inside: Callable[[np.ndarray], Any],
    start: np.ndarray,
    step: np.ndarray,
    wrap: Callable[[np.ndarray], np.ndarray] = lambda points: points,
) -> np.ndarray:
    """Fraction of each segment ``start + t * step`` at which it enters a body.

    ``start`` and ``step`` are ``(ndim, k)``; ``start`` is outside the body,
    ``start + step`` inside. The result is that of `_SURFACE_BISECTIONS`
    bisections of ``inside`` (the upper end of the last interval), but each
    call of ``inside`` evaluates the points of several bisection steps at once
    (all ``2**b - 1`` points that ``b`` steps might visit), which are then
    replayed: the same points and the same answer in a few calls instead of 48.
    ``wrap`` moves the points into the domain (along its periodic axes).
    """
    count = start.shape[1]
    bits = _section_bits(count)
    pieces = 2**bits
    low = np.zeros(count)
    high = np.ones(count)
    # the dyadic points of one round, exact in floating point: low + j / 2**r
    grid = np.arange(1, pieces) / pieces
    rows = np.arange(count)
    for _ in range(_SURFACE_BISECTIONS // bits):
        width = high - low
        middle = low[:, None] + width[:, None] * grid  # (k, pieces - 1)
        points = start[:, :, None] + middle[None] * step[:, :, None]
        hit = np.asarray(inside(wrap(points.reshape(start.shape[0], -1))), dtype=bool)
        # the ends of the interval: outside at 0, inside at ``pieces``
        hit = np.concatenate(
            (
                np.zeros((count, 1), dtype=bool),
                hit.reshape(count, pieces - 1),
                np.ones((count, 1), dtype=bool),
            ),
            axis=1,
        )
        lower = np.zeros(count, dtype=np.int64)
        upper = np.full(count, pieces, dtype=np.int64)
        for _ in range(bits):
            half = (lower + upper) // 2
            found = hit[rows, half]
            upper = np.where(found, half, upper)
            lower = np.where(found, lower, half)
        low, high = low + lower * (width / pieces), low + upper * (width / pieces)
    return high


def _surface_normals(
    inside: Callable[[np.ndarray], Any],
    points: np.ndarray,
    radius: np.ndarray,
    wrap: Callable[[np.ndarray], np.ndarray] = lambda points: points,
    required: bool = True,
) -> np.ndarray:
    """Unit normals ``(ndim, k)`` out of a body at its surface ``points`` ``(ndim, k)``.

    A rough normal from the probes of a circle (sphere) of ``radius`` around
    each point (`_rough_normals`); then, along each tangent of it, the surface
    is found by bisection a distance ``radius`` to either side, and the normal
    is that of the chords between those points: exact for a plane, off by
    about ``(radius / R)**2`` on a surface of curvature radius ``R``. Where a
    chord's ends are not found (a corner, or a feature smaller than
    ``radius``) the rough normal stays. ``wrap`` moves points into the domain.
    In 1D the normal is the rough one, which is exact. Without any normal it
    raises, or gives NaN if it is not ``required``.
    """
    ndim, count = points.shape
    normal = _rough_normals(inside, points, radius, wrap, required)
    if ndim == 1:
        return normal
    chords, found = [], np.ones(count, dtype=bool)
    for tangent in _tangents(normal):
        ends = []
        for sign in (-1.0, 1.0):
            middle = points + sign * radius * tangent
            # from outside the body to inside it, along the rough normal
            start = middle + 2.0 * radius * normal
            step = -4.0 * radius * normal
            found &= ~np.asarray(inside(wrap(start)), dtype=bool)
            found &= np.asarray(inside(wrap(start + step)), dtype=bool)
            fraction = _surface_crossing(inside, start, step, wrap)
            ends.append(start + fraction * step)
        chords.append(ends[1] - ends[0])
    if ndim == 2:
        refined = np.stack((chords[0][1], -chords[0][0]))
    else:
        refined = np.cross(chords[0], chords[1], axis=0)
    refined /= np.linalg.norm(refined, axis=0)
    # the side of the rough normal: out of the body
    refined *= np.sign(np.sum(refined * normal, axis=0))
    return np.where(found, refined, normal)


def _evaluate(value: Value, *coordinates: np.ndarray) -> np.ndarray:
    """A face value at points (one array per axis): a number, or the result of a callable."""
    result = value(*coordinates) if callable(value) else value
    return np.broadcast_to(np.asarray(result, dtype=float), coordinates[0].shape).copy()


@method(
    equations={
        "energy": r"E \mathrel{+}= s\,(w\,u - w_s U)^2 \quad \text{per surface coupling } s",
        "net_flux": r"\oint_{\partial B} a\,\partial_n u\, dA = S, \qquad U \text{ uniform over } B",
    },
    assumptions=(
        r"$S$ = `source`, the integral of $f$ over the body; zero for an isolated conductor",
        "the operator stays symmetric; a floating body does not anchor the solution",
    ),
)
@dataclass(frozen=True)
class EmbeddedFloating:
    r"""A floating body inside the domain: one uniform value, an unknown.

    ``inside`` and ``fraction`` are those of
    `EmbeddedDirichlet`. ``source`` is the integral of
    ``f`` over the body: the net flux the body's surface carries,
    $\oint a\,\partial_n u$ outward from the domain into it; zero for an
    isolated conductor (no net charge, or no net current for a magnetic vector
    potential).
    """

    inside: Callable[[np.ndarray], Any]
    source: complex = 0.0
    fraction: Callable[[np.ndarray, np.ndarray], Any] | None = None


Body = EmbeddedDirichlet | EmbeddedFloating
