"""Property tests for composed maps and mapped meshes with mixed refinement ratios.

Each composed map keeps the contract of its parts (F, DF, det, inverse and the
declared kinks), and a mapped hierarchy evaluates its cell and face measures at
the logical positions its mixed per-axis and per-level ratios put them.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CoordinateMap,
    CoreDiscMap,
    Extruded,
    FluxSurfaceMap,
    PolarSplineMap,
    Shaped,
    Torus,
)

TURN = 2.0 * np.pi


def flux_map() -> FluxSurfaceMap:
    """Circular flux surfaces around R = 3 with a small hole at s = 0.2."""
    labels = np.linspace(0.2, 1.0, 8)
    angles = TURN * np.arange(16) / 16
    radius = 3.0 + labels[:, None] * np.cos(angles)
    height = 0.8 * labels[:, None] * np.sin(angles)
    return FluxSurfaceMap(labels, radius, height)


def disc() -> CoreDiscMap:
    return CoreDiscMap(2)


def composed_maps():
    """Composed maps: a shaped disc, a torus, an extrusion and a spline map."""
    d = disc()
    polar = PolarSplineMap(8, minor_radius=0.7, major_radius=1.5)
    return [
        pytest.param(
            Shaped(
                d,
                major_radius=1.7,
                minor_radius=0.5,
                elongation=1.6,
                triangularity=0.4,
            ),
            id="shaped-core-disc",
        ),
        pytest.param(
            Extruded(
                Shaped(
                    d,
                    major_radius=1.7,
                    minor_radius=0.5,
                    elongation=1.3,
                    triangularity=-0.2,
                )
            ),
            id="extruded-shaped-core-disc",
        ),
        pytest.param(
            Torus(
                Shaped(
                    d,
                    major_radius=1.7,
                    minor_radius=0.5,
                    elongation=1.8,
                    triangularity=0.4,
                )
            ),
            id="torus-shaped-core-disc",
        ),
        pytest.param(
            Extruded(CoreDiscMap(2, core=0.4, half_side=0.4)),
            id="extruded-core-disc",
        ),
        pytest.param(polar, id="shaped-polar-spline"),
        pytest.param(Torus(polar), id="torus-polar-spline"),
        pytest.param(Extruded(polar), id="extruded-polar-spline"),
        pytest.param(
            Shaped(
                ColellaMap(2, amplitude=0.06, lengths=(1.5, 0.5)),
                major_radius=1.7,
                minor_radius=0.5,
                elongation=1.2,
                triangularity=0.1,
            ),
            id="shaped-colella",
        ),
        pytest.param(Torus(flux_map()), id="torus-flux-surface"),
        pytest.param(Extruded(AnnulusMap(2)), id="extruded-annulus"),
    ]


def random_points(
    mapping: CoordinateMap, count: int, seed: int
) -> tuple[np.ndarray, ...]:
    """Points well inside the domain and away from kinks and a singular lower bound."""
    rng = np.random.default_rng(seed)
    bounds = mapping.bounds
    kinks = mapping.kinks
    spans = [hi - lo for lo, hi in bounds]
    sampled = 4 * count
    fractions = rng.uniform(0.08, 0.92, (mapping.ndim, sampled))
    if bounds[0][0] == 0.0 and not mapping.periodic[0]:
        # a polar map is singular at its first lower bound; stay clear of it
        fractions[0] = rng.uniform(0.15, 0.85, sampled)
    points = [
        bounds[axis][0] + spans[axis] * fractions[axis] for axis in range(mapping.ndim)
    ]
    keep = np.ones(sampled, dtype=bool)
    for axis, lines in enumerate(kinks):
        for line in lines:
            keep &= np.abs(points[axis] - line) > 1.0e-3 * spans[axis]
    points = [values[keep][:count] for values in points]
    assert all(values.size == count for values in points)
    return tuple(points)


def wrapped_difference(mapping: CoordinateMap, logical, back) -> np.ndarray:
    """The logical round-trip error, modulo the period of periodic axes."""
    differences = []
    for axis in range(mapping.ndim):
        delta = np.asarray(back[axis], dtype=float) - np.asarray(
            logical[axis], dtype=float
        )
        if mapping.periodic[axis]:
            lower, upper = mapping.bounds[axis]
            period = upper - lower
            delta = (delta + 0.5 * period) % period - 0.5 * period
        differences.append(delta)
    return np.stack(differences)


def assert_contract(mapping: CoordinateMap, count: int = 40, seed: int = 0) -> None:
    """The map's Jacobian, determinant, metric, inverse and finite differences agree."""
    points = random_points(mapping, count, seed)
    shape = (mapping.ndim, mapping.ndim, count)
    physical = mapping.physical(points)
    jacobian = mapping.jacobian(points)
    assert jacobian.shape == shape
    determinant = mapping.det(points)
    assert np.all(determinant > 0.0)
    moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
    np.testing.assert_allclose(determinant, np.linalg.det(moved), rtol=1e-9, atol=1e-11)
    for axis in range(mapping.ndim):
        span = mapping.bounds[axis][1] - mapping.bounds[axis][0]
        step = 2.0e-6 * span
        ahead, behind = list(points), list(points)
        ahead[axis] = points[axis] + step
        behind[axis] = points[axis] - step
        derivative = (
            np.array(mapping.physical(tuple(ahead)))
            - np.array(mapping.physical(tuple(behind)))
        ) / (2.0 * step)
        np.testing.assert_allclose(derivative, jacobian[:, axis], rtol=1e-5, atol=2e-6)
    inverse = mapping.inverse_jacobian(points)
    assert inverse.shape == shape
    product = np.einsum("ij...,jk...->ik...", jacobian, inverse)
    identity = np.broadcast_to(np.eye(mapping.ndim)[:, :, None], shape)
    np.testing.assert_allclose(product, identity, atol=1e-8)
    metric = mapping.metric(points)
    inverse_metric = mapping.inverse_metric(points)
    product_metric = np.einsum("ij...,jk...->ik...", metric, inverse_metric)
    np.testing.assert_allclose(product_metric, identity, atol=1e-7)
    np.testing.assert_allclose(
        mapping.cofactor(points),
        determinant[None, None, :] * np.swapaxes(inverse, 0, 1),
        atol=1e-8,
    )
    back = mapping.inverse(physical)
    np.testing.assert_allclose(
        wrapped_difference(mapping, points, back), 0.0, atol=1e-7
    )


@pytest.mark.parametrize("mapping", composed_maps())
def test_a_composed_map_keeps_the_contract_of_its_parts(mapping) -> None:
    """Bounds, periodicity, kinks and the full differential contract are inherited."""
    assert len(mapping.bounds) == mapping.ndim
    assert len(mapping.periodic) == mapping.ndim
    assert len(mapping.kinks) == mapping.ndim
    if isinstance(mapping, (Extruded, Torus)):
        inner = mapping.inner
        assert mapping.bounds[:2] == inner.bounds
        assert mapping.periodic[:2] == inner.periodic
        assert mapping.kinks[:2] == inner.kinks
        if isinstance(mapping, Torus):
            assert mapping.bounds[2] == (0.0, TURN)
            assert mapping.periodic[2] is True and mapping.kinks[2] == ()
        else:
            assert mapping.periodic[2] is False and mapping.kinks[2] == ()
    if isinstance(mapping, Shaped):
        assert mapping.bounds == mapping.inner.bounds
        assert mapping.periodic == mapping.inner.periodic
        assert mapping.kinks == mapping.inner.kinks
    assert_contract(mapping)


def test_a_composed_map_obeys_the_chain_rule_factors() -> None:
    """det DF of each composition is the factor times the det of the inner map."""
    points = random_points(CoreDiscMap(2), 30, 11)
    inner = CoreDiscMap(2)
    major, minor, elongation, triangularity = 1.6, 0.5, 1.7, 0.35
    shaped = Shaped(
        inner,
        major_radius=major,
        minor_radius=minor,
        elongation=elongation,
        triangularity=triangularity,
    )
    np.testing.assert_allclose(
        shaped.det(points),
        elongation * minor**2 * inner.det(points),
        rtol=1e-12,
    )
    extruded = Extruded(inner)
    z = np.linspace(0.1, 0.9, 15)
    grid = (points[0][:, None], points[1][:, None], z[None, :])
    expected = np.broadcast_to(
        inner.det((points[0][:, None], points[1][:, None])), (points[0].size, z.size)
    )
    np.testing.assert_allclose(extruded.det(grid), expected, rtol=1e-12)
    torus = Torus(shaped)
    angle = np.linspace(0.1, TURN - 0.1, 7)
    grid = (points[0][:, None], points[1][:, None], angle[None, :])
    radius = shaped.physical(points)[0]
    expected = np.broadcast_to(
        (radius * shaped.det(points))[:, None],
        (points[0].size, angle.size),
    )
    np.testing.assert_allclose(torus.det(grid), expected, rtol=1e-12)
    # the periodic third axis closes
    close = np.array(
        torus.physical((points[0][:, None], points[1][:, None], np.full((1, 1), TURN)))
    )
    start = np.array(
        torus.physical((points[0][:, None], points[1][:, None], np.zeros((1, 1))))
    )
    np.testing.assert_allclose(close, start, atol=1e-12)


class WrongSign(CoordinateMap):
    """A copy of a map with one column of DF negated: the deliberate break."""

    def __init__(self, inner: CoordinateMap) -> None:
        self.inner = inner
        self.ndim = inner.ndim
        self.bounds = inner.bounds
        self.periodic = inner.periodic
        self.kinks = inner.kinks
        self.singular_corners = inner.singular_corners

    def physical(self, logical):
        return self.inner.physical(logical)

    def jacobian(self, logical):
        jacobian = np.array(self.inner.jacobian(logical), copy=True)
        jacobian[:, 0] = -jacobian[:, 0]
        return jacobian

    def det(self, logical):
        return self.inner.det(logical)

    def inverse(self, physical):
        return self.inner.inverse(physical)


def test_the_contract_check_catches_a_deliberate_wrong_sign() -> None:
    """A correct map passes and the same map with a sign error in DF fails."""
    mapping = Torus(
        Shaped(
            CoreDiscMap(2),
            major_radius=1.7,
            minor_radius=0.5,
            elongation=1.4,
            triangularity=0.3,
        )
    )
    assert_contract(mapping)
    with pytest.raises(AssertionError):
        assert_contract(WrongSign(mapping))


def gauss_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def _quadrature_axes(mapping, starts, stops, order):
    nodes, weights = gauss_rule(order)
    axes = []
    for axis, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        cuts = [start]
        cuts.extend(line for line in mapping.kinks[axis] if start < line < stop)
        cuts.append(stop)
        points, axis_weights = [], []
        for first, last in zip(cuts[:-1], cuts[1:], strict=True):
            points.append(first + (last - first) * nodes)
            axis_weights.append((last - first) * weights)
        axes.append((np.concatenate(points), np.concatenate(axis_weights)))
    grid = np.meshgrid(*[axis[0] for axis in axes], indexing="ij")
    weight = np.ones_like(grid[0])
    for axis_weights in np.meshgrid(*[axis[1] for axis in axes], indexing="ij"):
        weight = weight * axis_weights
    return grid, weight


def integrate_domain(mapping: CoordinateMap, order: int = 6) -> float:
    """A Gauss-Legendre integral of det DF over the domain, cut at the kinks."""
    starts = [pair[0] for pair in mapping.bounds]
    stops = [pair[1] for pair in mapping.bounds]
    grid, weight = _quadrature_axes(mapping, starts, stops, order)
    return float(np.sum(weight * mapping.det(tuple(grid))))


def integrate_box(
    mapping: CoordinateMap,
    lower: list[float],
    upper: list[float],
    order: int = 6,
) -> float:
    """A Gauss-Legendre integral of det DF over a logical box, cut at the kinks."""
    grid, weight = _quadrature_axes(mapping, lower, upper, order)
    return float(np.sum(weight * mapping.det(tuple(grid))))


def independent_cell_volumes(
    mapping: CoordinateMap,
    lower: list[np.ndarray],
    upper: list[np.ndarray],
    order: int = 3,
) -> np.ndarray:
    """Cell volumes from the map's det with Gauss points of the package's order."""
    nodes, weights = gauss_rule(order)
    shape = np.broadcast_shapes(*(np.shape(value) for value in lower))
    volume = np.zeros(shape)
    scale = float(
        np.prod([(upper[axis] - lower[axis]).flat[0] for axis in range(mapping.ndim)])
    )
    for index in itertools.product(range(order), repeat=mapping.ndim):
        points = tuple(
            lower[axis] + (upper[axis] - lower[axis]) * nodes[index[axis]]
            for axis in range(mapping.ndim)
        )
        weight = float(np.prod([weights[i] for i in index]))
        volume = volume + weight * scale * mapping.det(points)
    return volume


def independent_face_areas(
    mapping: CoordinateMap,
    axis: int,
    position: list[np.ndarray],
    span: list[np.ndarray],
    order: int = 3,
) -> np.ndarray:
    """Face areas from geometric tangents (1D) or their cross product (3D)."""
    nodes, weights = gauss_rule(order)
    others = [other for other in range(mapping.ndim) if other != axis]
    shape = np.broadcast_shapes(*(np.shape(value) for value in position))
    area = np.zeros(shape)
    scale = float(np.prod([np.asarray(span[other]).flat[0] for other in others]))
    for index in itertools.product(range(order), repeat=len(others)):
        points = list(position)
        for k, other in enumerate(others):
            points[other] = position[other] + span[other] * nodes[index[k]]
        jacobian = mapping.jacobian(tuple(points))
        if len(others) == 1:
            element = np.linalg.norm(jacobian[:, others[0]], axis=0)
        else:
            element = np.linalg.norm(
                np.cross(jacobian[:, others[0]], jacobian[:, others[1]], axis=0),
                axis=0,
            )
        weight = float(np.prod([weights[i] for i in index]))
        area = area + weight * scale * element
    return area


HIERARCHY_CASES = [
    pytest.param(
        (12, 12, 4),
        [(2, 1, 1), (1, 2, 1)],
        Extruded(disc()),
        1e-9,
        id="extruded-core-disc-mixed",
    ),
    pytest.param(
        (12, 12, 4),
        [(2, 2, 1), (1, 2, 1)],
        Torus(
            Shaped(
                disc(),
                major_radius=1.7,
                minor_radius=0.5,
                elongation=1.6,
                triangularity=0.4,
            )
        ),
        1e-9,
        id="torus-shaped-core-disc-mixed",
    ),
    pytest.param(
        (12, 12),
        [(3, 3), (2, 2)],
        Shaped(
            disc(),
            major_radius=0.3,
            minor_radius=0.5,
            elongation=1.4,
            triangularity=0.2,
        ),
        1e-9,
        id="shaped-core-disc-ratio-3",
    ),
    pytest.param(
        (8, 16, 4),
        [(2, 1, 2), (1, 2, 1)],
        Torus(flux_map()),
        2e-4,
        id="torus-flux-surface-mixed",
    ),
    pytest.param(
        (8, 16),
        [(2, 1), (1, 2)],
        flux_map(),
        2e-4,
        id="flux-surface-mixed",
    ),
    pytest.param(
        (8, 8, 4),
        [(2, 1, 2), (2, 2, 1)],
        Torus(
            Shaped(
                ColellaMap(2, amplitude=0.05, lengths=(1.5, 0.5)),
                major_radius=1.7,
                minor_radius=0.5,
                elongation=1.3,
                triangularity=0.2,
            )
        ),
        1e-5,
        id="torus-shaped-colella-mixed",
    ),
    pytest.param(
        (8, 16, 4),
        [(2, 1, 1), (1, 2, 2)],
        Extruded(AnnulusMap(2)),
        1e-9,
        id="extruded-annulus-mixed",
    ),
]


def patch_boxes(shape, ratios):
    """Aligned boxes for levels 1 and 2 inside the middle of the base domain."""
    box1, box2 = [], []
    for axis, count in enumerate(shape):
        r1, r2 = ratios[0][axis], ratios[1][axis]
        lo = max(1, count // 4)
        hi = min(count - 1, (3 * count) // 4)
        box1.append((lo * r1, hi * r1))
        inner_lo = max(lo, (count + 1) // 3)
        inner_hi = min(hi, (2 * count + 1) // 3)
        assert inner_hi > inner_lo
        box2.append((inner_lo * r1 * r2, inner_hi * r1 * r2))
    return tuple(box1), tuple(box2)


def sample_indices(count: int) -> np.ndarray:
    fractions = (np.arange(4) + 0.5) / 4.0
    return np.unique(np.round(fractions * (count - 1)).astype(int))


@pytest.mark.parametrize(("shape", "ratios", "mapping", "volume_tol"), HIERARCHY_CASES)
def test_a_mapped_hierarchy_places_measures_with_mixed_ratios(
    shape, ratios, mapping, volume_tol
) -> None:
    """Cell volumes, face areas and patches match independent quadrature at every level."""
    mesh = AMRHierarchy(
        shape,
        mapping.bounds,
        periodic=mapping.periodic,
        map=mapping,
        refinement_ratio=list(ratios),
    )
    box1, box2 = patch_boxes(shape, ratios)
    mesh.add_patch(1, box1)
    mesh.add_patch(2, box2)
    scale = [1] * mapping.ndim
    for level, ratio in enumerate(ratios, start=1):
        scale = [old * r for old, r in zip(scale, ratio, strict=True)]
        assert mesh.level_shape(level) == tuple(
            count * factor for count, factor in zip(shape, scale, strict=True)
        )
    assert mesh.level_shape(1) == tuple(
        count * factor for count, factor in zip(shape, ratios[0], strict=True)
    )

    # the whole domain: the base cells add up to the domain's physical volume
    cells = np.ix_(*(np.arange(count) for count in shape))
    volumes = mesh.cell_volumes(0, *cells)
    assert np.all(np.isfinite(volumes)) and np.all(volumes > 0.0)
    assert volumes.sum() == pytest.approx(integrate_domain(mapping), rel=volume_tol)

    scale = [1] * mapping.ndim
    for level in range(3):
        if level > 0:
            scale = [old * r for old, r in zip(scale, ratios[level - 1], strict=True)]
        level_shape = tuple(
            count * factor for count, factor in zip(shape, scale, strict=True)
        )
        spacing = [
            (mapping.bounds[axis][1] - mapping.bounds[axis][0]) / level_shape[axis]
            for axis in range(mapping.ndim)
        ]
        indices = [sample_indices(level_shape[axis]) for axis in range(mapping.ndim)]
        index_grid = np.meshgrid(*indices, indexing="ij")
        lower = [
            mapping.bounds[axis][0] + index_grid[axis] * spacing[axis]
            for axis in range(mapping.ndim)
        ]
        upper = [value + spacing[axis] for axis, value in enumerate(lower)]
        reference = independent_cell_volumes(mapping, lower, upper)
        np.testing.assert_allclose(
            mesh.cell_volumes(level, *index_grid), reference, rtol=1e-9, atol=1e-12
        )
        for axis in range(mapping.ndim):
            face = int(indices[axis][len(indices[axis]) // 2])
            face_grid = np.meshgrid(
                *[
                    np.array([face]) if other == axis else indices[other]
                    for other in range(mapping.ndim)
                ],
                indexing="ij",
            )
            face_areas = mesh.face_areas(level, axis, *face_grid)
            position = [
                mapping.bounds[other][0] + face_grid[other] * spacing[other]
                for other in range(mapping.ndim)
            ]
            span = [
                np.zeros(face_grid[other].shape, dtype=float)
                if other == axis
                else np.full(face_grid[other].shape, spacing[other], dtype=float)
                for other in range(mapping.ndim)
            ]
            reference_areas = independent_face_areas(mapping, axis, position, span)
            np.testing.assert_allclose(
                face_areas, reference_areas, rtol=1e-8, atol=1e-11
            )

    # a patch covers the physical image of the logical box its box indices name
    for level, box in ((1, box1), (2, box2)):
        level_scale = [
            int(np.prod([ratios[step][axis] for step in range(level)]))
            for axis in range(mapping.ndim)
        ]
        level_shape = tuple(
            count * factor for count, factor in zip(shape, level_scale, strict=True)
        )
        spacing = [
            (mapping.bounds[axis][1] - mapping.bounds[axis][0]) / level_shape[axis]
            for axis in range(mapping.ndim)
        ]
        lower = [
            mapping.bounds[axis][0] + box[axis][0] * spacing[axis]
            for axis in range(mapping.ndim)
        ]
        upper = [
            mapping.bounds[axis][0] + box[axis][1] * spacing[axis]
            for axis in range(mapping.ndim)
        ]
        patch_indices = np.ix_(*(np.arange(lo, hi) for lo, hi in box))
        patch_volume = mesh.cell_volumes(level, *patch_indices).sum()
        assert patch_volume == pytest.approx(
            integrate_box(mapping, lower, upper), rel=volume_tol
        )

    # one level of refinement conserves volume and sums face areas
    coarse_indices = [
        np.arange(box1[axis][0] // ratios[0][axis], box1[axis][1] // ratios[0][axis])
        for axis in range(mapping.ndim)
    ]
    coarse_volume = mesh.cell_volumes(0, *np.ix_(*coarse_indices)).sum()
    fine_volume = mesh.cell_volumes(
        1, *np.ix_(*(np.arange(lo, hi) for lo, hi in box1))
    ).sum()
    assert coarse_volume == pytest.approx(fine_volume, rel=1e-6)
    for axis in range(mapping.ndim):
        face = box1[axis][0] // ratios[0][axis]
        coarse_face = np.meshgrid(
            *[
                np.array([face]) if other == axis else coarse_indices[other]
                for other in range(mapping.ndim)
            ],
            indexing="ij",
        )
        fine_face = np.meshgrid(
            *[
                np.array([box1[axis][0]])
                if other == axis
                else np.arange(box1[other][0], box1[other][1])
                for other in range(mapping.ndim)
            ],
            indexing="ij",
        )
        coarse_area = mesh.face_areas(0, axis, *coarse_face).sum()
        fine_area = mesh.face_areas(1, axis, *fine_face).sum()
        assert fine_area == pytest.approx(coarse_area, rel=1e-6)


class KinkMap(CoordinateMap):
    """A map with a jump of its Jacobian at y = 0.5, to test inherited kinks."""

    ndim = 2
    bounds = ((0.0, 1.0), (0.0, 1.0))
    periodic = (False, False)
    kinks = ((), (0.5,))

    def physical(self, logical):
        x, y = logical
        return x + 0.2 * y, np.where(y <= 0.5, y, 0.5 + 2.0 * (y - 0.5))


def test_composed_maps_declare_and_enforce_the_kinks_of_their_inner_map() -> None:
    """Kinks survive composition and still have to fall on base cell faces."""
    kinked = KinkMap()
    shaped = Shaped(kinked, minor_radius=0.5, major_radius=1.0)
    for mapping in (Extruded(kinked), shaped, Torus(shaped)):
        assert mapping.kinks == kinked.kinks + ((),) * (mapping.ndim - 2)
    aligned = AMRHierarchy((8, 8, 3), map=Extruded(kinked))
    assert aligned.map.kinks == ((), (0.5,), ())
    with pytest.raises(ValueError, match="kink"):
        AMRHierarchy((7, 7, 3), map=Extruded(kinked))
    with pytest.raises(ValueError, match="kink"):
        AMRHierarchy((8, 7), map=shaped)
    with pytest.raises(ValueError, match="kink"):
        AMRHierarchy((8, 9), map=CoreDiscMap(2))
    with pytest.raises(ValueError, match="kink"):
        AMRHierarchy(
            (9, 8, 4),
            map=Torus(Shaped(disc(), minor_radius=0.5, major_radius=1.7)),
        )
    # a kink at half axis is a face for base sizes with even cells on its axis
    accepted = AMRHierarchy((7, 8), map=shaped)
    assert accepted.map.kinks == ((), (0.5,))
    # refinement keeps the kink on cell faces because every ratio is an integer
    refined = AMRHierarchy(
        (12, 12),
        refinement_ratio=[2, 3],
        map=Shaped(CoreDiscMap(2), major_radius=0.3, minor_radius=0.5),
    )
    for level in (0, 1, 2):
        for line in refined.map.kinks[0]:
            index = (
                (line - refined.bounds[0][0])
                / (refined.bounds[0][1] - refined.bounds[0][0])
                * refined.level_shape(level)[0]
            )
            assert abs(index - round(index)) < 1e-9
