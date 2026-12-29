"""A mapped hierarchy inverts many points by a table, with the results of the map."""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

import patchwork.maps.fast_inverse as fast
from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CompositeNodes,
    CoordinateMap,
    CoreDiscMap,
    Extruded,
    FluxSurfaceMap,
    Shaped,
    SquareRingMap,
    TableMap,
    TokamakMap,
    Torus,
)
from patchwork.solvers.reuse import hierarchy_layout

pytestmark = pytest.mark.skipif(
    MPI.COMM_WORLD.Get_size() > 1, reason="a single-rank hierarchy"
)
TURN = 2.0 * np.pi


class Ring(CoordinateMap):
    """A map of a user: its formula alone."""

    ndim = 2
    periodic = (False, True)
    bounds = ((0.3, 1.0), (0.0, TURN))

    def physical(self, logical):
        """A twisted, elongated ring."""
        r, t = logical
        return 3.0 + r * np.cos(t + 0.4 * r * np.sin(t)), 1.6 * r * np.sin(t)


def surfaces() -> FluxSurfaceMap:
    s = np.linspace(0.1, 1.0, 17)[:, None]
    angle = TURN * np.arange(32) / 32
    return FluxSurfaceMap(
        s[:, 0], 3.0 + s * np.cos(angle) - 0.1 * s**2, 1.6 * s * np.sin(angle)
    )


MAPS = {
    "colella": lambda: ColellaMap(2),
    "square_ring": SquareRingMap,
    "core_disc": lambda: CoreDiscMap(2),
    "tokamak": lambda: TokamakMap(2),
    "flux_surfaces": surfaces,
    "formula": Ring,
}


def refined(mapping: CoordinateMap) -> AMRHierarchy:
    mesh = AMRHierarchy((12, 24), mapping.bounds, map=mapping)
    mesh.add_patch(level=1, box=((8, 16), (16, 32)))
    mesh.allocate_field("q", centering="node", halo=2)
    return mesh


def exactly(mapping: CoordinateMap) -> AMRHierarchy:
    """A hierarchy that never makes a table."""
    mesh = refined(mapping)
    mesh._point_inverse().remaining = None
    return mesh


def tabled(mapping: CoordinateMap) -> AMRHierarchy:
    """A hierarchy whose next point is inverted by the table."""
    mesh = refined(mapping)
    mesh._point_inverse().remaining = 0
    return mesh


def inside(mesh: AMRHierarchy, count: int) -> np.ndarray:
    lower, upper = np.array(mesh.bounds).T[:, :, None]
    points = np.random.default_rng(3).uniform(size=(2, count))
    return lower + (upper - lower) * points


def assert_same_points(mesh, found, expected, tolerance=1e-12) -> None:
    for axis, (lower, upper) in enumerate(mesh.bounds):
        width = upper - lower
        off = np.abs(found[axis] - expected[axis]) / width
        if mesh.periodic[axis]:
            off = np.minimum(off, 1.0 - off)
        assert np.nanmax(off) < tolerance
        np.testing.assert_array_equal(np.isnan(found[axis]), np.isnan(expected[axis]))


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("name", MAPS)
def test_the_table_gives_the_points_of_the_map(name) -> None:
    mapping = MAPS[name]()
    exact, mesh = exactly(mapping), tabled(mapping)
    points = mesh.physical_points(tuple(inside(mesh, 4000)))
    points[0][7] = np.nan
    points[1][8] = np.inf
    expected = exact.logical_points(points)
    assert exact._inverse.table is None
    found = mesh.logical_points(points)
    assert mesh._inverse.table is not None
    assert_same_points(mesh, found, expected)
    # alone, a point is where it is among the others
    alone = [mesh.logical_points(tuple(v[n : n + 1] for v in points)) for n in range(9)]
    np.testing.assert_array_equal(
        np.stack([np.concatenate(v) for v in zip(*alone, strict=True)]),
        np.stack(found)[:, :9],
    )


@pytest.mark.parametrize("name", MAPS)
def test_points_on_faces_walls_and_corners_take_the_inverse_of_the_map(name) -> None:
    mapping = MAPS[name]()
    exact, mesh = exactly(mapping), tabled(mapping)
    nodes = [
        np.linspace(*box, 2 * n + 1)
        for box, n in zip(mesh.bounds, (12, 24), strict=True)
    ]
    # every node, and points on one face only
    grids = [
        np.meshgrid(nodes[0], nodes[1]),
        np.meshgrid(nodes[0], nodes[1][:-1] + 0.3 * np.diff(nodes[1])),
        np.meshgrid(nodes[0][:-1] + 0.3 * np.diff(nodes[0]), nodes[1]),
    ]
    on_faces = np.concatenate([np.stack([v.ravel() for v in g]) for g in grids], axis=1)
    points = mesh.physical_points(tuple(on_faces))
    for given in (points, tuple(v.astype(np.float32) for v in points)):
        expected = exact.logical_points(given)
        found = mesh.logical_points(given)
        if given is points:
            np.testing.assert_array_equal(np.stack(found), np.stack(expected))
        else:
            assert_same_points(mesh, found, expected, 1e-10)
        np.testing.assert_array_equal(mesh.locate(*given), exact.locate(*given))
        np.testing.assert_array_equal(mesh.cell_key(*given), exact.cell_key(*given))
    assert mesh._inverse.table is not None


@pytest.mark.parametrize("name", ["colella", "core_disc", "tokamak", "flux_surfaces"])
def test_points_outside_the_domain_stay_outside(name) -> None:
    mapping = MAPS[name]()
    exact, mesh = exactly(mapping), tabled(mapping)
    corners = np.array(mesh.physical_points(tuple(inside(mesh, 500))))
    lower, upper = corners.min(axis=1)[:, None], corners.max(axis=1)[:, None]
    points = lower + (upper - lower) * np.random.default_rng(1).uniform(
        -0.2, 1.2, (2, 1500)
    )
    expected = exact.cell_key(*points)
    np.testing.assert_array_equal(mesh.cell_key(*points), expected)
    assert mesh._inverse.table is not None


@pytest.mark.parametrize("name", MAPS)
def test_deposit_and_gather_are_those_of_the_map(name) -> None:
    mapping = MAPS[name]()
    exact, mesh = exactly(mapping), tabled(mapping)
    points = mesh.physical_points(tuple(inside(mesh, 3000)))
    charge = np.random.default_rng(5).normal(1.0, 0.5, 3000)
    results = []
    for one in (exact, mesh):
        one.deposit(*points, charge, "q")
        one.accumulate_halos("q")
        nodes = CompositeNodes(one)
        deposited = nodes.from_patches("q")
        assert deposited.sum() == pytest.approx(charge.sum(), rel=1e-12)
        composite = nodes.deposit(np.stack(points), charge)
        values = np.random.default_rng(6).normal(size=nodes.num_nodes)
        nodes.to_patches(values, "q")
        one.exchange_halos("q")
        results.append((deposited, composite, one.interpolate(*points, "q")))
    for found, expected in zip(results[1], results[0], strict=True):
        np.testing.assert_allclose(found, expected, rtol=0, atol=1e-10)
    assert exact._inverse.table is None and mesh._inverse.table is not None


def test_the_table_comes_after_enough_points_and_stays() -> None:
    mapping = TokamakMap(2)
    mesh = refined(mapping)
    layout = hierarchy_layout(mesh)
    points = mesh.physical_points(tuple(inside(mesh, 1000)))
    mesh.logical_points(points)
    mesh.logical_points(points)
    assert mesh._inverse.table is None
    mesh.logical_points(points)
    table = mesh._inverse.table
    assert isinstance(table, TableMap)
    assert hierarchy_layout(mesh) == layout
    # the hierarchies made from this one take it over
    tags = np.zeros((12, 24), dtype=bool)
    tags[2:6, 2:6] = True
    assert mesh.regrid({0: tags})._inverse.table is table


def test_a_map_with_a_cheap_inverse_gets_no_table() -> None:
    class Closed(Ring):
        """An inverse of its own, and nothing said about a table."""

        def inverse(self, physical):
            """By the derived one, for the test."""
            return CoordinateMap.inverse(self, physical)

    class Slow(Closed):
        """The same, but it asks for a table."""

        table_after = 5

    class Never(Ring):
        """The derived inverse without a table."""

        table_after = None

    assert fast.table_after(Closed()) is None
    assert fast.table_after(Never()) is None
    assert fast.table_after(Slow()) == 5
    assert fast.table_after(Ring()) == CoordinateMap.table_after
    assert fast.table_after(AnnulusMap(2)) is None
    assert fast.table_after(TableMap(ColellaMap(2), 16)) is None


@pytest.mark.parametrize(
    "mapping",
    [
        pytest.param(TokamakMap(3), id="tokamak"),
        pytest.param(Torus(Ring()), id="torus"),
        pytest.param(Extruded(Shaped(CoreDiscMap(2), 2.0, 0.5, 1.4, 0.2)), id="column"),
    ],
)
def test_a_composed_map_takes_the_table_of_the_map_inside(mapping) -> None:
    meshes = []
    for remaining in (None, 0):
        mesh = AMRHierarchy((6, 6, 8), mapping.bounds, map=mapping)
        mesh.allocate_field("q", centering="node", halo=2)
        mesh._point_inverse().remaining = remaining
        meshes.append(mesh)
    exact, mesh = meshes
    lower, upper = np.array(mesh.bounds).T[:, :, None]
    points = lower + (upper - lower) * np.random.default_rng(3).uniform(size=(3, 2000))
    points[:, :3] = (lower + upper) / 2.0
    points[0, 3:6] = upper[0]
    physical = mesh.physical_points(tuple(points))
    expected, found = exact.logical_points(physical), mesh.logical_points(physical)
    assert exact._inverse.table is None and mesh._inverse.table is not None
    assert_same_points(mesh, found, expected)
    np.testing.assert_array_equal(found[2], expected[2])
    np.testing.assert_array_equal(mesh.cell_key(*physical), exact.cell_key(*physical))


def test_a_composed_map_with_its_own_inverse_keeps_it() -> None:
    class Own(Torus):
        """A torus that inverts itself."""

        def inverse(self, physical):
            """The one of the torus."""
            return super().inverse(physical)

    inverse = fast.FastInverse(Own(Ring()), Own(Ring()).bounds, (False, True, True))
    assert inverse.around == [] and inverse.remaining is None


def test_a_composed_map_can_switch_the_table_off() -> None:
    class Never(TokamakMap):
        """A tokamak without a table."""

        table_after = None

    plane = Never(2)
    for mapping in (plane, Torus(plane)):
        inverse = fast.FastInverse(mapping, mapping.bounds, mapping.periodic)
        assert inverse.remaining is None
    assert TokamakMap(2).table_after is not None


class Bent(Ring):
    """A ring whose formula and kinks a test chooses."""

    def __init__(self, bump, kinks=((), ())) -> None:
        """``bump(r)`` is added to the first coordinate."""
        self.bump, self.kinks = bump, kinks

    def physical(self, logical):
        """The ring and the bump."""
        x, y = super().physical(logical)
        return x + self.bump(np.asarray(logical[0], dtype=float)), y


@pytest.mark.parametrize(
    "mapping",
    [
        pytest.param(Bent(np.zeros_like, ((0.3 + 0.7 / np.pi,), ())), id="kink"),
        pytest.param(Bent(lambda r: np.where(r > 0.99, np.nan, 0.0)), id="not-finite"),
        pytest.param(Bent(lambda r: 1e-4 * np.sin(900.0 * r)), id="rough"),
    ],
)
def test_a_map_without_a_good_table_keeps_its_own_inverse(mapping) -> None:
    inverse = fast.FastInverse(mapping, mapping.bounds, mapping.periodic)
    inverse.remaining = 1
    logical = (np.array([0.5, 0.61]), np.array([1.0, 2.0]))
    points = mapping.physical(logical)
    found = inverse(points, lambda: (12, 24))
    assert inverse.table is None and inverse.remaining is None
    np.testing.assert_array_equal(found, mapping.inverse(points))


def test_a_map_changed_after_the_table_is_still_inverted() -> None:
    mapping = Bent(np.zeros_like)
    mesh = tabled(mapping)
    logical = inside(mesh, 200)
    mesh.logical_points(mesh.physical_points(tuple(logical)))
    mapping.bump = lambda r: 0.05 * r
    found = mesh.logical_points(mesh.physical_points(tuple(logical)))
    assert_same_points(mesh, found, logical)


def test_a_composed_map_completes_what_the_inner_one_leaves_out() -> None:
    class Bare(CoordinateMap):
        """The unit square moved off the axis, and nothing declared."""

        ndim = 2

        def physical(self, logical):
            """A shift."""
            return logical[0] + 2.0, logical[1]

    unit = ((0.0, 1.0), (0.0, 1.0))
    for outer, last in ((Extruded, 1.0), (Torus, TURN)):
        mapping = outer(Bare())
        assert mapping.bounds == (*unit, (0.0, last))
        assert mapping.kinks == ((), (), ())
        assert mapping.periodic == (False, False, outer is Torus)
    assert Shaped(Bare()).bounds == unit
