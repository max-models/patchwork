"""What is not pointwise for a `Field` on a hierarchy: markers, reductions, gradient, files.

Rank-count agnostic, as `test_field_algebra`: they run serially and under any
``mpirun -n N``. `serial` makes the same hierarchy on this rank alone, for the results that
must not depend on the ranks.
"""

from __future__ import annotations

import os
from itertools import product
from typing import Any

import cunumpy as xp
import numpy as np
import pytest
from maybempi import MPI

from patchwork import (
    CUBIC,
    LINEAR,
    QUADRATIC,
    AMRHierarchy,
    CompositeNodes,
    Field,
    UniformMesh,
    Weighting,
    splines,
)
from patchwork.mesh.node_fields import node_copies
from patchwork.tests.unit._components_job import mesh_of, tags_of
from patchwork.tests.unit.test_ratio_per_axis import every_case, refined

COMM = MPI.COMM_WORLD
SIZE = COMM.Get_size()
PLACED = ["spread", "split", "idle"]
#: The mesh of `mesh_of`: a level edge, a wall and the seam are among these positions.
SPECIAL = [0.0, 0.25, 0.375, 0.5, 0.5625, 0.625, 0.875, 1.0]


def serial(mesh: AMRHierarchy) -> AMRHierarchy:
    """The same patches, all on this rank."""
    base = [p.box for p in mesh.patches if p.level == 0]
    made = AMRHierarchy(
        base_shape=mesh.base_shape,
        refinement_ratio=mesh.refinement_ratio,
        bounds=mesh.bounds,
        periodic=mesh.periodic,
        geometry=mesh.geometry,
        base_boxes=base,
        comm=MPI.COMM_SELF,
    )
    for patch in mesh.patches[len(base) :]:
        made.add_patch(level=patch.level, box=patch.box)
    assert [p.box for p in made.patches] == [p.box for p in mesh.patches]
    return made


def filled(field: Field, *functions: Any) -> Field:
    """A function of the node positions per component, on the patches' own nodes."""
    for patch in field.mesh.local_patches:
        array = field.on_patch(patch)
        whole = np.meshgrid(*patch.node_coordinates(field.mesh), indexing="ij")
        block = tuple(slice(*b) for b in array.layout.index_bounds[: field.ndim])
        x = [a[block] for a in whole]
        for c, function in enumerate(functions):
            array.local[..., c] = xp.asarray(function(*x) + 0.0 * x[0])
    field.fill_halos()
    return field


def wave(*x: Any) -> Any:
    """Smooth and periodic along the first axis, with no symmetry."""
    return np.sin(2 * np.pi * x[0] + 0.3) * np.cos(2.0 * x[-1] + 0.1) + 0.2 * x[-1]


def markers(ndim: int, count: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """The same markers on all ranks: random ones, and all combinations of `SPECIAL`."""
    rng = np.random.default_rng(3)
    special = np.array(list(product(SPECIAL, repeat=ndim))).T
    x = np.concatenate((rng.random((ndim, count)), special), axis=1)
    return x, rng.normal(size=x.shape[1])


def mine(field: Field, x: np.ndarray) -> np.ndarray:
    """Which of the markers this rank owns."""
    return field.mesh.owner(*x, field.storage) == field.mesh.comm.Get_rank()


def assert_same_nodes(field: Field, other: Field, tol: float = 1e-13) -> None:
    """The own nodes of ``field`` are those of ``other``, a field on `serial`'s hierarchy."""
    for patch, whole in zip(field.mesh.patches, other.mesh.patches, strict=True):
        if patch.is_local:
            array = field.on_patch(patch)
            expected = other.on_patch(whole).local[array.layout.global_slices()]
            np.testing.assert_allclose(array.local, expected, rtol=0, atol=tol)


# Gather -----------------------------------------------------------------------#


@pytest.mark.parametrize("placed", PLACED)
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_gather_of_a_product_is_exact_for_linear_fields(
    ndim: int, placed: str
) -> None:
    """On every level and across the level edges, with nothing registered."""
    mesh = mesh_of(ndim, placed, periodic=False)

    def electric(*x: Any) -> list[Any]:
        y, z = x[1], x[-1]
        return [1.0 + 2.0 * x[0] - y, 0.5 * y - 3.0 * z, x[0] + y + z]

    E = filled(Field(mesh, 3), *(lambda *x, c=c: electric(*x)[c] for c in range(3)))
    B = Field(mesh, 3)
    steady = np.array([0.3, -1.1, 0.7])
    for c in range(3):
        B.set_field_data(steady[c], component=c)
    x, _ = markers(ndim)
    x = x[:, mine(E, x)]
    found = E.cross(B).gather(x)
    assert found.shape == (3, x.shape[1])
    exact = np.cross(np.stack(electric(*x), axis=-1), steady).T
    np.testing.assert_allclose(found, exact, rtol=0, atol=1e-12)
    levels = {mesh.patches[n].level for n in np.unique(mesh.locate(*x))}
    assert SIZE > 1 or levels == {0, 1, 2}
    assert mesh.field_names == ()


@pytest.mark.parametrize("placed", PLACED)
def test_the_markers_do_not_depend_on_the_ranks(placed: str) -> None:
    mesh = mesh_of(2, placed)
    alone = serial(mesh)
    x, q = markers(2)
    field, whole = (
        filled(Field(mesh, 2), wave, wave),
        filled(Field(alone, 2), wave, wave),
    )
    own = mine(field, x)
    np.testing.assert_allclose(
        (field * field).gather(x[:, own]), (whole * whole).gather(x)[:, own], atol=1e-14
    )
    values = np.stack((q, 2.0 - q))
    for name in ("scatter", "deposit_density"):
        getattr(field, name)(x[:, own], values[:, own])
        getattr(whole, name)(x, values)
        field.exchange_halos()
        whole.exchange_halos()
        assert_same_nodes(field, whole, tol=1e-10)


def test_stale_halos_are_filled_once(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = mesh_of(2, "split")
    field = filled(Field(mesh), wave)
    x = markers(2)[0]
    x = x[:, mine(field, x)]
    calls = []
    fill = AMRHierarchy.exchange_halos

    def counted(self: Any, name: Any, **options: Any) -> None:
        calls.append(name)
        fill(self, name, **options)

    monkeypatch.setattr(AMRHierarchy, "exchange_halos", counted)
    field.gather(x)
    assert calls == []
    result = 2.0 * field
    first = result.gather(x)
    assert len(calls) == 1
    np.testing.assert_array_equal(result.gather(x), first)
    assert len(calls) == 1
    result += 1.0
    np.testing.assert_allclose(result.gather(x), first + 1.0, atol=1e-13)
    assert len(calls) == 2


def test_no_markers_at_all_or_none_on_a_rank() -> None:
    mesh = mesh_of(2, "idle")
    none = np.empty((2, 0))
    for count in (1, 3):
        field = Field(mesh, count)
        field.set_field_data(2.0)
        assert field.gather(none).shape == (count, 0)
        for method in (field.scatter, field.deposit_density):
            method(none, np.empty((count, 0)))
            field.exchange_halos()
            assert field.sum(component=0) == 2.0 * CompositeNodes(mesh).num_nodes
        # one marker, so on one rank only
        x = np.full((2, 1), 0.3)[:, mine(field, np.full((2, 1), 0.3))]
        assert np.all(field.gather(x) == 2.0)
        field.scatter(x, np.ones((count, x.shape[1])))
        total = 2.0 * CompositeNodes(mesh).num_nodes + 1.0
        assert field.sum(component=0) == pytest.approx(total, abs=1e-12)


def test_markers_on_edges_walls_the_seam_and_outside() -> None:
    """As in `AMRHierarchy.interpolate`: the patch that starts there, zero outside."""
    mesh = mesh_of(2, "split")  # periodic along x, walls along y
    number = Field(mesh)  # the level of the patch, which jumps at the level edges
    for patch in mesh.local_patches:
        number.on_patch(patch).local[...] = 1.0 + patch.level
    number.fill_halos()

    def at(x: float, y: float) -> float:
        point = np.array([[x], [y]])
        own = mine(number, point)
        found = number.gather(point[:, own]).sum()
        return float(COMM.allreduce(found, op=MPI.SUM))

    assert at(0.25, 0.5) == 2.0  # the level-1 patch starts at x = 0.25
    assert at(0.875, 0.5) == 1.0  # and one ends at x = 0.875
    assert (
        at(0.4, 0.5625) == 2.0
    )  # a level-2 patch ends at y = 0.5625, x starts at 0.375
    assert at(0.1, 1.0) == 1.0  # the wall
    assert at(0.1, 1.01) == at(0.1, -0.01) == 0.0  # outside
    assert at(1.3, 0.5) == at(0.3, 0.5) == 2.0  # around the periodic axis
    assert at(1.0, 0.5) == at(0.0, 0.5) == 1.0


def test_a_marker_on_another_rank_raises() -> None:
    if SIZE == 1:
        return
    mesh = mesh_of(2)
    field = Field(mesh)
    x = np.random.default_rng(0).random((2, 50))
    with pytest.raises(ValueError, match="on the rank that owns them"):
        field.gather(x)


# Scatter ----------------------------------------------------------------------#


@pytest.mark.parametrize("weighting", [LINEAR, QUADRATIC, CUBIC, splines(3)])
@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("placed", PLACED)
def test_scatter_keeps_the_total(placed: str, periodic: bool, weighting: Any) -> None:
    """In every level, on the level edges, the walls and the seam."""
    for ndim in (1, 2):
        for count in (None, 2):
            mesh = mesh_of(ndim, placed, periodic)
            mesh.allocate_field("q", centering="node", halo=2, num_components=count)
            field = mesh.field("q")
            x, q = markers(ndim)
            own = mine(field, x)
            x, values = x[:, own], np.stack((q, q + 2.0))[: count or 1, own]
            totals = [q.sum(), (q + 2.0).sum()][: count or 1]
            for turn in (1, 2):  # the second on top of the first
                field.scatter(x, values, weighting)
                field.scatter(x, 2.0 * values, weighting)
                field.exchange_halos()
                for c, total in enumerate(totals):
                    found = field.sum(component=c)
                    assert found == pytest.approx(3.0 * turn * total, abs=1e-10)


def test_a_degree_above_one_needs_a_wider_halo() -> None:
    field = Field(mesh_of(2))
    x = np.empty((2, 0))
    for call in (field.gather, lambda x, w: field.scatter(x, np.empty(0), w)):
        with pytest.raises(ValueError, match="halo of at least 2 nodes"):
            call(x, QUADRATIC)
    assert (field + 1.0).sum() > 0  # the refused deposit left nothing open


def test_a_weighting_of_your_own() -> None:
    """Its kernels run patch by patch; the total and the transpose hold."""
    own = Weighting(
        "mine", scatter=dict(LINEAR.scatter), gather=dict(LINEAR.gather), halo=1
    )
    mesh = mesh_of(2, "split")
    x, q = markers(2)
    results = []
    for weighting in (own, LINEAR):
        field = filled(Field(mesh), wave)
        chosen = mine(field, x)
        gathered = field.gather(x[:, chosen], weighting)
        field.scatter(x[:, chosen], q[chosen], weighting)
        field.exchange_halos()
        results.append((gathered, field.storage.values.copy()))
    for a, b in zip(*results, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-13)


def test_a_deposit_is_completed_before_it_is_used() -> None:
    mesh = mesh_of(2, "split")
    x, q = markers(2)

    def deposited() -> Field:
        field = filled(Field(mesh), wave)
        own = mine(field, x)
        field.scatter(x[:, own], q[own])
        return field

    whole = deposited()
    whole.exchange_halos()
    before = whole.storage.values.copy()
    whole.exchange_halos()  # nothing is left to add
    np.testing.assert_array_equal(whole.storage.values, before)
    points = x[:, mine(whole, x)]
    assert deposited().sum() == whole.sum()
    np.testing.assert_array_equal(deposited().gather(points), whole.gather(points))
    np.testing.assert_array_equal(
        deposited().gradient().storage.values, whole.gradient().storage.values
    )
    open_field, other = deposited(), Field(mesh)
    use: Any
    for use in (
        lambda: open_field + 1.0,
        lambda: np.sqrt(open_field),
        lambda: other * open_field,
        lambda: other.dot(open_field),
        lambda: open_field.magnitude(),
        lambda: other.__iadd__(open_field),
        lambda: open_field.__iadd__(1.0),
        lambda: open_field.copy() + 1.0,
    ):
        with pytest.raises(RuntimeError, match="call exchange_halos first"):
            use()
    open_field.fill_halos()
    np.testing.assert_allclose((open_field - whole).max(), 0.0, atol=0)


def test_every_copy_of_a_node_has_the_value_of_its_owner() -> None:
    """After a deposit, against the nodes of `CompositeNodes`."""
    for ndim, placed in product((1, 2, 3), PLACED):
        mesh = mesh_of(ndim, placed)
        nodes = CompositeNodes(mesh)
        field = Field(mesh)
        x, q = markers(ndim, 200)
        own = mine(field, x)
        field.scatter(x[:, own], q[own])
        field.exchange_halos()
        expected = nodes.deposit(x, q)
        np.testing.assert_allclose(
            nodes.from_patches(field.storage), expected, atol=1e-13
        )
        for patch in mesh.patches:
            whole = mesh.gather(patch, field.storage)
            np.testing.assert_allclose(
                whole, expected[nodes.patch_nodes(patch)], atol=1e-13
            )


# Volumes and densities --------------------------------------------------------#


@pytest.mark.parametrize("kind", ["flat", "graded", "mapped"])
@pytest.mark.parametrize("placed", PLACED)
def test_the_volumes_are_those_of_the_composite_nodes(kind: str, placed: str) -> None:
    if kind == "flat":
        meshes = [mesh_of(n, placed, p) for n in (1, 2, 3) for p in (True, False)]
    else:
        options: dict[str, Any] = (
            {"axis_nodes": [np.linspace(0.0, 1.0, 9) ** 1.5, None]}
            if kind == "graded"
            else {
                "map": "annulus",
                "bounds": ((1.0, 2.0), (0.0, 1.0)),
                "periodic": (False, False),
            }
        )
        mesh = AMRHierarchy(base_shape=(8, 8), comm=COMM, **options)
        mesh.add_patch(level=1, box=((4, 12), (4, 12)), ranks=0)
        meshes = [mesh]
    for mesh in meshes:
        nodes = CompositeNodes(mesh)
        volumes = Field(mesh).node_volumes()
        assert volumes.num_components == 1 and not volumes.storage.stale_halos
        np.testing.assert_allclose(
            nodes.from_patches(volumes.storage), nodes.volumes, rtol=1e-13
        )
        assert volumes.sum() == pytest.approx(nodes.volumes.sum(), rel=1e-13)
        volumes *= 0.0  # a copy: the next one is whole again
        assert Field(mesh, 2, np.float32).node_volumes().dtype == np.float32
        assert Field(mesh).node_volumes().sum() == pytest.approx(nodes.volumes.sum())


@pytest.mark.parametrize("geometry", ["cartesian", "cylindrical"])
def test_the_density_of_a_uniform_cloud_is_uniform(geometry: str) -> None:
    """At coarse-fine edges, walls and the axis too, with markers at the Gauss points."""
    bounds = ((0.0, 1.0), (0.0, 2.0))
    mesh = AMRHierarchy(base_shape=(8, 8), bounds=bounds, geometry=geometry, comm=COMM)
    mesh.add_patch(level=1, box=((0, 8), (4, 12)), ranks=0)
    mesh.add_patch(level=1, box=((8, 12), (4, 12)), ranks=SIZE - 1)
    # two points per axis in every cell of level 1 integrate the weights exactly
    points, weights = [], []
    for low, high in bounds:
        h = (high - low) / 16
        centre = low + h * (np.arange(16) + 0.5)
        points.append(np.concatenate([centre + s * h / np.sqrt(12) for s in (-1, 1)]))
        weights.append(np.full(32, h / 2))
    x = np.stack([p.ravel() for p in np.meshgrid(*points, indexing="ij")])
    q = np.outer(*weights).ravel() * (2 * np.pi * x[0] if geometry[1] == "y" else 1.0)
    density = Field(mesh)
    own = mine(density, x)
    density.deposit_density(x[:, own], 3.0 * q[own])
    assert (density.min(), density.max()) == pytest.approx((3.0, 3.0), abs=1e-12)
    assert np.isfinite(xp.to_numpy(density.storage.values)).all()  # the halos too
    total = (density * density.node_volumes()).sum()
    assert total == pytest.approx(3.0 * q.sum(), rel=1e-13)
    assert density.node_volumes().sum() == pytest.approx(q.sum(), rel=1e-13)


# Reductions -------------------------------------------------------------------#


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("placed", PLACED)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_sum_of_ones_is_the_number_of_nodes(
    ndim: int, placed: str, periodic: bool
) -> None:
    mesh = mesh_of(ndim, placed, periodic)
    distinct = set()
    for patch in mesh.patches:
        x = list(np.meshgrid(*patch.node_coordinates(mesh), indexing="ij"))
        if periodic:
            x[0] = x[0] % 1.0
        distinct |= set(zip(*(a.ravel().tolist() for a in x), strict=True))
    ones = Field(mesh)
    ones.set_field_data(1.0)
    assert ones.sum() == len(distinct) == CompositeNodes(mesh).num_nodes
    assert ones.mean() == ones.min() == ones.max() == 1.0


@pytest.mark.parametrize("placed", PLACED)
def test_the_reductions_take_the_finest_values(placed: str) -> None:
    """Patches that disagree on a node: the owner of `CompositeNodes.from_patches` counts."""
    mesh = mesh_of(2, placed)
    field = Field(mesh, 3)
    for number, patch in enumerate(mesh.patches):
        values = np.random.default_rng(number).normal(size=(*patch.node_shape, 3))
        if patch.is_local:
            array = field.on_patch(patch)
            array.local[...] = values[array.layout.global_slices()]
    field.storage.values[..., 1] -= 10.0
    values = CompositeNodes(mesh).from_patches(field.storage)
    for name in ("sum", "mean", "min", "max"):
        reduce, exact = getattr(field, name), getattr(values, name)
        assert reduce() == pytest.approx(exact(), rel=1e-13)
        assert np.ndim(reduce()) == 0
        assert reduce(component=1) == pytest.approx(exact(axis=0)[1], rel=1e-13)
        for axes in ((0, 1), (1, 0)):
            np.testing.assert_allclose(reduce(axis=axes), exact(axis=0), rtol=1e-12)
        with pytest.raises(NotImplementedError, match="form no array"):
            reduce(axis=0)
        with pytest.raises(IndexError, match="component 3"):
            reduce(component=3)


def test_reductions_of_other_types() -> None:
    mesh = mesh_of(2, "idle")
    nodes = CompositeNodes(mesh).num_nodes
    ones = Field(mesh) + 1.0
    count = (ones > 0.5).sum()
    assert count == nodes and np.issubdtype(type(count), np.integer)
    assert (ones > 0.5).min() and not (ones > 1.5).max()
    whole = Field(mesh, dtype=np.int64)
    whole.set_field_data(-7)
    assert (whole.min(), whole.max(), whole.mean()) == (-7, -7, -7.0)
    single = Field(mesh, dtype=np.float32)
    single.set_field_data(1.5)
    assert single.sum().dtype == np.float32 and single.max() == 1.5


def test_the_uniform_grid_takes_the_same_axes() -> None:
    field = Field(UniformMesh(2, (0.0, 0.0), (1.0, 1.0), 9), 3)
    field.set_field_data(1.0)
    np.testing.assert_array_equal(field.sum(axis=(0, 1)), [81.0, 81.0, 81.0])
    with pytest.raises(IndexError, match="component 3"):
        field.sum(component=3)


# Gradient ---------------------------------------------------------------------#


@pytest.mark.parametrize("placed", PLACED)
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_gradient_of_a_quadratic_is_exact(ndim: int, placed: str) -> None:
    """Off the walls, on the coarse-fine edges too; at a wall it is one-sided."""
    mesh = mesh_of(ndim, placed, periodic=False)

    def function(*x: Any) -> Any:
        return 1.0 + sum((k + 1.0) * a * a - a for k, a in enumerate(x)) + x[0] * x[-1]

    def slope(axis: int, *x: Any) -> Any:
        mixed = (axis == 0) * x[-1] + (axis == ndim - 1) * x[0]
        return 2.0 * (axis + 1) * x[axis] - 1.0 + mixed

    found = filled(Field(mesh), function).gradient()
    assert found.num_components == ndim
    exact = filled(
        Field(mesh, ndim), *(lambda *x, a=a: slope(a, *x) for a in range(ndim))
    )
    off = filled(
        Field(mesh),
        lambda *x: np.prod([(a > 1e-9) & (a < 1 - 1e-9) for a in x], axis=0),
    )
    error = abs(found - exact)
    assert (error * off).max() < 1e-10
    # one-sided at a wall: h/2 times the second derivative
    assert error.max() == pytest.approx(0.5 * 0.125 * 2.0 * max(ndim, 2), rel=1e-10)


def _gradient_errors(cells: int, placed: str = "balanced") -> tuple[float, float]:
    """The largest errors for ``sin(kx) sin(ky)``: inside patches, at coarse-fine edges."""
    mesh = AMRHierarchy(
        base_shape=(cells, cells), periodic=(True, True), placement=placed, comm=COMM
    )
    half, quarter = cells // 2, cells // 4
    # level 1 on [1/4, 3/4]^2 in two patches, level 2 on [3/8, 5/8]^2
    mesh.add_patch(level=1, box=((half, cells), (half, 3 * half)), ranks=0)
    mesh.add_patch(level=1, box=((cells, 3 * half), (half, 3 * half)), ranks=SIZE - 1)
    middle = (6 * quarter, 10 * quarter)
    mesh.add_patch(level=2, box=(middle, middle), ranks=0)
    k = 2 * np.pi

    def on_edge(x: Any, y: Any) -> Any:
        found = np.zeros(x.shape, dtype=bool)
        for low, high in ((0.25, 0.75), (0.375, 0.625)):
            within = [(a > low - 1e-9) & (a < high + 1e-9) for a in (x, y)]
            ends = [(abs(a - low) < 1e-9) | (abs(a - high) < 1e-9) for a in (x, y)]
            found |= within[0] & within[1] & (ends[0] | ends[1])
        return found

    phi = filled(Field(mesh), lambda x, y: np.sin(k * x) * np.sin(k * y))
    exact = filled(
        Field(mesh, 2),
        lambda x, y: k * np.cos(k * x) * np.sin(k * y),
        lambda x, y: k * np.sin(k * x) * np.cos(k * y),
    )
    error = abs(phi.gradient() - exact)
    edge = filled(Field(mesh), on_edge)
    return float((error * (1.0 - edge)).max()), float((error * edge).max())


def test_the_order_of_the_gradient() -> None:
    """Second order inside patches; at the coarse-fine edges at least 0.9."""
    errors = np.array([_gradient_errors(cells) for cells in (16, 32, 64)])
    orders = np.log2(errors[:-1] / errors[1:])
    print("errors", errors.tolist(), "orders", orders.tolist())
    assert (orders[:, 0] >= 1.9).all(), orders
    assert (orders[:, 1] >= 0.9).all(), orders


@pytest.mark.parametrize("placed", PLACED)
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_results_do_not_depend_on_the_ranks(ndim: int, placed: str) -> None:
    mesh = mesh_of(ndim, placed)
    field, whole = (filled(Field(m), wave) for m in (mesh, serial(mesh)))
    assert_same_nodes(field.gradient(), whole.gradient())
    assert_same_nodes(field.node_volumes(), whole.node_volumes(), tol=1e-16)
    for name in ("sum", "mean", "min", "max"):
        mine, theirs = getattr(field, name)(), getattr(whole, name)()
        assert mine == pytest.approx(theirs, rel=1e-13)
    copies = node_copies(field.storage)
    assert copies.num_nodes == node_copies(whole.storage).num_nodes
    at = {"x": [0.1, 0.4, 0.99], "y": np.linspace(0, 1, 5)}
    np.testing.assert_allclose(field.evaluate(**at), whole.evaluate(**at), atol=1e-14)


def test_the_gradient_on_one_level_is_that_of_the_uniform_grid() -> None:
    def function(x: Any, y: Any) -> Any:
        return np.sin(2 * np.pi * x) * np.exp(y)

    mesh = AMRHierarchy(
        base_shape=(12, 10), bounds=((0.0, 1.0), (0.0, 2.0)), periodic=(True, False),
        placement="all", comm=COMM,
    )  # fmt: skip
    found = filled(Field(mesh), function).gradient()
    grid = UniformMesh(2, (0.0, 0.0), (1.0, 2.0), (12, 11), periodic=(True, False))
    field = Field(grid)
    field.set_field_data(function(*np.meshgrid(*grid.get_grid_points(), indexing="ij")))
    expected = field.gradient().to_numpy()
    np.testing.assert_allclose(
        mesh.gather(mesh.patches[0], found.storage)[:-1], expected, atol=1e-12
    )
    for name in ("sum", "mean", "min", "max"):
        value = getattr(filled(Field(mesh), function), name)()
        assert value == pytest.approx(getattr(field, name)(), abs=1e-12)
    np.testing.assert_allclose(
        filled(Field(mesh), function).evaluate(), field.evaluate(), atol=1e-13
    )


def test_the_gradient_on_a_graded_axis_and_around_a_gap() -> None:
    """Second-order differences of unequal cells, and one-sided ones where no patch is."""
    nodes = np.linspace(0.0, 1.0, 9) ** 1.4
    mesh = AMRHierarchy(base_shape=(8, 8), axis_nodes=[nodes, None], comm=COMM)
    mesh.add_patch(level=1, box=((4, 8), (4, 12)), ranks=0)
    found = filled(Field(mesh), lambda x, y: x * x + y).gradient()
    error = abs(found - filled(Field(mesh, 2), lambda x, y: 2 * x, lambda x, y: 1.0))
    # the halo is interpolated in the logical coordinate: exact away from its edges
    inside = filled(
        Field(mesh),
        lambda x, y: (x > 1e-9) & (x < 1 - 1e-9) & (abs(x - nodes[2]) > 1e-9)
        & (abs(x - nodes[4]) > 1e-9) & (abs(y - 0.25) > 1e-9) & (abs(y - 0.75) > 1e-9),
    )  # fmt: skip
    assert (error * inside).max() < 1e-12
    assert error.max() < 0.3

    boxes = [((0, 4), (0, 4)), ((4, 8), (0, 4)), ((0, 4), (4, 8))]  # an L
    corner = AMRHierarchy(
        base_shape=(8, 8), base_boxes=boxes, base_ranks=[i % SIZE for i in range(3)],
        placement="balanced", comm=COMM,
    )  # fmt: skip
    found = filled(Field(corner), lambda x, y: 3.0 * x - y).gradient()
    np.testing.assert_allclose(found.min(axis=(0, 1)), [3.0, -1.0], atol=1e-13)
    np.testing.assert_allclose(found.max(axis=(0, 1)), [3.0, -1.0], atol=1e-13)
    assert np.isnan(found.evaluate(x=0.8, y=0.8)).all()


def test_the_types_that_the_gradient_takes() -> None:
    mesh = mesh_of(2)
    single = Field(mesh, dtype=np.float32)
    single.set_field_data(1.0)
    assert single.gradient().dtype == np.float32 and single.gradient().max() == 0.0
    assert Field(mesh, dtype=np.int64).gradient().dtype == np.float64
    with pytest.raises(ValueError, match="scalar field"):
        Field(mesh, 2).gradient()
    with pytest.raises(NotImplementedError, match="real fields"):
        Field(mesh, dtype=complex).gradient()
    mesh.allocate_field("bare", centering="node", halo=0)
    with pytest.raises(ValueError, match="at least one node"):
        mesh.field("bare").gradient()
    mapped = AMRHierarchy(
        base_shape=(8, 8),
        map="annulus",
        bounds=((1.0, 2.0), (0.0, 1.0)),
        periodic=(False, False),
        comm=COMM,
    )
    for call in (Field(mapped).gradient, Field(mapped).evaluate):
        with pytest.raises(NotImplementedError, match="mapped"):
            call()


def test_the_gradient_leaves_the_field_as_it_was() -> None:
    field = 2.0 * filled(Field(mesh_of(2, "split")), wave)
    before = field.storage.values.copy()
    field.gradient()
    np.testing.assert_array_equal(field.storage.values, before)
    assert field.storage.stale_halos


# r–z, smoothing, changes of the mesh ------------------------------------------#


def test_an_rz_hierarchy() -> None:
    mesh = AMRHierarchy(
        base_shape=(8, 8), bounds=((0.0, 1.0), (0.0, 2.0)), geometry="cylindrical",
        comm=COMM,
    )  # fmt: skip
    mesh.add_patch(level=1, box=((0, 8), (4, 12)), ranks=0)
    field = filled(Field(mesh), lambda r, z: 3.0 * r - 2.0 * z)
    gradient = field.gradient()
    np.testing.assert_allclose(gradient.max(axis=(0, 1)), [3.0, -2.0], atol=1e-12)
    np.testing.assert_allclose(gradient.min(axis=(0, 1)), [3.0, -2.0], atol=1e-12)
    ones = Field(mesh) + 1.0  # without the weights of the rings
    assert ones.sum() == CompositeNodes(mesh).num_nodes and ones.mean() == 1.0
    line = field.evaluate(r=0.5)
    assert line.dims == ("z",) and float(line.r) == 0.5
    np.testing.assert_allclose(line, 1.5 - 2.0 * line.z, atol=1e-13)
    with pytest.raises(ValueError, match="'x' is not an axis"):
        field.evaluate(x=0.5)


def test_smoothing_is_not_implemented() -> None:
    field = Field(mesh_of(2))
    for call in (field.smooth, field.smooth_binomial, field.smooth_gaussian):
        with pytest.raises(NotImplementedError, match="UniformMesh"):
            call()


def test_after_add_patch_and_regrid_the_nodes_are_counted_again() -> None:
    mesh = mesh_of(2)
    field = Field(mesh, name="E")
    field.set_field_data(1.0)
    before = field.sum()
    field.gradient(), field.node_volumes()
    mesh.add_patch(level=1, box=((0, 4), (12, 16)), ranks=0)
    field.set_field_data(1.0)
    assert field.sum() == CompositeNodes(mesh).num_nodes > before
    assert field.gradient().max() == 0.0
    assert field.node_volumes().sum() == pytest.approx(1.0, rel=1e-13)
    new = mesh.regrid(tags_of(mesh)).field("E")
    assert new.sum() == CompositeNodes(new.mesh).num_nodes
    x = markers(2)[0]
    np.testing.assert_allclose(new.gather(x[:, mine(new, x)]), 1.0, atol=1e-13)


def test_a_replicated_field_has_no_owners() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8), comm=COMM)
    mesh.allocate_field("u", centering="node", split=None)
    field = mesh.field("u") + 1.0
    if SIZE == 1:
        assert field.sum() == 81.0
        return
    with pytest.raises(ValueError, match="split=0"):
        field.sum()


# Evaluation and files ---------------------------------------------------------#


def test_evaluate_gives_labelled_values() -> None:
    import xarray as xr

    mesh = mesh_of(2, "split", periodic=False)
    field = filled(Field(mesh, 2), lambda x, y: x + 2.0 * y, lambda x, y: 3.0 - x)
    whole = field.evaluate(name="u", units="V")
    assert whole.dims == ("x", "y", "component") and whole.shape == (33, 33, 2)
    assert whole.name == "u" and whole.attrs == {"units": "V"}
    np.testing.assert_allclose(whole[..., 0], whole.x + 2.0 * whole.y, atol=1e-13)
    line = field.evaluate(x=0.3, y=[0.0, 0.4, 1.0], component=1)
    assert line.dims == ("y",) and int(line.component) == 1
    np.testing.assert_allclose(line, 2.7, atol=1e-13)
    points = {
        a: xr.DataArray(v, dims="points")
        for a, v in (("x", [0.1, 0.9]), ("y", [0.2, 0.5]))
    }
    scattered = field.evaluate(**points, component=0)
    assert scattered.dims == ("points",)
    np.testing.assert_allclose(scattered, [0.5, 1.9], atol=1e-13)
    np.testing.assert_allclose(scattered.x, [0.1, 0.9])
    with pytest.raises(ValueError, match="must lie in the domain"):
        field.evaluate(x=1.2)
    with pytest.raises(IndexError, match="out of range"):
        field.evaluate(component=2)
    assert field.evaluate(x=0.5, y=0.5, component=0).ndim == 0


def test_evaluate_in_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    from patchwork.fields import evaluate

    field = filled(Field(mesh_of(2)), wave)
    whole = field.evaluate()
    assert whole.shape == (32, 33)  # the seam of the periodic axis once
    monkeypatch.setattr(evaluate, "CHUNK", 100)
    np.testing.assert_array_equal(field.evaluate(), whole)


def test_plot() -> None:
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("plasma_plots")
    field = filled(Field(mesh_of(2)), wave)
    for options in ({}, {"y": 0.5}):
        assert field.plot(**options) is not None
    with pytest.raises(ValueError, match="choose one"):
        Field(field.mesh, 2).plot()
    deep = filled(Field(mesh_of(3)), wave)
    assert deep.plot() is not None  # the midplane
    plt.close("all")


@pytest.mark.parametrize("placed", PLACED)
@pytest.mark.parametrize("name", ["E", None])
def test_export_and_load(tmp_path_factory: Any, placed: str, name: str | None) -> None:
    pytest.importorskip("h5py")
    folder = COMM.bcast(
        str(tmp_path_factory.mktemp("field")) if COMM.Get_rank() == 0 else None
    )
    path = os.path.join(folder, "field.h5")
    mesh = mesh_of(2, placed)
    mesh.allocate_field("other", centering="cell")
    field = filled(Field(mesh, 2, name=name), wave, lambda x, y: y)
    field.export(path)
    loaded = Field.load(path, comm=COMM)
    assert loaded.name == (name or "field") and loaded.num_components == 2
    assert loaded.mesh.field_names == (loaded.name,)
    assert [p.box for p in loaded.mesh.patches] == [p.box for p in mesh.patches]
    alone = Field.load(path, comm=MPI.COMM_SELF)
    assert_same_nodes(field, alone, tol=0.0)
    assert loaded.sum() == pytest.approx(field.sum(), rel=1e-14)
    x = markers(2)[0]
    x = x[:, mine(loaded, x)]
    np.testing.assert_allclose(loaded.gather(x), alone.gather(x), atol=1e-14)
    np.testing.assert_allclose(alone.gather(x)[1], x[1], atol=1e-13)  # y, as written
    with pytest.raises(ValueError, match="neither num_ghost_points"):
        Field.load(path, comm=COMM, num_ghost_points=1)
    single = filled(Field(mesh), wave)  # one component is a scalar field again
    single.export(path)
    assert Field.load(path, comm=COMM).num_components == 1
    Field(mesh, name="second")
    mesh.save(path)
    with pytest.raises(ValueError, match="not one"):
        Field.load(path, comm=COMM)


# Ratios that differ between the axes and the levels -----------------------------#


@pytest.mark.parametrize("periodic", [False, True])
@every_case
def test_every_ratio(shape: Any, ratio: Any, periodic: bool) -> None:
    """Nodes, volumes, reductions, gradient and gather, on the ranks and on one."""
    ndim = len(shape)
    mesh = refined(shape, ratio, periodic=(periodic, *[False] * (ndim - 1)), comm=COMM)
    assert mesh.max_level == 2
    distinct = set()
    for patch in mesh.patches:
        x = [
            a.ravel() for a in np.meshgrid(*patch.node_coordinates(mesh), indexing="ij")
        ]
        if periodic:
            x[0] = np.where(x[0] > 1.0 - 1e-9, 0.0, x[0])
        distinct |= set(zip(*(a.round(9).tolist() for a in x), strict=True))
    ones = Field(mesh)
    ones.set_field_data(1.0)
    assert ones.sum() == len(distinct)
    # the trapezoidal rule on the leaf cells is exact for x[-1], which has no seam
    last = filled(Field(mesh), lambda *x: x[-1])
    volumes = ones.node_volumes()
    assert volumes.sum() == pytest.approx(1.0, rel=1e-13)
    if ndim > 1 or not periodic:
        assert (last * volumes).sum() == pytest.approx(0.5, rel=1e-13)
        slope = last.gradient()
        for axis in range(ndim):
            for value in (slope.min(component=axis), slope.max(component=axis)):
                assert value == pytest.approx(float(axis == ndim - 1), abs=1e-11)
        x, _ = markers(ndim)
        here = mine(last, x)
        inside = x[-1, here] % 1.0 if periodic and ndim == 1 else x[-1, here]
        np.testing.assert_allclose(last.gather(x[:, here])[0], inside, atol=1e-13)
    field, whole = (filled(Field(m), wave) for m in (mesh, serial(mesh)))
    assert_same_nodes(field.gradient(), whole.gradient(), tol=1e-11)
    assert_same_nodes(field.node_volumes(), whole.node_volumes(), tol=1e-16)
    assert field.sum() == pytest.approx(whole.sum(), rel=1e-12)
