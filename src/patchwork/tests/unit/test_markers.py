"""Markers on patches: who owns a marker, moving markers, the deposit of their charge.

Runs serially and under ``mpirun -n N python -m pytest`` (see ``test_mpi.py``). Every rank
makes the same global markers and keeps its share, so the checks compare with what one
rank computes for all of them (:meth:`CompositeNodes.deposit`).
"""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, function_tags
from patchwork.spaces.nodes import CompositeNodes

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()

#: Level, box and ranks of the fine patches, on a 16 x 12 base periodic in y.
PATCHES = (
    (1, ((4, 14), (0, 24)), tuple(sorted({0, SIZE - 1}))),  # along the periodic axis
    (1, ((14, 24), (6, 18)), 1 % SIZE),  # touches the one before
    (1, ((0, 4), (8, 16)), SIZE - 1),  # at the lower x wall
    (1, ((26, 32), (18, 24)), 0),  # at the upper x wall and the periodic face
    (2, ((12, 24), (8, 20)), None),  # every rank
    (2, ((24, 32), (16, 24)), (SIZE - 1,)),  # over two level-1 patches
)


def hierarchy(halo: int = 1, placed: bool = True, **field) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(16, 12), periodic=(False, True), comm=WORLD)
    for level, box, ranks in PATCHES:
        mesh.add_patch(level=level, box=box, ranks=ranks if placed else None)
    mesh.allocate_field("q", centering="node", halo=halo, **field)
    return mesh


def markers(count: int = 700) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The same markers on every rank: positions, charges and ids (all in the domain).

    Random ones, and some on the edges: on the nodes of the finest lattice (the edges of
    the patches), on the upper face of the domain and across the periodic seam.
    """
    rng = np.random.default_rng(11)
    x = rng.random(count)
    y = rng.random(count)
    i = rng.integers(0, 65, 120)
    j = rng.integers(0, 49, 120)
    x = np.concatenate([x, i / 64.0, [1.0, 1.0, 0.0, 0.5, 0.5]])
    y = np.concatenate([y, j / 48.0, [0.3, 1.0, 0.0, 1.0 - 1e-12, 1e-12]])
    y = np.concatenate([y, y[:40] + 1.0, y[40:80] - 1.0])  # the same ones, a period off
    x = np.concatenate([x, x[:40], x[40:80]])
    q = rng.normal(size=x.size)
    return x, y, q, np.arange(x.size)


def share(*arrays):
    """This rank's part of arrays that every rank has: every ``SIZE``-th marker."""
    mine = np.arange(arrays[0].size) % SIZE == RANK
    return tuple(array[mine] for array in arrays)


def test_owner_is_a_rank_of_the_patch_and_the_same_on_every_rank() -> None:
    mesh = hierarchy()
    x, y, _, _ = markers()
    x = np.concatenate([x, [-0.2, 1.3, np.nan]])  # outside the domain
    y = np.concatenate([y, [0.5, 0.5, 0.5]])

    ranks = mesh.owner(x, y, "q")

    found = mesh.locate(x, y)
    assert ranks.shape == x.shape
    assert np.array_equal(ranks, WORLD.bcast(ranks, root=0))
    assert np.all(ranks[found < 0] == -1)
    assert np.all(found[ranks < 0] < 0)
    mask = mesh.owner_mask(x, y, "q")
    assert mask.dtype == np.bool_
    assert np.array_equal(mask, (ranks >= 0) & (ranks == RANK))
    patches = mesh.patches
    for number, owner in zip(found, ranks, strict=True):
        if number >= 0:
            assert int(owner) in patches[number].ranks


def test_owner_follows_the_blocks_of_the_field() -> None:
    mesh = hierarchy()
    x, y, _, _ = markers()
    found = mesh.locate(x, y)
    ranks = mesh.owner(x, y, "q")

    # a patch on several ranks is split along its first axis: the owner is the rank
    # whose block holds the first index of the cell's lower node
    for number, patch in enumerate(mesh.patches):
        if len(patch.ranks) < 2:
            continue
        chosen = np.flatnonzero(found == number)
        cell = np.floor(x[chosen] / mesh.spacing(patch.level)[0]).astype(int)
        cell = np.minimum(cell, mesh.level_shape(patch.level)[0] - 1) - patch.box[0][0]
        order = np.argsort(cell, kind="stable")
        assert np.all(np.diff(ranks[chosen][order]) >= 0)  # ranks in order along x


def test_migrate_moves_every_marker_to_its_owner_and_loses_none() -> None:
    mesh = hierarchy()
    x, y, q, ids = markers()
    weights = np.stack([q, 2.0 * q, 3.0 * q], axis=1)

    nx, ny, nq, nweights, nids = mesh.migrate(*share(x, y, q, weights, ids), name="q")

    assert np.all(mesh.owner(nx, ny, "q") == RANK)
    # the arrays travel together
    assert np.array_equal(nx, x[nids]) and np.array_equal(ny, y[nids])
    assert np.array_equal(nq, q[nids]) and np.array_equal(nweights, weights[nids])
    everyone = np.sort(np.concatenate(WORLD.allgather(nids)))
    assert np.array_equal(everyone, ids)  # none lost, none twice
    # the checksum of the charge
    total = WORLD.allreduce(float(nq.sum()), op=MPI.SUM)
    assert total == pytest.approx(float(q.sum()), abs=1e-9)


def test_markers_outside_the_domain_are_an_error_or_dropped() -> None:
    mesh = hierarchy()
    x, y, q, ids = markers(50)
    x = np.concatenate([x, [-0.5, 1.5]])
    y = np.concatenate([y, [0.5, 0.5]])
    ids = np.arange(x.size)

    with pytest.raises(ValueError, match="2 markers are outside"):
        mesh.migrate(*share(x, y, ids), name="q")
    with pytest.raises(ValueError, match="outside must be"):
        mesh.migrate(*share(x, y, ids), name="q", outside="keep")
    nx, ny, nids = mesh.migrate(*share(x, y, ids), name="q", outside="drop")

    everyone = np.sort(np.concatenate(WORLD.allgather(nids)))
    assert np.array_equal(everyone, ids[:-2])


def test_migrate_checks_its_arrays_and_works_with_no_markers() -> None:
    mesh = hierarchy()
    with pytest.raises(ValueError, match="one row per marker"):
        mesh.migrate(np.zeros(3), np.zeros(3), np.zeros(4), name="q")
    with pytest.raises(ValueError, match="one-dimensional"):
        mesh.migrate(np.zeros((2, 2)), np.zeros((2, 2)), name="q")

    nx, ny, nq = mesh.migrate(np.empty(0), np.empty(0), np.empty(0), name="q")

    assert nx.size == ny.size == nq.size == 0


def test_markers_follow_their_patch_to_another_rank_after_a_regrid() -> None:
    mesh = hierarchy()
    x, y, q, ids = markers()
    nx, ny, nq, nids = mesh.migrate(*share(x, y, q, ids), name="q")
    tags = function_tags(
        mesh, lambda a, b: (a > 0.55) & (a < 0.9) & (b > 0.1) & (b < 0.5), levels=1
    )

    # every new patch goes to the last rank
    new = mesh.regrid(tags, placement=lambda level, box: (SIZE - 1,))

    stay = new.owner(nx, ny, "q") == RANK
    mx, my, mq, mids = new.migrate(nx, ny, nq, nids, name="q")
    assert np.all(new.owner(mx, my, "q") == RANK)
    assert np.array_equal(mx, x[mids]) and np.array_equal(mq, q[mids])
    everyone = np.sort(np.concatenate(WORLD.allgather(mids)))
    assert np.array_equal(everyone, ids)
    if SIZE > 1:  # some markers had to move: the markers over the new patches
        moved = WORLD.allreduce(int((~stay).sum()), op=MPI.SUM)
        assert moved > 0


@pytest.mark.parametrize(
    ("halo", "placed"),
    [
        (1, True),
        (2, True),
        (1, False),
    ],  # a halo of 2 does not fit blocks of the small patches
    ids=["placed", "wide halo", "all ranks"],
)
def test_the_deposit_gives_the_charge_of_the_composite_nodes(halo, placed) -> None:
    mesh = hierarchy(halo=halo, placed=placed)
    x, y, q, _ = markers()
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)

    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")
    mesh.deposit(nx, ny, nq, "q")
    mesh.accumulate_halos("q")

    found = nodes.from_patches("q")
    assert np.abs(found - expected).max() < 1e-12
    # the total is kept: summed over every copy of every node, and the halos are empty
    own = sum(float(patch.field("q").local.sum()) for patch in mesh.local_patches)
    assert WORLD.allreduce(own, op=MPI.SUM) == pytest.approx(float(q.sum()), abs=1e-9)
    for patch in mesh.local_patches:
        array = patch.field("q")
        assert array.local_with_halos.sum() == pytest.approx(
            float(array.local.sum()), abs=1e-12
        )


def test_the_charge_ends_on_the_finest_patch_that_holds_a_node() -> None:
    mesh = hierarchy()
    x, y, q, _ = markers()
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")
    mesh.deposit(nx, ny, nq, "q")
    mesh.accumulate_halos("q")

    # the level-2 patch ((12, 24), (8, 20)) is over the level-1 nodes 6..12 by 4..10, in the
    # indices of the level-1 patch ((4, 14), (0, 24)): 2..8 by 4..10. Every one of them is also
    # a node of the fine patch, which owns it
    coarse = next(
        p for p in mesh.patches if p.level == 1 and p.box == ((4, 14), (0, 24))
    )
    values = mesh.gather(coarse, "q")
    assert np.all(values[2:9, 4:11] == 0.0)
    assert np.abs(values).sum() > 0.0  # elsewhere the coarse patch keeps its charge
    # and the fine ones hold the charge of the markers in them
    fine = next(
        p for p in mesh.patches if p.level == 2 and p.box == ((12, 24), (8, 20))
    )
    assert np.abs(mesh.gather(fine, "q")).sum() > 0.0


def test_a_second_deposit_replaces_the_first_unless_asked_to_add() -> None:
    mesh = hierarchy()
    x, y, q, _ = markers()
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)

    mesh.deposit(nx, ny, nq, "q")
    mesh.deposit(nx, ny, nq, "q")  # reset: the same
    mesh.accumulate_halos("q")
    once = nodes.from_patches("q")
    mesh.deposit(nx, ny, nq, "q")
    mesh.deposit(nx, ny, nq, "q", reset=False)  # twice the charge
    mesh.accumulate_halos("q")
    twice = nodes.from_patches("q")

    assert np.abs(once - expected).max() < 1e-12
    assert np.abs(twice - 2.0 * expected).max() < 1e-12


def test_markers_outside_the_domain_deposit_nothing() -> None:
    mesh = hierarchy()
    x, y, q, _ = markers(80)
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)

    # outside the domain: no owner, nothing deposited, no error
    mesh.deposit(
        np.concatenate([nx, [-0.3, 1.4]]),
        np.concatenate([ny, [0.5, 0.5]]),
        np.concatenate([nq, [100.0, 100.0]]),
        "q",
    )
    mesh.accumulate_halos("q")

    assert np.abs(nodes.from_patches("q") - expected).max() < 1e-12


@pytest.mark.parametrize("degree", [2, 3])
def test_spline_markers_outside_the_domain_deposit_nothing_and_gather_zero(
    degree,
) -> None:
    mesh = hierarchy(halo=2)
    x, y, q, _ = markers(80)
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")
    nodes = CompositeNodes(mesh)
    mesh.deposit(nx, ny, nq, "q", splines=degree)
    mesh.accumulate_halos("q")
    inside = nodes.from_patches("q").copy()

    outside_x = np.concatenate([nx, [-0.3, 1.4]])
    outside_y = np.concatenate([ny, [0.5, 0.5]])
    outside_q = np.concatenate([nq, [100.0, -100.0]])
    mesh.deposit(outside_x, outside_y, outside_q, "q", splines=degree)
    mesh.accumulate_halos("q")
    assert np.array_equal(nodes.from_patches("q"), inside)

    for patch in mesh.local_patches:
        patch.field("q").local_with_halos[...] = 1.0
    found = mesh.interpolate(outside_x, outside_y, "q", splines=degree)
    assert np.allclose(found[:-2], 1.0)
    assert np.array_equal(found[-2:], [0.0, 0.0])


def test_spline_deposit_and_gather_do_not_ask_owners_on_one_rank(monkeypatch) -> None:
    if SIZE != 1:
        pytest.skip("another rank owns some markers")
    mesh = hierarchy(halo=2)
    x, y, q, _ = markers(80)
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")

    def fail(*args, **kwargs):
        raise AssertionError("a single rank has only its own owners")

    monkeypatch.setattr(mesh, "_owners", fail)
    for degree in (2, 3):
        mesh.deposit(nx, ny, nq, "q", splines=degree)
        mesh.interpolate(nx, ny, "q", splines=degree)


def test_a_marker_on_the_wrong_rank_is_refused() -> None:
    if SIZE == 1:
        pytest.skip("on one rank every marker is on its owner")
    mesh = hierarchy()
    x, y, q, _ = markers()

    with pytest.raises(ValueError, match="rank that owns them"):
        mesh.deposit(x, y, q, "q")  # every rank has all of them


def test_the_deposit_checks_the_field_and_its_arguments() -> None:
    mesh = hierarchy()
    mesh.allocate_field("cells")
    mesh.allocate_field("bare", centering="node", halo=0)
    x, y, q, _ = markers(20)

    with pytest.raises(KeyError, match="no field"):
        mesh.deposit(x, y, q, "missing")
    with pytest.raises(ValueError, match="node-centered"):
        mesh.deposit(x, y, q, "cells")
    with pytest.raises(ValueError, match="halo of at least one"):
        mesh.deposit(x, y, q, "bare")
    with pytest.raises(ValueError, match="charges"):
        mesh.deposit(x, y, q[:-1], "q")
    with pytest.raises(NotImplementedError, match="node-centered"):
        mesh.accumulate_halos("cells")


def test_a_replicated_field_has_no_owner_of_a_point() -> None:
    if SIZE == 1:
        pytest.skip("a patch on one rank is not replicated")
    mesh = hierarchy(split=None)
    x, y, _, _ = markers(20)

    with pytest.raises(ValueError, match="replicated"):
        mesh.owner(x, y, "q")


def test_the_owners_are_found_again_after_a_patch_is_added() -> None:
    mesh = AMRHierarchy(base_shape=(16, 16), comm=WORLD)
    mesh.allocate_field("q", centering="node")
    x, y = np.array([0.5]), np.array([0.5])
    before = mesh.owner(x, y, "q")

    mesh.add_patch(level=1, box=((8, 24), (8, 24)), ranks=SIZE - 1)
    after = mesh.owner(x, y, "q")

    assert after[0] == SIZE - 1
    assert before[0] in range(SIZE)


@pytest.mark.parametrize(
    ("halo", "placed"),
    [(1, True), (2, True), (1, False)],
    ids=["placed", "wide halo", "all ranks"],
)
def test_interpolation_is_the_composite_interpolant_and_the_deposit_s_transpose(
    halo, placed
) -> None:
    mesh = hierarchy(halo=halo, placed=placed)
    x, y, q, _ = markers()
    nodes = CompositeNodes(mesh)
    values = np.random.default_rng(5).normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")

    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")
    found = mesh.interpolate(nx, ny, "q")
    old = mesh.interpolate(nx, ny, "q", times={})
    np.testing.assert_allclose(found, old, rtol=1e-14, atol=1e-14)

    expected = nodes.evaluation(np.array([nx, ny])) @ values
    assert found.shape == nx.shape
    assert np.abs(found - expected).max() < 1e-12
    # the transpose of the deposit: the work of the markers' charges in the field
    work = WORLD.allreduce(float(nq @ found), op=MPI.SUM)
    assert work == pytest.approx(float(nodes.deposit(np.array([x, y]), q) @ values))


def test_every_marker_reads_the_field_of_its_own_patch() -> None:
    mesh = hierarchy()
    # a field that jumps at every patch edge: each patch holds its own number
    for number, patch in enumerate(mesh.patches):
        if patch.is_local:
            patch.field("q").local_with_halos[...] = float(number)
    x, y, _, _ = markers()
    nx, ny = mesh.migrate(*share(x, y), name="q")

    found = mesh.interpolate(nx, ny, "q")

    # the weights sum to one up to round-off
    assert np.abs(found - mesh.locate(nx, ny)).max() < 1e-12


@pytest.mark.parametrize("degree", [2, 3])
def test_spline_deposits_keep_the_charge_and_interpolation_is_their_transpose(
    degree,
) -> None:
    """Degree 2 and 3: nothing lost at patch edges, walls and seams; the work is kept."""
    mesh = hierarchy(halo=2)
    mesh.allocate_field("rho", centering="node", halo=2)
    x, y, q, _ = markers()
    nodes = CompositeNodes(mesh)
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="rho")
    mesh.deposit(nx, ny, nq, "rho", splines=degree)
    mesh.accumulate_halos("rho")

    charge = nodes.from_patches("rho")
    assert charge.sum() == pytest.approx(float(q.sum()), abs=1e-9)
    for patch in mesh.local_patches:  # the halos are empty after the accumulation
        array = patch.field("rho")
        assert array.local_with_halos.sum() == pytest.approx(
            float(array.local.sum()), abs=1e-12
        )
    # a wider stencil than the cloud-in-cell one
    linear = nodes.deposit(np.array([x, y]), q)
    assert np.abs(charge - linear).max() > 1e-3

    values = np.random.default_rng(6).normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    found = mesh.interpolate(nx, ny, "q", splines=degree)
    work = WORLD.allreduce(float(nq @ found), op=MPI.SUM)
    assert work == pytest.approx(float(charge @ values), rel=1e-12, abs=1e-10)


@pytest.mark.parametrize("degree", [2, 3])
def test_spline_patches_kernel_matches_the_block_kernel(degree, monkeypatch) -> None:
    if SIZE != 1:
        pytest.skip("the block kernel comparison is on one rank")
    mesh = hierarchy(halo=2)
    x, y, q, _ = markers(80)
    mesh.deposit(x, y, q, "q", splines=degree)
    fast = [np.array(p.field("q").local_with_halos) for p in mesh.local_patches]

    spline_tables = mesh._spline_tables
    monkeypatch.setattr(mesh, "_spline_tables", lambda name: None)
    mesh.deposit(x, y, q, "q", splines=degree)
    for got, expected in zip(fast, mesh.local_patches, strict=True):
        np.testing.assert_allclose(
            got, expected.field("q").local_with_halos, rtol=1e-13, atol=1e-13
        )

    rng = np.random.default_rng(12)
    for patch in mesh.local_patches:
        patch.field("q").local_with_halos[...] = rng.normal(
            size=patch.field("q").local_with_halos.shape
        )
    mesh.exchange_halos("q")
    old = mesh.interpolate(x, y, "q", splines=degree)
    monkeypatch.setattr(mesh, "_spline_tables", spline_tables)
    fast_gather = mesh.interpolate(x, y, "q", splines=degree)
    np.testing.assert_allclose(fast_gather, old, rtol=1e-13, atol=1e-13)


def test_a_constant_field_is_interpolated_exactly_with_every_degree() -> None:
    mesh = hierarchy(halo=2)
    for patch in mesh.local_patches:
        patch.field("q").local_with_halos[...] = 2.5
    x, y, _, _ = markers()
    nx, ny = mesh.migrate(*share(x, y), name="q")
    for degree in (1, 2, 3):
        found = mesh.interpolate(nx, ny, "q", splines=degree)
        assert np.abs(found - 2.5).max() < 1e-12


def test_spline_degrees_check_the_halo() -> None:
    mesh = hierarchy()  # a halo of one node
    x, y, q, _ = markers(20)
    nx, ny, nq = mesh.migrate(*share(x, y, q), name="q")

    with pytest.raises(ValueError, match="degree 2 needs a halo of at least 2 nodes"):
        mesh.deposit(nx, ny, nq, "q", splines=2)
    with pytest.raises(ValueError, match="degree 3 needs a halo of at least 2 nodes"):
        mesh.interpolate(nx, ny, "q", splines=3)
    with pytest.raises(ValueError, match="no built-in splines of degree 7"):
        mesh.deposit(nx, ny, nq, "q", splines=7)


def test_interpolation_outside_the_domain_is_zero_and_checks_its_field() -> None:
    mesh = hierarchy()
    mesh.allocate_field("cells")
    for patch in mesh.local_patches:
        patch.field("q").local_with_halos[...] = 1.0
    x, y, _, _ = markers(40)
    nx, ny = mesh.migrate(*share(x, y), name="q")

    found = mesh.interpolate(
        np.concatenate([nx, [-0.3, 1.4]]), np.concatenate([ny, [0.5, 0.5]]), "q"
    )

    assert np.allclose(found[:-2], 1.0) and np.array_equal(found[-2:], [0.0, 0.0])
    with pytest.raises(ValueError, match="node-centered"):
        mesh.interpolate(nx, ny, "cells")
    if SIZE > 1:
        with pytest.raises(ValueError, match="rank that owns them"):
            mesh.interpolate(x, y, "q")  # every rank has all of them


def test_points_beyond_a_periodic_face_are_wrapped_into_the_domain() -> None:
    mesh = hierarchy()
    inside = np.array([[0.2, 0.7], [0.0, 0.5]])
    assert mesh.wrapped(inside) is inside  # nothing to wrap: no copy
    points = np.array([[0.2, 0.7, 1.5], [1.25, -0.25, 1.0]])
    wrapped = mesh.wrapped(points)
    np.testing.assert_allclose(wrapped, [[0.2, 0.7, 1.5], [0.25, 0.75, 0.0]])
    assert points[1, 0] == 1.25  # a copy
    mesh.wrap(points)  # in place; x is not periodic and stays
    np.testing.assert_array_equal(points, wrapped)
    np.testing.assert_array_equal(mesh.locate(*wrapped), mesh.locate(*points))


def test_the_node_grid_of_a_patch_holds_its_nodes() -> None:
    mesh = hierarchy()
    for patch in mesh.patches:
        grid = mesh.node_grid(patch)
        dx, dy = mesh.spacing(patch.level)
        (i0, _), (j0, _) = patch.box
        np.testing.assert_allclose(grid.bounds.lower_bound, (i0 * dx, j0 * dy))
        np.testing.assert_allclose(grid.grid_spacing, (dx, dy))
        assert tuple(grid.num_gridpoints) == patch.node_shape
        assert grid.periodic == (False, False)
        assert grid.geometry == (i0 * dx, j0 * dy, dx, dy, *patch.node_shape, 0, 0)


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("periodic", [(False, False), (True, False)])
def test_one_pass_deposit_and_gather_equal_the_kernels_patch_by_patch(
    periodic, degree
) -> None:
    from patchwork import splines

    mesh = AMRHierarchy(base_shape=(8, 8), periodic=periodic)
    mesh.add_patch(1, ((4, 12), (4, 12)), ranks=0)
    mesh.add_patch(2, ((10, 18), (8, 16)), ranks=0)
    mesh.allocate_field("q", centering="node", halo=2)
    rng = np.random.default_rng(WORLD.Get_rank())
    x, y = rng.uniform(0, 1, (2, 2000))
    charge = rng.uniform(0.5, 1.5, x.size)
    x, y, charge = mesh.migrate(x, y, charge, name="q")
    mesh.deposit(x, y, charge, "q", splines=degree)
    gathered = mesh.interpolate(x, y, "q", splines=degree)
    # the same with patchwork's compiled kernels, one patch at a time
    linear = splines(degree)
    flat, _ = mesh._points((x, y))
    found, _, wrapped = mesh._cells(flat)
    expected_gather = np.zeros(x.size)
    for patch in mesh.local_patches:
        storage, grid = mesh._patch_block(patch, "q", degree)
        reference = np.zeros_like(np.asarray(storage))
        number = mesh.patches.index(patch)
        chosen = np.flatnonzero(found == number)
        positions = np.array([w[chosen] for w in wrapped])
        linear.nodes.scatter_block(
            positions, charge[chosen], reference[..., None], grid
        )
        np.testing.assert_allclose(storage, reference, rtol=1e-12, atol=1e-12)
        result = np.zeros((1, chosen.size))
        linear.nodes.gather_block(
            positions, np.asarray(storage)[..., None], result, grid
        )
        expected_gather[chosen] = result[0]
    np.testing.assert_allclose(gathered, expected_gather, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_a_rank_without_markers_deposits_and_gathers_nothing(degree) -> None:
    mesh = AMRHierarchy(base_shape=(8, 8))
    mesh.allocate_field("q", centering="node", halo=2)
    empty = np.zeros(0)
    mesh.deposit(empty, empty, empty, "q", splines=degree)
    assert mesh.interpolate(empty, empty, "q", splines=degree).size == 0
    assert all(not np.any(p.field("q").local) for p in mesh.local_patches)


def _cell_key_reference(mesh: AMRHierarchy, x: np.ndarray, y: np.ndarray):
    """The patch-and-cell key from locate and the finest lattice cell."""
    found, _, wrapped = mesh._cells((x, y))
    finest = mesh.level_shape(mesh.max_level)
    spacing = mesh.spacing(mesh.max_level)
    cells = [int(finest[axis]) if axis < mesh.ndim else 1 for axis in range(3)]
    fine = [np.zeros(found.shape, dtype=np.int64) for _ in range(3)]
    inside = found >= 0
    for axis in range(mesh.ndim):
        values = wrapped[axis][inside]
        index = ((values - mesh.bounds[axis][0]) / spacing[axis]).astype(np.int64)
        fine[axis][inside] = np.minimum(index, cells[axis] - 1)
    key = np.full(found.shape, -1, dtype=np.int64)
    key[inside] = (
        (found[inside] * cells[0] + fine[0][inside]) * cells[1] + fine[1][inside]
    ) * cells[2] + fine[2][inside]
    return key


@pytest.mark.parametrize("empty", [False, True])
def test_cell_key_matches_locate_on_every_rank_including_shared_patches(
    empty: bool,
) -> None:
    mesh = hierarchy()
    x, y, _, ids = markers()
    global_keys = mesh.cell_key(x, y)
    assert np.array_equal(global_keys, _cell_key_reference(mesh, x, y))
    if empty:  # more ranks than markers: only rank 0 holds one marker
        keep = ids == 0 if RANK == 0 else np.zeros(ids.size, dtype=bool)
        mine = tuple(a[keep] for a in (x, y, ids))
    else:
        mine = share(x, y, ids)
    mx, my, mids = mine
    keys = mesh.cell_key(mx, my)
    expected = _cell_key_reference(mesh, mx, my)
    assert keys.shape == mx.shape
    assert np.array_equal(keys, expected)
    assert np.array_equal(
        np.argsort(keys, kind="stable"), np.argsort(expected, kind="stable")
    )
    if empty:
        assert keys.size == (1 if RANK == 0 else 0)
    everyone = np.concatenate(WORLD.allgather(keys))
    everyone_ids = np.concatenate(WORLD.allgather(mids))
    order = np.argsort(everyone_ids)
    wanted = np.sort(ids[ids == 0] if empty else ids)
    assert np.array_equal(everyone_ids[order], wanted)
    assert np.array_equal(everyone[order], global_keys[everyone_ids[order]])
