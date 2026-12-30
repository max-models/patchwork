"""Multi-rank halo and restriction checks: fast paths, caches, traffic and empty ranks."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh import halos


def tiles(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    edges = [*range(lo, hi, size), hi]
    pieces = list(itertools.pairwise(edges))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def _fill_halo_field(mesh: AMRHierarchy, centering: str) -> None:
    mesh.allocate_field("u", halo=1, centering=centering)
    for patch in mesh.local_patches:
        local = patch.field("u").local
        shape = local.shape
        axes = [np.arange(shape[k]) + patch.box[k][0] for k in range(len(shape))]
        grids = np.meshgrid(*axes, indexing="ij")
        value = np.zeros(shape)
        for axis, grid in enumerate(grids):
            value = value + (0.37 + 0.19 * axis) * grid
            value = value + 0.013 * grid * grid + 0.007 * grid * (axis + 1)
        local[...] = value + patch.level * 1.5


def _mpi_fair_halo_mesh(
    *, centering: str = "cell", ndim: int = 3, allocate: bool = True, idle: int = 0
) -> AMRHierarchy:
    """A level-1 hierarchy with a nonlinear field; the last ``idle`` ranks hold nothing.

    At least one rank holds patches. Without ``idle`` the patches are spread over
    all ranks, which still leaves some empty when there are fewer patches than ranks.
    """
    n, tile = 16, 4
    shape = (n,) * ndim
    holders = max(MPI.COMM_WORLD.Get_size() - idle, 1)
    placement = "balanced"
    if idle:

        def placement(level, box):
            return (sum(lo // tile for lo, _ in box) % holders,)

    mesh = AMRHierarchy(
        base_shape=shape,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=tiles(0, n, 8, ndim),
        placement=placement,
        comm=MPI.COMM_WORLD,
    )
    for index, box in enumerate(tiles(4, 12, tile, ndim)):
        mesh.add_patch(level=1, box=box, ranks=index % holders)
    if allocate:
        _fill_halo_field(mesh, centering)
    return mesh


class _UnavailableKernel:
    """A kernel proxy that reports no compiled implementation."""

    def selected(self) -> str:
        return "python"


def _halo_values(mesh: AMRHierarchy) -> list[np.ndarray]:
    return [
        np.asarray(patch.field("u").local_with_halos).copy()
        for patch in mesh.local_patches
    ]


@pytest.mark.parametrize("idle", [0, 1])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("centering", ["cell", "node"])
def test_the_mpi_fast_kernels_match_the_general_rows_and_cache_plans(
    centering, ndim, idle, monkeypatch
):
    """Fast structured/packed/grouped paths agree with the general rows; plans build once."""
    schedule_builds: list[str] = []
    halo_init = halos.HaloExchange.__init__
    restrict_init = halos.Restriction.__init__

    def counted_halo_init(self, *args, **kwargs):
        schedule_builds.append("halo")
        halo_init(self, *args, **kwargs)

    def counted_restrict_init(self, *args, **kwargs):
        schedule_builds.append("restrict")
        restrict_init(self, *args, **kwargs)

    plan_builds: list[int] = []
    plan_init = halos._FastIndexPlan.__init__

    def counted_plan_init(self, *args, **kwargs):
        plan_builds.append(1)
        plan_init(self, *args, **kwargs)

    monkeypatch.setattr(halos.HaloExchange, "__init__", counted_halo_init)
    monkeypatch.setattr(halos.Restriction, "__init__", counted_restrict_init)
    monkeypatch.setattr(halos._FastIndexPlan, "__init__", counted_plan_init)
    mesh = _mpi_fair_halo_mesh(centering=centering, ndim=ndim, idle=idle)
    halo = mesh._default_halo["u"][1]
    restrict = mesh._default_restrict["u"][1]
    plan = halo._plan
    restrict_plans = [step[1] for step in restrict._steps]
    initial_schedules = len(schedule_builds)
    initial_plans = len(plan_builds)
    assert schedule_builds.count("halo") == 1
    assert schedule_builds.count("restrict") == 1
    mesh.exchange_halos("u")
    mesh.restrict("u")
    fast = _halo_values(mesh)
    grouped = halo._grouped_fill
    local_plan = halo._local_plan
    if plan is not None:
        # collective, so before any assertion that only some ranks could fail
        grouped_somewhere = any(MPI.COMM_WORLD.allgather(grouped is not None))
        assert grouped_somewhere == (centering == "cell")
        assert initial_plans >= 1
        if idle and MPI.COMM_WORLD.Get_rank() >= MPI.COMM_WORLD.Get_size() - idle:
            assert not mesh.local_patches
        if centering == "cell":
            # only a rank with points to interpolate has grouped rows
            assert (grouped is not None) == (halo._interpolated is not None)
            if halo._local_copy_count:
                assert local_plan is not None
        else:
            assert grouped is None
    assert mesh._default_halo["u"][1] is halo
    assert mesh._default_restrict["u"][1] is restrict
    assert len(schedule_builds) == initial_schedules
    assert len(plan_builds) == initial_plans

    # count grouped/local calls on a second step: plans are reused, not rebuilt
    grouped_calls = 0
    wrapped_grouped: tuple | None = None
    if grouped is not None:
        grouped_kernel = grouped[0]

        def counted_grouped(*args, **kwargs):
            nonlocal grouped_calls
            grouped_calls += 1
            return grouped_kernel(*args, **kwargs)

        wrapped_grouped = (counted_grouped, *grouped[1:])
        halo._grouped_fill = wrapped_grouped
    local_modes: list[int] = []
    if halo._local_kernel is not None and local_plan is not None:
        local_kernel = halo._local_kernel

        def counted_local(*args, **kwargs):
            local_modes.append(int(args[0]))
            return local_kernel(*args, **kwargs)

        halo._local_kernel = counted_local
    mesh.exchange_halos("u")
    mesh.restrict("u")
    again = mesh._default_halo["u"][1]
    assert again is halo and again._plan is plan
    assert [step[1] for step in mesh._default_restrict["u"][1]._steps] == restrict_plans
    assert len(schedule_builds) == initial_schedules
    assert len(plan_builds) == initial_plans
    if wrapped_grouped is not None:
        assert again._grouped_fill is wrapped_grouped
        assert grouped_calls == 1
    if local_plan is not None:
        assert local_modes == [1]
    assert again._local_plan is local_plan

    # an independent general-geometry path with mpiarray.IndexPlan agrees
    slow = _mpi_fair_halo_mesh(
        centering=centering, ndim=ndim, allocate=False, idle=idle
    )
    with monkeypatch.context() as context:
        context.setattr(halos, "fast_capable", lambda hierarchy: False)
        _fill_halo_field(slow, centering)
        slow.exchange_halos("u")
        slow.restrict("u")
    for one, two in zip(fast, _halo_values(slow), strict=True):
        np.testing.assert_allclose(one, two, rtol=0, atol=1e-14)

    # disabling the grouped and local compiled kernels falls back to the row path
    if plan is not None:
        fallback = _mpi_fair_halo_mesh(
            centering=centering, ndim=ndim, allocate=False, idle=idle
        )
        with monkeypatch.context() as context:
            context.setattr(halos, "_fast_halo_grouped_kernel", _UnavailableKernel())
            context.setattr(halos, "_fast_local_halo_kernel", _UnavailableKernel())
            context.setattr(halos, "_fast_index_pair_kernel", _UnavailableKernel())
            _fill_halo_field(fallback, centering)
            fallback.exchange_halos("u")
            fallback.restrict("u")
        for one, other in zip(fast, _halo_values(fallback), strict=True):
            np.testing.assert_allclose(one, other, rtol=0, atol=1e-14)

    mesh.add_patch(level=1, box=tuple((0, 4) for _ in range(ndim)), ranks=0)
    assert not mesh._schedules
    mesh.exchange_halos("u")
    mesh.restrict("u")
    new_halo = mesh._default_halo["u"][1]
    new_restrict = mesh._default_restrict["u"][1]
    assert new_halo is not halo and new_restrict is not restrict
    new_plan = new_halo._plan
    if plan is not None:
        assert new_plan is not plan
        if grouped is not None:
            assert new_halo._grouped_fill is not grouped
        if local_plan is not None:
            assert new_halo._local_plan is not local_plan
    # no plan where every restricted value stays on its rank, or on one rank
    if any(step is not None for step in restrict_plans):
        assert [step[1] for step in new_restrict._steps] != restrict_plans


@pytest.mark.parametrize(
    "centering", ["x-face", "y-face", "z-face", "x-edge", "y-edge", "z-edge"]
)
def test_face_and_edge_fields_take_the_fast_plan(centering):
    """Whole non-periodic domains build no general index plan for any centering."""
    mesh = _mpi_fair_halo_mesh(centering=centering)
    halo = mesh._default_halo["u"][1]
    restrict = mesh._default_restrict["u"][1]
    assert halo._fast_geometry
    if MPI.COMM_WORLD.Get_size() > 1:
        plans = [halo._plan] + [step[1] for step in restrict._steps]
        assert all(isinstance(plan, halos._FastIndexPlan) for plan in plans)


def test_the_mpi_fast_restriction_conserves_the_sum_across_ranks():
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        bounds=((0.0, 1.0),) * 3,
        base_boxes=[((0, 8), (0, 8), (0, 8))],
        base_ranks=(0,),
        comm=MPI.COMM_WORLD,
    )
    for index, box in enumerate(tiles(0, 16, 8, 3)):
        mesh.add_patch(level=1, box=box, ranks=index % MPI.COMM_WORLD.Get_size())
    mesh.allocate_field("u", halo=1)
    local_sum = 0.0
    for patch in mesh.local_patches:
        values = patch.field("u").local
        if patch.level == 0:
            values[...] = 0.0
        else:
            fill = np.arange(1, values.size + 1, dtype=float).reshape(values.shape)
            values[...] = fill + 17.0 * patch.box[0][0]
            local_sum += float(np.sum(values))
    total = float(MPI.COMM_WORLD.allreduce(local_sum, op=MPI.SUM))
    expected = total * (1.0 / 16.0) ** 3
    mesh.restrict("u")
    local_coarse = 0.0
    for patch in mesh.local_patches:
        if patch.level == 0:
            local_coarse += float(np.sum(patch.field("u").local))
    coarse_integral = (
        float(MPI.COMM_WORLD.allreduce(local_coarse, op=MPI.SUM)) * (1.0 / 8.0) ** 3
    )
    np.testing.assert_allclose(
        coarse_integral,
        expected,
        rtol=1e-13,
        atol=1e-13 * max(1.0, expected),
    )


def test_the_structured_restriction_matches_the_explicit_cell_mean():
    """The compiled structured restriction averages each 2x2x2 cell block in place."""
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        bounds=((0.0, 1.0),) * 3,
        base_boxes=[((0, 8), (0, 8), (0, 8))],
        base_ranks=(0,),
        comm=MPI.COMM_WORLD,
    )
    mesh.add_patch(level=1, box=((0, 16), (0, 16), (0, 16)), ranks=0)
    mesh.allocate_field("u", halo=1, centering="cell")
    fine = None
    for patch in mesh.local_patches:
        if patch.level == 0:
            patch.field("u").local[...] = 0.0
        else:
            fine = patch.field("u").local
    if MPI.COMM_WORLD.Get_rank() == 0:
        assert fine is not None
        values = np.arange(fine.size, dtype=np.float64).reshape(fine.shape)
        values = values * 0.017 + values**2 * 1.3e-4
        fine[...] = values
        expected = values.reshape(8, 2, 8, 2, 8, 2).mean(axis=(1, 3, 5))
    mesh.restrict("u")
    if MPI.COMM_WORLD.Get_rank() == 0:
        coarse = mesh.local_patches[0].field("u").local
        np.testing.assert_allclose(coarse, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("ndim", "ratio", "levels"),
    [
        (1, 3, 1),
        (2, 3, 1),
        (2, (2, 3), 1),
        (2, [2, 3], 2),
        (3, (2, 3, 4), 1),
        (3, [2, 3], 2),
    ],
)
def test_the_structured_restriction_matches_the_general_path_for_ratios(
    ndim, ratio, levels, monkeypatch
):
    """The MPI structured local mean handles per-axis and per-level ratios."""

    def make():
        mesh = AMRHierarchy(
            base_shape=(8,) * ndim,
            bounds=((0.0, 1.0),) * ndim,
            base_boxes=[tuple((0, 8) for _ in range(ndim))],
            base_ranks=(0,),
            refinement_ratio=ratio,
            comm=MPI.COMM_WORLD,
        )
        r1 = mesh.level_ratio(1)
        box1 = tuple((2 * r1[k], 5 * r1[k]) for k in range(ndim))
        mesh.add_patch(level=1, box=box1, ranks=0)
        if levels > 1:
            r2 = mesh.level_ratio(2)
            lo = tuple(box1[k][0] * r2[k] + r2[k] for k in range(ndim))
            hi = tuple(lo[k] + 2 * r2[k] for k in range(ndim))
            mesh.add_patch(level=2, box=tuple(zip(lo, hi, strict=True)), ranks=0)
        mesh.allocate_field("u", halo=1, centering="cell")
        for patch in mesh.local_patches:
            values = patch.field("u").local
            seed = 31 * patch.level + sum(lo for lo, _ in patch.box)
            values[...] = np.random.default_rng(seed).random(values.shape)
        mesh.restrict("u")
        return mesh, [np.array(patch.field("u").local) for patch in mesh.local_patches]

    fast_mesh, fast = make()
    if (
        MPI.COMM_WORLD.Get_size() > 1
        and MPI.COMM_WORLD.Get_rank() == 0
        and halos._fast_restrict_means_kernel.selected() == "cpp"
    ):
        restrict = fast_mesh._default_restrict["u"][1]
        assert restrict._structured_kernel is not None
        assert sorted(restrict._structured_count) == list(range(1, levels + 1))
    with monkeypatch.context() as context:
        context.setattr(halos, "fast_capable", lambda hierarchy: False)
        _, general = make()
    for one, other in zip(fast, general, strict=True):
        np.testing.assert_allclose(one, other, rtol=0, atol=1e-13)


def test_more_ranks_than_patches_leave_empty_ranks_participating():
    size = MPI.COMM_WORLD.Get_size()
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        bounds=((0.0, 1.0),) * 3,
        base_boxes=[((0, 8), (0, 8), (0, 8))],
        base_ranks=(0,),
        comm=MPI.COMM_WORLD,
    )
    fine_rank = 1 if size > 1 else 0
    mesh.add_patch(level=1, box=((4, 8), (4, 8), (4, 8)), ranks=fine_rank)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0 if patch.level == 0 else 2.0
    mesh.exchange_halos("u")
    mesh.restrict("u")
    if size > 2 and MPI.COMM_WORLD.Get_rank() > 1:
        assert not mesh.local_patches
    for patch in mesh.local_patches:
        storage = np.asarray(patch.field("u").local_with_halos)
        own = np.asarray(patch.field("u").local)
        if patch.level == 0:
            expected = np.ones_like(own)
            expected[2:4, 2:4, 2:4] = 2.0
            np.testing.assert_array_equal(own, expected)
        else:
            np.testing.assert_array_equal(own, 2.0)
            np.testing.assert_array_equal(storage[0, :, :], 1.0)
            np.testing.assert_array_equal(storage[1:-1, 1:-1, 1:-1], 2.0)


@pytest.mark.parametrize("ndim", [2, 3])
def test_the_mpi_fast_kernels_match_a_single_rank(ndim):
    def make(comm):
        n, tile = 16, 4
        mesh = AMRHierarchy(
            base_shape=(n,) * ndim,
            bounds=((0.0, 1.0),) * ndim,
            base_boxes=tiles(0, n, 8, ndim),
            placement="balanced",
            comm=comm,
        )
        for index, box in enumerate(tiles(4, 12, tile, ndim)):
            mesh.add_patch(level=1, box=box, ranks=index % comm.Get_size())
        mesh.allocate_field("u", halo=1)
        for patch in mesh.local_patches:
            local = patch.field("u").local
            axes = [np.arange(local.shape[k]) for k in range(ndim)]
            grids = np.meshgrid(*axes, indexing="ij")
            value = sum((0.37 + axis) * grid for axis, grid in enumerate(grids))
            local[...] = value + 0.013 * grids[0] ** 2 + patch.level
        return mesh

    reference_values = None
    if MPI.COMM_WORLD.Get_rank() == 0:
        reference = make(MPI.COMM_SELF)
        reference.exchange_halos("u")
        reference.restrict("u")
        reference_values = [
            np.asarray(patch.field("u").local_with_halos).copy()
            for patch in reference.patches
        ]
    reference_values = MPI.COMM_WORLD.bcast(reference_values, root=0)
    mesh = make(MPI.COMM_WORLD)
    mesh.exchange_halos("u")
    mesh.restrict("u")
    for index, patch in enumerate(mesh.patches):
        if patch.is_local:
            np.testing.assert_allclose(
                np.asarray(patch.field("u").local_with_halos),
                reference_values[index],
                rtol=0,
                atol=1e-14,
            )


def test_3d_periodic_and_notched_halos_match_a_single_rank():
    def make(comm):
        base = tiles(0, 16, 4, 3)
        notched = [box for box in base if box != ((0, 4), (0, 4), (0, 4))]
        mesh = AMRHierarchy(
            base_shape=(16, 16, 16),
            bounds=((0.0, 1.0),) * 3,
            base_boxes=notched,
            periodic=(False, True, False),
            placement="balanced",
            comm=comm,
        )
        for box in tiles(8, 24, 4, 3):
            mesh.add_patch(level=1, box=box)
        return mesh

    def values(shape):
        grids = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
        return sum(np.sin(0.3 * grid + axis) for axis, grid in enumerate(grids))

    reference = None
    if MPI.COMM_WORLD.Get_rank() == 0:
        mesh = make(MPI.COMM_SELF)
        mesh.allocate_field("c", halo=1, centering="cell")
        mesh.allocate_field("n", halo=1, centering="node")
        for patch in mesh.patches:
            for name in ("c", "n"):
                local = patch.field(name).local
                local[...] = values(local.shape) + patch.level
        mesh.exchange_halos("c")
        mesh.exchange_halos("n")
        mesh.restrict("c")
        mesh.restrict("n")
        reference = [
            {
                name: np.asarray(patch.field(name).local_with_halos).copy()
                for name in ("c", "n")
            }
            for patch in mesh.patches
        ]
    reference = MPI.COMM_WORLD.bcast(reference, root=0)
    mesh = make(MPI.COMM_WORLD)
    mesh.allocate_field("c", halo=1, centering="cell")
    mesh.allocate_field("n", halo=1, centering="node")
    for patch in mesh.local_patches:
        for name in ("c", "n"):
            local = patch.field(name).local
            local[...] = values(local.shape) + patch.level
    mesh.exchange_halos("c")
    mesh.exchange_halos("n")
    mesh.restrict("c")
    mesh.restrict("n")
    for index, patch in enumerate(mesh.patches):
        if not patch.is_local:
            continue
        for name in ("c", "n"):
            got = np.asarray(patch.field(name).local_with_halos)
            np.testing.assert_allclose(got, reference[index][name], rtol=0, atol=1e-14)


def test_the_measured_path_uses_no_per_patch_field_access(monkeypatch):
    mesh = _mpi_fair_halo_mesh()
    mesh.exchange_halos("u")
    mesh.restrict("u")
    from patchwork.mesh import hierarchy as hierarchy_module

    def forbidden(*args, **kwargs):
        raise AssertionError("per-patch field access in the timed path")

    with monkeypatch.context() as context:
        context.setattr(hierarchy_module.Patch, "field", forbidden)
        mesh.exchange_halos("u")
        mesh.restrict("u")


_COUNTED_COLLECTIVES = {"Alltoallv", "Ialltoallv", "Gatherv"}
_FORBIDDEN_COLLECTIVES = {
    "allgather",
    "Allgather",
    "allgatherv",
    "Allgatherv",
    "bcast",
    "Bcast",
    "alltoall",
    "Alltoall",
    "allreduce",
    "Allreduce",
}


class _CountingComm:
    def __init__(self, comm):
        self._comm = comm
        self.calls: list[str] = []

    def __getattr__(self, name):
        if name in _FORBIDDEN_COLLECTIVES:
            return lambda *a, **k: (_ for _ in ()).throw(
                AssertionError(f"unexpected collective {name}")
            )
        attribute = getattr(self._comm, name)
        if name in _COUNTED_COLLECTIVES:

            def counted_call(*a, **k):
                self.calls.append(name)
                return attribute(*a, **k)

            return counted_call
        return attribute


def test_the_sparse_plan_communicates_only_with_ranks_that_hold_patches():
    size = MPI.COMM_WORLD.Get_size()
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        bounds=((0.0, 1.0),) * 3,
        base_boxes=[((0, 8), (0, 8), (0, 8))],
        placement="balanced",
        comm=MPI.COMM_WORLD,
    )
    for index, box in enumerate(tiles(4, 12, 4, 3)):
        rank = 0 if size == 1 or index % 2 == 0 else size - 1
        mesh.add_patch(level=1, box=box, ranks=rank)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = patch.level + 1.0
    halo = mesh._default_halo["u"][1]
    plan = halo._plan
    mesh.exchange_halos("u")
    mesh.restrict("u")
    if size > 1 and plan is not None:
        active = {patch.ranks[0] for patch in mesh.patches}
        assert set(np.flatnonzero(plan._send_counts)) <= active
        assert set(np.flatnonzero(plan._receive_counts)) <= active

    # every rank takes part in exactly the one neighbour exchange of each step
    proxy = _CountingComm(MPI.COMM_WORLD)
    if plan is not None:
        plan._comm = proxy
        mesh.exchange_halos("u")
        assert len(proxy.calls) == 1 and proxy.calls[0] in _COUNTED_COLLECTIVES
        fill_calls = len(proxy.calls)
    else:
        fill_calls = 0
    assert len({*MPI.COMM_WORLD.allgather(fill_calls)}) == 1

    restrict = mesh._default_restrict["u"][1]
    restrict_plans = [step[1] for step in restrict._steps if step[1] is not None]
    for restrict_plan in restrict_plans:
        restrict_plan._comm = proxy
    before = len(proxy.calls)
    mesh.restrict("u")
    if size > 1:
        assert len(proxy.calls) == before + 1
        assert proxy.calls[-1] in _COUNTED_COLLECTIVES
    assert len({*MPI.COMM_WORLD.allgather(len(proxy.calls))}) == 1


def test_active_ranks_without_neighbouring_halos_exchange_no_message():
    size = MPI.COMM_WORLD.Get_size()
    if size < 3:
        pytest.skip("needs at least three ranks")
    mesh = AMRHierarchy(
        base_shape=(8, 8, 8),
        bounds=((0.0, 1.0),) * 3,
        base_boxes=[((0, 8), (0, 8), (0, 8))],
        base_ranks=(0,),
        comm=MPI.COMM_WORLD,
    )
    mesh.add_patch(level=1, box=((0, 2), (0, 2), (0, 2)), ranks=1)
    mesh.add_patch(level=1, box=((14, 16), (14, 16), (14, 16)), ranks=2)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0 + patch.level
    mesh.exchange_halos("u")
    mesh.restrict("u")
    halo = mesh._default_halo["u"][1]
    restrict = mesh._default_restrict["u"][1]
    plans = [halo._plan] + [step[1] for step in restrict._steps]
    rank = MPI.COMM_WORLD.Get_rank()
    for plan in plans:
        if plan is None:
            continue
        if rank == 1:
            assert plan._send_counts[2] == 0
            assert plan._receive_counts[2] == 0
        elif rank == 2:
            assert plan._send_counts[1] == 0
            assert plan._receive_counts[1] == 0


@pytest.mark.parametrize("action", ["fill", "restrict"])
def test_large_messages_are_chunked_and_traffic_is_recorded(action, monkeypatch):
    mesh = _mpi_fair_halo_mesh()
    halo = mesh._default_halo["u"][1]
    restrict = mesh._default_restrict["u"][1]
    plan = halo._plan
    if plan is None:
        pytest.skip("needs MPI")
    if action == "fill":
        mesh.exchange_halos("u")
        plans = [plan]

        def run():
            mesh.exchange_halos("u")

    else:
        mesh.exchange_halos("u")
        mesh.restrict("u")
        plans = [step[1] for step in restrict._steps if step[1] is not None]
        if not plans:
            pytest.skip("no restriction plan")

        def run():
            mesh.restrict("u")

    largest = max(p._message_bound for p in plans)
    if largest <= 1:
        pytest.skip("no multi-element message")
    chunk = max(1, (largest + 2) // 3)
    expected_calls = sum(
        max(1, (p._message_bound + chunk - 1) // chunk) if p._message_bound else 1
        for p in plans
    )
    proxy = _CountingComm(MPI.COMM_WORLD)
    for p in plans:
        p._comm = proxy
        for key in p._traffic:
            p._traffic[key] = 0
    regions: list[tuple[str, dict]] = []

    class _RecordingRegion:
        def __init__(self, name, kwargs):
            self.name = name
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_region(name, **kwargs):
        regions.append((name, kwargs))
        return _RecordingRegion(name, kwargs)

    before = _halo_values(mesh)
    monkeypatch.setattr(halos, "_MESSAGE_CHUNK_ELEMENTS", chunk)
    monkeypatch.setattr(halos.sp, "region", fake_region)
    run()
    assert len(proxy.calls) == expected_calls
    assert all(call in {"Alltoallv", "Ialltoallv"} for call in proxy.calls)
    sent_bytes = sum(int(p._send_size) * 8 for p in plans)
    received_bytes = sum(int(p._receive_size) * 8 for p in plans)
    assert sum(p._traffic["collectives"] for p in plans) == expected_calls
    assert sum(p._traffic["sent_bytes"] for p in plans) == sent_bytes
    assert sum(p._traffic["received_bytes"] for p in plans) == received_bytes
    assert (
        sum(
            p._traffic["sent_messages"] + p._traffic["received_messages"] for p in plans
        )
        > 0
    )
    assert sum(p._traffic["calls"] for p in plans) == 1
    traffic_regions = [
        kwargs for name, kwargs in regions if name == "patchwork.mpi_transport"
    ]
    assert traffic_regions
    assert any(
        kwargs["work"] == sent_bytes + received_bytes and kwargs["work_unit"] == "byte"
        for kwargs in traffic_regions
    )
    after = _halo_values(mesh)
    for one, two in zip(before, after, strict=True):
        np.testing.assert_allclose(one, two, rtol=0, atol=0)
