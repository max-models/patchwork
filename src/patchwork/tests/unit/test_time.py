"""The AMR time-stepping driver: subcycling, time fill, reflux and regrid.

The file runs serially and under ``mpirun -n N python -m pytest`` (see
``test_mpi.py``), with the patches spread over the ranks there are.
"""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, CompositeCells, function_tags
from patchwork.time import TimeStepper

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()


def _storage(patch, name):
    array = patch.field(name)
    return np.asarray(array.local_with_halos), array.layout.halo[0], array.layout


def upwind(name, velocity):
    """First-order upwind fluxes ``v u`` of a constant velocity (halo 1)."""
    vx, vy = velocity

    def fluxes(patch):
        u, h, layout = _storage(patch, name)
        nb, nc = layout.local_shape
        rows = u[h - 1 : h + nb + 1, h : h + nc]
        cols = u[h : h + nb, h - 1 : h + nc + 1]
        fx = vx * (rows[:-1] if vx > 0 else rows[1:])
        fy = vy * (cols[:, :-1] if vy > 0 else cols[:, 1:])
        return fx, fy

    return fluxes


def diffusive(mesh, name, a=1.0):
    """Fluxes ``-a grad u`` from the two cells of a face; none through walls."""

    def fluxes(patch):
        u, h, layout = _storage(patch, name)
        nb, nc = layout.local_shape
        (b0, b1), (c0, c1) = layout.index_bounds
        dx, dy = mesh.spacing(patch.level)
        rows = u[h - 1 : h + nb + 1, h : h + nc]
        cols = u[h : h + nb, h - 1 : h + nc + 1]
        fx = -a * (rows[1:] - rows[:-1]) / dx
        fy = -a * (cols[:, 1:] - cols[:, :-1]) / dy
        nx, ny = mesh.level_shape(patch.level)
        i = patch.box[0][0] + np.arange(b0, b1 + 1)
        j = patch.box[1][0] + np.arange(c0, c1 + 1)
        if not mesh.periodic[0]:
            fx[(i == 0) | (i == nx)] = 0.0
        if not mesh.periodic[1]:
            fy[:, (j == 0) | (j == ny)] = 0.0
        return fx, fy

    return fluxes


def fill(mesh, name, function):
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, name)
        patch.field(name).local[...] = function(x, y)
    mesh.restrict(name)


def blob(x, y):
    return 1.0 + np.exp(-((x - 0.3) ** 2 + (y - 0.35) ** 2) / 0.01)


def periodic_mesh(n, *, levels=1, comm=WORLD):
    """A periodic unit square of ``n x n`` cells with 1 or 2 finer levels."""
    mesh = AMRHierarchy((n, n), periodic=(True, True), comm=comm)
    mesh.add_patch(1, ((n // 2, 3 * n // 2),) * 2, ranks=SIZE - 1)
    if levels > 1:
        mesh.add_patch(2, ((3 * n // 2, 5 * n // 2),) * 2)
    mesh.allocate_field("u", halo=1)
    return mesh


def line_mesh(n, *, levels=1):
    """A periodic unit line of ``n`` cells, refined in the middle."""
    mesh = AMRHierarchy((n,), periodic=(True,), comm=WORLD)
    mesh.add_patch(1, ((n // 2, 3 * n // 2),), ranks=SIZE - 1)
    if levels > 1:
        mesh.add_patch(2, ((5 * n // 4, 9 * n // 4),))
    mesh.allocate_field("u", halo=1)
    return mesh


def line_upwind(name, velocity=1.0):
    """First-order upwind fluxes on a line."""

    def fluxes(patch):
        u, h, layout = _storage(patch, name)
        (nb,) = layout.local_shape
        rows = u[h - 1 : h + nb + 1]
        return (velocity * (rows[:-1] if velocity > 0 else rows[1:]),)

    return fluxes


def halo_error(mesh, name, level, exact):
    """Largest error on the halo points of ``level`` inside the domain."""
    error = 0.0
    for patch in mesh.local_patches:
        if patch.level != level:
            continue
        array = patch.field(name)
        h = array.layout.halo[0]
        shape = mesh.level_shape(level)
        bounds = array.layout.index_bounds
        dx, dy = mesh.spacing(level)
        axes = []
        indices = []
        own = []
        for axis, ((lo, _), (b0, b1)) in enumerate(zip(patch.box, bounds, strict=True)):
            local = np.arange(b0 - h, b1 + h)
            own_axis = (local >= b0) & (local < b1)
            axes.append((lo + local + 0.5) * (dx if axis == 0 else dy))
            indices.append(lo + local)
            own.append(own_axis)
        grid = np.meshgrid(*axes, indexing="ij")
        i, j = np.meshgrid(*indices, indexing="ij")
        inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
        mine = own[0][:, None] & own[1][None, :]
        mask = inside & ~mine
        values = np.asarray(array.local_with_halos)
        expected = exact(*grid)
        error = max(error, float(np.abs(values - expected)[mask].max()))
    return error


def linear(x, y):
    return 1.0 + 2.0 * x - 3.0 * y


# ---------------------------------------------------------------------- #
# Time-interpolated halos


def test_time_fill_is_exact_for_a_field_linear_in_space_and_time() -> None:
    mesh = AMRHierarchy(
        (16, 16),
        ((0.0, 1.0), (0.0, 1.0)),
        placement="balanced",
        comm=WORLD,
    )
    mesh.add_patch(1, ((8, 24), (8, 24)))
    mesh.allocate_field("u", halo=1)
    fill(mesh, "u", linear)

    def advance(level, dt):
        for patch in level.patches:
            patch.field("u").local[...] += dt

    stepper = TimeStepper(mesh, "u", advance, dt=1.0)
    stepper.advance(1.0)
    # level 0: old = a(x, y) at t = 0, current = a(x, y) + 1 at t = 1;
    # the fine level got the same increment over its two substeps
    for t in (0.0, 0.25, 0.5, 1.0, 1.5, -0.5):
        stepper.fill_patch(1, "u", time=t)
        error = halo_error(mesh, "u", 1, lambda x, y, t=t: linear(x, y) + t)
        assert error < 1e-12, (t, error)
    # t0 == t1 with unequal old and current states: the old state is used
    fresh = AMRHierarchy(
        (8, 8), periodic=(True, True), placement="balanced", comm=WORLD
    )
    fresh.add_patch(1, ((4, 12), (4, 12)))
    fresh.allocate_field("u", halo=1)
    for patch in fresh.local_patches:
        patch.field("u").local[...] = 2.5
    still = TimeStepper(fresh, "u", lambda level, dt: None, dt=0.1)
    for patch in fresh.local_patches:
        patch.field("u").local[...] = 7.0  # current differs, time does not advance
    for t in (0.0, 123.0):
        still.fill_patch(1, "u", time=t)
        for patch in fresh.local_patches:
            if patch.level == 1:
                array = patch.field("u")
                h = array.layout.halo[0]
                values = np.asarray(array.local_with_halos)
                assert np.allclose(values[h:-h, h:-h], 7.0)
                halo = np.ones(values.shape, dtype=bool)
                halo[h:-h, h:-h] = False
                assert np.allclose(values[halo], 2.5)


def test_time_fill_is_checked_inside_a_subcycled_step() -> None:
    mesh = periodic_mesh(16, levels=2)
    fill(mesh, "u", linear)
    error = 0.0

    def advance(level, dt):
        nonlocal error
        # at the start of a step every level's own cells hold a(x, y) + t,
        # and its halos must have been filled at this level's time
        t = level.time
        for patch in level.patches:
            x, y = patch.local_cell_centers(level.hierarchy, "u")
            patch.field("u").local[...] += dt
        # the fine halos were filled from the coarse level interpolated in time
        if level.level > 0:
            expected = halo_error(mesh, "u", level.level, lambda x, y: linear(x, y) + t)
            # own cells now hold a + t + dt, halos still a + t
            error = max(error, expected)

    stepper = TimeStepper(mesh, "u", advance, dt=1.0)
    stepper.advance(1.0)
    assert error < 1e-12


def test_time_fill_preserves_constants_at_extreme_extrapolation() -> None:
    mesh = AMRHierarchy((8, 8), periodic=(True, True), comm=WORLD)
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 10.0

    def advance(level, dt):
        for patch in level.patches:
            patch.field("u").local[...] += 0.0

    stepper = TimeStepper(mesh, "u", advance, dt=1.0, reflux=False)
    stepper.advance(1.0)
    for t in (1.0e6, 1.0e16, 1.0e308, -1.0e308):
        stepper.fill_patch(1, "u", time=t)
        for patch in mesh.local_patches:
            if patch.level == 1:
                array = patch.field("u")
                values = np.asarray(array.local_with_halos)
                assert np.all(np.isfinite(values))
                assert np.allclose(values, 10.0)


def test_fill_patch_respects_quadratic_interpolation_and_no_level_is_a_noop() -> None:
    mesh = AMRHierarchy((8, 8), comm=WORLD)
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1, centering="node")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: None,
        dt=0.1,
        reflux=False,
        interpolation="quadratic",
    )
    stepper.fill_patch(1, "u")
    stepper.fill_patch(99)  # a level that does not exist: collective no-op
    with pytest.raises(ValueError, match="level"):
        stepper.fill_patch(-1)
    with pytest.raises(ValueError, match="interpolation"):
        stepper.fill_patch(1, interpolation="cubic")


def test_time_fill_leaves_nonperiodic_boundary_halos_alone() -> None:
    mesh = AMRHierarchy((8, 8), ((0.0, 1.0), (0.0, 1.0)), comm=WORLD)
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1)
    fill(mesh, "u", linear)
    sentinel = 1.0e30
    for patch in mesh.local_patches:
        if patch.level == 0:
            array = patch.field("u")
            storage = array.local_with_halos
            h = array.layout.halo[0]
            bounds = array.layout.index_bounds
            # the halo beyond the lower wall of the domain
            if bounds[0][0] == 0:
                storage[:h, :] = sentinel
            if bounds[1][0] == 0:
                storage[:, :h] = sentinel
    stepper = TimeStepper(mesh, "u", lambda level, dt: None, dt=0.1)
    # level 0's halo beyond the domain is not part of the fill
    stepper.fill_patch(0, "u")
    for patch in mesh.local_patches:
        if patch.level != 0:
            continue
        array = patch.field("u")
        bounds = array.layout.index_bounds
        if bounds[0][0] == 0:
            assert np.all(np.asarray(array.local_with_halos)[:1, :] == sentinel)
        if bounds[1][0] == 0:
            assert np.all(np.asarray(array.local_with_halos)[:, :1] == sentinel)


def test_dt_and_time_edges() -> None:
    mesh = periodic_mesh(8)
    fill(mesh, "u", blob)
    stepper = TimeStepper(mesh, "u", lambda level, dt: None, dt=0.1)
    for bad in (0.0, -0.1, float("nan"), float("inf"), True, "0.1"):
        with pytest.raises(ValueError, match="dt"):
            stepper.advance(bad)
    with pytest.raises(ValueError, match="dt"):
        TimeStepper(mesh, "u", lambda level, dt: None, dt=0.0)
    with pytest.raises(ValueError, match="time"):
        TimeStepper(mesh, "u", lambda level, dt: None, time=float("inf"))
    with pytest.raises(ValueError, match="time"):
        stepper.fill_patch(1, "u", time=float("nan"))
    assert stepper.run(0) == 0.0
    assert stepper.level(0).step_count == 0


# ---------------------------------------------------------------------- #
# Subcycling and conservation


@pytest.mark.parametrize("levels", [1, 2])
@pytest.mark.parametrize("ndim", [1, 2])
def test_advection_with_subcycling_conserves_the_integral(ndim, levels) -> None:
    if ndim == 1:
        mesh = line_mesh(16, levels=levels)
        for patch in mesh.local_patches:
            (x,) = patch.local_cell_centers(mesh, "u")
            patch.field("u").local[...] = 1.0 + np.exp(-((x - 0.3) ** 2) / 0.01)
        mesh.restrict("u")
        flux = line_upwind("u", 1.0)
        dt = 0.2 * mesh.spacing(levels)[0]
    else:
        mesh = periodic_mesh(16, levels=levels)
        fill(mesh, "u", blob)
        flux = upwind("u", (1.0, 0.5))
        dt = 0.2 * mesh.spacing(levels)[0]
    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh, "u", lambda level, dt: level.update("u", flux, dt), dt=dt
    )
    stepper.run(20)
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    # the subcycling ratios: level 1 took ratio steps per level-0 step
    ratio = mesh.refinement_ratio
    assert stepper.level(0).step_count == 20
    assert stepper.level(1).step_count == 20 * ratio
    if levels > 1:
        assert stepper.level(2).step_count == 20 * ratio**2
    # all levels end at the same time
    for level in stepper.levels:
        assert abs(level.time - stepper.time) < 1e-12


def test_without_reflux_the_integral_drifts() -> None:
    errors = []
    for reflux in (True, False):
        mesh = periodic_mesh(16)
        fill(mesh, "u", blob)
        before = mesh.integral("u")
        stepper = TimeStepper(
            mesh,
            "u",
            lambda level, dt: level.update("u", upwind("u", (1.0, 0.5)), dt),
            dt=0.2 * mesh.spacing(1)[0] * 0.8,
            reflux=reflux,
        )
        stepper.run(30)
        errors.append(abs(mesh.integral("u") - before) / before)
    assert errors[0] < 1e-13
    assert errors[1] > 1e-4


def test_advection_with_a_ratio_of_three_is_conservative() -> None:
    mesh = AMRHierarchy((12, 12), refinement_ratio=3, periodic=(True, True), comm=WORLD)
    mesh.add_patch(1, ((6, 30), (6, 30)))
    mesh.allocate_field("u", halo=1)
    fill(mesh, "u", blob)
    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", upwind("u", (1.0, 0.5)), dt),
        dt=0.2 * mesh.spacing(1)[0],
    )
    stepper.run(12)
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    assert stepper.level(1).step_count == 36


def test_one_step_without_subcycling_takes_the_same_dt_on_every_level() -> None:
    mesh = periodic_mesh(16)
    fill(mesh, "u", blob)
    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", upwind("u", (1.0, 0.5)), dt),
        dt=0.2 * mesh.spacing(1)[0] * 0.8,
        subcycle=False,
    )
    stepper.run(10)
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    assert stepper.level(0).step_count == 10
    assert stepper.level(1).step_count == 10


def test_a_smooth_diffusion_converges_at_second_order_with_subcycling() -> None:
    errors = []
    for n in (8, 16, 32):
        mesh = periodic_mesh(n, levels=2)
        fill(
            mesh,
            "u",
            lambda x, y: np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y),
        )
        before = mesh.integral("u")
        h = mesh.spacing(2)[0]
        t_end = 0.01
        coefficient = 1.0
        fine_dt = 0.2 * h**2 / coefficient
        steps = int(np.ceil(t_end / (4 * fine_dt)))
        dt = t_end / steps
        flux = diffusive(mesh, "u", coefficient)

        def advance(level, step, flux=flux):
            level.update("u", flux, step)

        stepper = TimeStepper(mesh, "u", advance, dt=dt)
        stepper.run(steps)
        assert abs(mesh.integral("u") - before) < 1e-13 * max(1.0, abs(before))
        cells = CompositeCells(mesh)
        x, y = cells.centers.T
        exact = (
            np.cos(2 * np.pi * x)
            * np.cos(2 * np.pi * y)
            * np.exp(-8 * np.pi**2 * t_end)
        )
        error = np.abs(cells.from_patches("u") - exact)
        errors.append(np.sum(error * cells.volumes))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert np.all(orders > 1.8), orders


def test_multiple_fields_share_the_stepper_and_extra_fields_are_untouched() -> None:
    mesh = periodic_mesh(16)
    for name in ("v", "q"):
        mesh.allocate_field(name, halo=1)
    fill(mesh, "u", blob)
    fill(mesh, "v", lambda x, y: blob(1.0 - x, y))
    fill(mesh, "q", lambda x, y: 3.0 * np.ones_like(x))
    before = {name: mesh.integral(name) for name in ("u", "v", "q")}
    q_before = [patch.field("q").local.copy() for patch in mesh.local_patches]

    def advance(level, dt):
        def fluxes(patch):
            return (
                upwind("u", (1.0, 0.5))(patch),
                upwind("v", (0.5, 1.0))(patch),
            )

        level.update(["u", "v"], fluxes, dt)

    stepper = TimeStepper(mesh, ["u", "v"], advance, dt=0.2 * mesh.spacing(1)[0])
    stepper.run(15)
    for name in ("u", "v"):
        assert abs(mesh.integral(name) - before[name]) < 1e-13 * before[name]
    assert abs(mesh.integral("q") - before["q"]) < 1e-15 * before["q"]
    for patch, old in zip(mesh.local_patches, q_before, strict=True):
        assert np.array_equal(patch.field("q").local, old)
    assert stepper.fields == ("u", "v")
    assert "q" not in stepper.fields


def test_a_node_centered_field_can_be_stepped_and_filled() -> None:
    mesh = AMRHierarchy((8, 8), periodic=(True, True), placement="balanced", comm=WORLD)
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("phi", centering="node", halo=1)
    for patch in mesh.local_patches:
        patch.field("phi").local[...] = 1.0
    stepper = TimeStepper(
        mesh,
        "phi",
        lambda level, dt: [
            patch.field("phi").local.__iadd__(dt) for patch in level.patches
        ],
        dt=1.0,
        reflux=False,
        subcycle=False,
    )
    stepper.advance(1.0)
    stepper.fill_patch(1, "phi", time=0.25)
    for patch in mesh.local_patches:
        if patch.level == 1:
            array = patch.field("phi")
            h = array.layout.halo[0]
            values = np.asarray(array.local_with_halos)
            assert np.allclose(values[h:-h, h:-h], 2.0)
            halo = np.ones(values.shape, dtype=bool)
            halo[h:-h, h:-h] = False
            assert np.allclose(values[halo], 1.0 + 0.25)


# ---------------------------------------------------------------------- #
# Regrid, empty levels and domains


def test_regrid_at_step_zero_adds_a_level_and_moves_the_state() -> None:
    mesh = AMRHierarchy(
        (16, 16), periodic=(True, True), placement="balanced", comm=WORLD
    )
    mesh.add_patch(1, ((8, 24), (8, 24)))
    mesh.allocate_field("u", halo=1, conservative=True)
    fill(mesh, "u", blob)
    before = mesh.integral("u")
    called = []

    def hook(level, time):
        called.append((level, time))
        if level == 0 and time == 0.0:
            return function_tags(
                mesh, lambda x, y: (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.08, 1
            )
        return None

    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", upwind("u", (1.0, 0.5)), dt),
        dt=0.01,
        regrid=hook,
    )
    stepper.advance(0.01)
    assert "u" in mesh.field_names
    assert any(level == 0 and time == 0.0 for level, time in called)
    # the hook is called at every level step, not only at level 0
    assert {level for level, _ in called} == {0, 1}
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    assert stepper.max_level >= 1


def test_regrid_hook_can_create_and_drop_levels_during_a_run() -> None:
    mesh = AMRHierarchy(
        (16, 16), periodic=(True, True), placement="balanced", comm=WORLD
    )
    mesh.add_patch(1, ((8, 24), (8, 24)))
    mesh.allocate_field("u", halo=1, conservative=True)
    fill(mesh, "u", blob)
    before = mesh.integral("u")
    steps = {"n": 0}
    holder = {}

    def hook(level, time):
        if level != 0:
            return None
        steps["n"] += 1
        current = holder["stepper"].hierarchy
        if steps["n"] == 1:
            return function_tags(
                current,
                lambda x, y: (x - 0.45) ** 2 + (y - 0.45) ** 2 < 0.16,
                2,
            )
        if steps["n"] == 4:
            return {}  # drop every finer level
        if steps["n"] == 6:
            return function_tags(
                current,
                lambda x, y: (x - 0.7) ** 2 + (y - 0.3) ** 2 < 0.1,
                1,
            )
        return None

    counts = []
    max_levels = []

    def advance(level, dt):
        counts.append((level.level, level.time, dt))
        max_levels.append(level.hierarchy.max_level)
        level.update("u", upwind("u", (1.0, 0.5)), dt)

    stepper = TimeStepper(mesh, "u", advance, dt=0.01, regrid=hook)
    holder["stepper"] = stepper
    stepper.run(8)
    final = stepper.hierarchy
    assert abs(final.integral("u") - before) < 1e-13 * before
    assert stepper.max_level >= 1
    assert any(level == 2 for level, _, _ in counts)  # existed at some step
    assert 0 in max_levels  # the empty tags dropped every finer level at step 4
    assert stepper.level(0).step_count == 8
    assert stepper.level(1).step_count > 0


def test_regrid_at_a_finer_level_is_refused_without_a_hang() -> None:
    mesh = periodic_mesh(16)
    fill(mesh, "u", blob)

    def hook(level, time):
        if level == 1:
            return None if time > 0 else function_tags(mesh, lambda x, y: x > 0.5, 1)
        return None

    # returning tags at level 1 on the first fine substep raises on every rank
    stepper = TimeStepper(mesh, "u", lambda level, dt: None, dt=0.01, regrid=hook)
    with pytest.raises(RuntimeError, match="level 0"):
        stepper.advance(0.01)


def test_public_regrid_between_steps_and_during_a_step() -> None:
    mesh = AMRHierarchy(
        (16, 16), periodic=(True, True), placement="balanced", comm=WORLD
    )
    mesh.allocate_field("u", halo=1, conservative=True)
    fill(mesh, "u", blob)
    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", upwind("u", (1.0, 0.5)), dt),
        dt=0.01,
    )
    assert stepper.max_level == 0
    tags = function_tags(
        stepper.hierarchy,
        lambda x, y: (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.04,
        1,
    )
    stepper.regrid(tags)
    assert stepper.max_level == 1
    assert stepper.hierarchy.patches_at_level(1)
    assert abs(stepper.hierarchy.integral("u") - before) < 1e-13 * before
    stepper.run(2)

    # inside the callback regrid is refused
    other = periodic_mesh(16)
    fill(other, "u", blob)
    tags2 = function_tags(other, lambda x, y: (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.05, 1)
    holder = {}

    def advance(level, dt):
        if level.level == 0:
            holder["stepper"].regrid(tags2)
        level.update("u", upwind("u", (1.0, 0.5)), dt)

    bad = TimeStepper(other, "u", advance, dt=0.01)
    holder["stepper"] = bad
    with pytest.raises(RuntimeError, match="during a step"):
        bad.advance(0.01)


def _in_domain(mesh, level, i, j):
    """Whether level cells (i, j) lie in the union of the base boxes."""
    scale = mesh.refinement_ratio**level
    i, j = np.asarray(i) // scale, np.asarray(j) // scale
    found = np.zeros(i.shape, dtype=bool)
    for patch in mesh.patches_at_level(0):
        (x0, x1), (y0, y1) = patch.box
        found |= (i >= x0) & (i < x1) & (j >= y0) & (j < y1)
    return found


def wall_diffusion(mesh, name, a=1.0):
    """Diffusion fluxes with zero flux through every edge of the domain."""

    def fluxes(patch):
        u, h, layout = _storage(patch, name)
        nb, nc = layout.local_shape
        (b0, b1), (c0, c1) = layout.index_bounds
        level = patch.level
        dx, dy = mesh.spacing(level)
        rows = u[h - 1 : h + nb + 1, h : h + nc]
        cols = u[h : h + nb, h - 1 : h + nc + 1]
        fx = -a * (rows[1:] - rows[:-1]) / dx
        fy = -a * (cols[:, 1:] - cols[:, :-1]) / dy
        i = patch.box[0][0] + np.arange(b0, b1 + 1)
        j = patch.box[1][0] + np.arange(c0, c1)
        ii, jj = np.meshgrid(i, j, indexing="ij")
        inside = _in_domain(mesh, level, ii - 1, jj) & _in_domain(mesh, level, ii, jj)
        fx[~inside] = 0.0
        i = patch.box[0][0] + np.arange(b0, b1)
        j = patch.box[1][0] + np.arange(c0, c1 + 1)
        ii, jj = np.meshgrid(i, j, indexing="ij")
        inside = _in_domain(mesh, level, ii, jj - 1) & _in_domain(mesh, level, ii, jj)
        fy[~inside] = 0.0
        return fx, fy

    return fluxes


def test_a_notched_domain_is_conservative_and_fills_its_halos() -> None:
    mesh = AMRHierarchy(
        (16, 16),
        base_boxes=[[(0, 16), (0, 8)], [(0, 8), (8, 16)]],
        comm=WORLD,
    )
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1, conservative=True)
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = linear(x, y)
    mesh.restrict("u")
    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", wall_diffusion(mesh, "u", 0.1), dt),
        dt=0.2 * mesh.spacing(1)[0] ** 2 / 0.1,
    )
    stepper.run(20)
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    stepper.fill_patch(1, "u")


def test_a_single_cell_hierarchy_runs() -> None:
    mesh = AMRHierarchy((1,), periodic=(True,), placement="balanced", comm=WORLD)
    mesh.add_patch(1, ((0, 2),))
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: [
            patch.field("u").local.__iadd__(dt) for patch in level.patches
        ],
        dt=1.0,
        reflux=False,
    )
    stepper.run(2)
    assert stepper.time == 2.0
    cells = CompositeCells(mesh)
    values = cells.from_patches("u")
    assert np.allclose(values, 3.0)


def test_a_hierarchy_without_fine_patches_steps() -> None:
    mesh = AMRHierarchy((8, 8), periodic=(True, True), comm=WORLD)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: [
            patch.field("u").local.__iadd__(dt) for patch in level.patches
        ],
        dt=0.5,
        reflux=False,
    )
    stepper.run(2)
    assert stepper.max_level == 0
    assert stepper.time == 1.0
    assert stepper.level(0).step_count == 2
    assert np.allclose(CompositeCells(mesh).from_patches("u"), 2.0)


def test_a_rank_without_patches_takes_part_in_the_collectives() -> None:
    # one base patch on rank 0, one fine patch on the last rank: in between
    # (for 3+ ranks) a rank has no local cells at all
    mesh = AMRHierarchy(
        (8, 8),
        periodic=(True, True),
        base_ranks=[[0]],
        comm=WORLD,
    )
    mesh.add_patch(1, ((4, 12), (4, 12)), ranks=SIZE - 1)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0
    mesh.restrict("u")
    before = mesh.integral("u")
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: level.update("u", upwind("u", (1.0, 0.5)), dt),
        dt=0.01,
    )
    stepper.run(5)
    assert abs(mesh.integral("u") - before) < 1e-13 * before
    assert stepper.time == pytest.approx(0.05)


# ---------------------------------------------------------------------- #
# Geometry and multiple stages


def test_cylindrical_hierarchy_keeps_its_integral_and_fills_in_time() -> None:
    mesh = AMRHierarchy(
        (8, 8),
        ((0.5, 1.0), (0.0, 1.0)),
        periodic=(False, True),
        geometry="cylindrical",
        comm=WORLD,
    )
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1)

    def r_z(r, z):
        return 1.0 + 2.0 * r - 3.0 * z

    for patch in mesh.local_patches:
        r, z = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = r_z(r, z)
    mesh.restrict("u")
    before = mesh.integral("u")

    def advance(level, dt):
        for patch in level.patches:
            patch.field("u").local[...] += dt

    stepper = TimeStepper(mesh, "u", advance, dt=0.5, reflux=False)
    stepper.advance(0.5)
    stepper.fill_patch(1, "u", time=0.25)
    for patch in mesh.local_patches:
        if patch.level == 1:
            r, z = patch.local_cell_centers(mesh, "u")
            # own cells: r_z + 0.5; halos at the midpoint: r_z + 0.25
            assert np.allclose(patch.field("u").local, r_z(r, z) + 0.5)
    cells = CompositeCells(mesh)
    expected = before + 0.5 * float(cells.volumes.sum())
    assert abs(mesh.integral("u") - expected) < 1e-12 * expected

    # and a diffusive step in r-z conserves the weighted integral
    mesh2 = AMRHierarchy(
        (8, 8),
        ((0.5, 1.0), (0.0, 1.0)),
        periodic=(False, True),
        geometry="cylindrical",
        comm=WORLD,
    )
    mesh2.add_patch(1, ((4, 12), (4, 12)))
    mesh2.allocate_field("u", halo=1)
    for patch in mesh2.local_patches:
        r, z = patch.local_cell_centers(mesh2, "u")
        patch.field("u").local[...] = 1.0 + np.exp(
            -((r - 0.75) ** 2 + (z - 0.5) ** 2) / 0.01
        )
    mesh2.restrict("u")
    before2 = mesh2.integral("u")

    def advance2(level, dt):
        level.update("u", diffusive(mesh2, "u", 0.1), dt)

    stepper2 = TimeStepper(
        mesh2, "u", advance2, dt=0.2 * mesh2.spacing(1)[0] ** 2 / 0.1
    )
    stepper2.run(15)
    assert abs(mesh2.integral("u") - before2) < 1e-13 * before2


def test_mapped_hierarchy_fills_halos_in_time() -> None:
    mesh = AMRHierarchy(
        (8, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        placement="balanced",
        map="annulus",
        comm=WORLD,
    )
    mesh.add_patch(1, ((4, 12), (4, 12)))
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0
    stepper = TimeStepper(
        mesh,
        "u",
        lambda level, dt: [
            patch.field("u").local.__iadd__(dt) for patch in level.patches
        ],
        dt=1.0,
        reflux=False,
    )
    stepper.advance(1.0)
    stepper.fill_patch(1, "u", time=0.25)
    for patch in mesh.local_patches:
        if patch.level == 1:
            array = patch.field("u")
            h = array.layout.halo[0]
            values = np.asarray(array.local_with_halos)
            assert np.allclose(values[h:-h, h:-h], 2.0)
            halo = np.ones(values.shape, dtype=bool)
            halo[h:-h, h:-h] = False
            assert np.allclose(values[halo], 1.25)


# ---------------------------------------------------------------------- #
# Validation, callbacks and errors


def test_the_constructor_checks_its_arguments() -> None:
    mesh = periodic_mesh(8)

    def callback(level, dt):
        return None

    with pytest.raises(ValueError, match="at least one"):
        TimeStepper(mesh, [], callback, dt=0.1)
    with pytest.raises(KeyError, match="no field"):
        TimeStepper(mesh, "missing", callback, dt=0.1)
    with pytest.raises(ValueError, match="twice"):
        TimeStepper(mesh, ["u", "u"], callback, dt=0.1)
    with pytest.raises(ValueError, match="ratio"):
        TimeStepper(mesh, "u", callback, dt=0.1, ratio=1.5)
    with pytest.raises(ValueError, match="ratio"):
        TimeStepper(mesh, "u", callback, dt=0.1, ratio=0)
    with pytest.raises(ValueError, match="interpolation"):
        TimeStepper(mesh, "u", callback, dt=0.1, interpolation="cubic")
    with pytest.raises(KeyError, match="not one of"):
        TimeStepper(mesh, "u", callback, dt=0.1, reflux=["v"])
    mesh.allocate_field("node", centering="node")
    with pytest.raises(ValueError, match="cell-centered"):
        TimeStepper(mesh, "node", callback, dt=0.1)
    stepper = TimeStepper(mesh, "node", callback, dt=0.1, reflux=False)
    assert stepper.reflux_fields == ()
    with pytest.raises(ValueError, match="steps"):
        stepper.run(-1)


def test_an_advance_callback_by_level_is_supported() -> None:
    mesh = periodic_mesh(8)
    fill(mesh, "u", blob)
    seen = []

    def coarse(level, dt):
        seen.append(level.level)
        level.update("u", upwind("u", (1.0, 0.5)), dt)

    def fine(level, dt):
        seen.append(level.level)
        level.update("u", upwind("u", (1.0, 0.5)), dt)

    stepper = TimeStepper(mesh, "u", {0: coarse, 1: fine}, dt=0.01)
    stepper.run(2)
    assert seen.count(0) == 2
    assert seen.count(1) == 4
    other = periodic_mesh(8)
    missing = TimeStepper(other, "u", {0: coarse}, dt=0.01)
    with pytest.raises(KeyError, match="callback for level 1"):
        missing.advance()


def test_unsynchronized_levels_are_refused_after_a_failed_substep() -> None:
    mesh = periodic_mesh(16)
    fill(mesh, "u", blob)

    def fail_in_fine(level, dt):
        if level.level == 1:
            raise RuntimeError("fine callback failed")

    stepper = TimeStepper(mesh, "u", fail_in_fine, dt=0.01)
    with pytest.raises(RuntimeError, match="fine callback failed"):
        stepper.advance()
    with pytest.raises(RuntimeError, match="not synchronized"):
        stepper.advance()
    with pytest.raises(RuntimeError, match="not synchronized"):
        stepper.regrid({})


def test_a_raising_callback_raises_on_every_rank() -> None:
    mesh = periodic_mesh(8)
    fill(mesh, "u", blob)

    def all_raise(level, dt):
        raise ValueError("broken advance")

    stepper = TimeStepper(mesh, "u", all_raise, dt=0.1)
    with pytest.raises(ValueError, match="broken advance"):
        stepper.advance()
    if SIZE > 1:
        mesh2 = periodic_mesh(8)
        fill(mesh2, "u", blob)

        def one_rank(level, dt):
            if RANK == SIZE - 1:
                raise ValueError("one rank only")
            return None

        stepper2 = TimeStepper(mesh2, "u", one_rank, dt=0.1)
        if RANK == SIZE - 1:
            with pytest.raises(ValueError, match="one rank only"):
                stepper2.advance()
        else:
            with pytest.raises(RuntimeError, match="failed on another rank"):
                stepper2.advance()
