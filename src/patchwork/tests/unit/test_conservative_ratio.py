"""Conservative fields and reflux on arbitrary refinement ratios, maps and 3D.

The field is one conservative amount per cell: its restriction is the volume-weighted mean
of the fine cells, its regrid keeps the integral and the bounds, and refluxing its face
fluxes keeps the integral on every mesh. The cases cover ratios 3, a ratio per axis and a
ratio per level on Cartesian, r-z and mapped (annulus, 3D) domains, a one-cell pulse and a
linear field on graded axes.
"""

from __future__ import annotations

import numpy as np
import pytest
from maybempi import MPI

from patchwork import AMRHierarchy, FluxRegister

TURN = 2.0 * np.pi
ANNULUS = ((1.0, 2.0), (0.0, TURN))
ANNULUS3D = ((1.0, 2.0), (0.0, TURN), (0.0, 1.0))
RZ = ((0.0, 1.0), (0.0, 1.0))

CASES = [
    pytest.param((16,), 3, {}, id="1d-r3"),
    pytest.param((16,), [2, 3], {}, id="1d-r2-l2-3"),
    pytest.param((16, 12), 3, {}, id="2d-r3"),
    pytest.param((16, 12), (2, 3), {}, id="2d-r2-3"),
    pytest.param((16, 12), [2, 3], {}, id="2d-r2-l2-3"),
    pytest.param((8, 8, 8), 3, {}, id="3d-r3"),
    pytest.param((8, 8, 8), (2, 3, 2), {}, id="3d-r2-3-2"),
    pytest.param((8, 8, 8), [2, 3], {}, id="3d-r2-l2-3"),
    pytest.param((16, 12), 3, {"geometry": "cylindrical", "bounds": RZ}, id="rz-r3"),
    pytest.param(
        (16, 12),
        (2, 3),
        {"geometry": "cylindrical", "bounds": RZ},
        id="rz-r2-3",
    ),
    pytest.param(
        (16, 12),
        [2, 3],
        {"geometry": "cylindrical", "bounds": RZ},
        id="rz-r2-l2-3",
    ),
    pytest.param(
        (16, 12),
        3,
        {"map": "annulus", "bounds": ANNULUS, "periodic": (False, True)},
        id="annulus-r3",
    ),
    pytest.param(
        (16, 12),
        (2, 3),
        {"map": "annulus", "bounds": ANNULUS, "periodic": (False, True)},
        id="annulus-r2-3",
    ),
    pytest.param(
        (16, 12),
        [2, 3],
        {"map": "annulus", "bounds": ANNULUS, "periodic": (False, True)},
        id="annulus-r2-l2-3",
    ),
    pytest.param(
        (8, 8, 6),
        3,
        {"map": "annulus", "bounds": ANNULUS3D, "periodic": (False, True, False)},
        id="annulus3d-r3",
    ),
    pytest.param(
        (8, 8, 6),
        (2, 3, 2),
        {"map": "annulus", "bounds": ANNULUS3D, "periodic": (False, True, False)},
        id="annulus3d-r2-3-2",
    ),
    pytest.param(
        (8, 8, 6),
        [2, 3],
        {"map": "annulus", "bounds": ANNULUS3D, "periodic": (False, True, False)},
        id="annulus3d-r2-l2-3",
    ),
]


def tag_ball(mesh: AMRHierarchy, levels: int = 2) -> dict[int, np.ndarray]:
    """Cells of the levels around a point off the middle of the logical box."""
    tags = {}
    for level in range(levels):
        points = np.meshgrid(
            *((np.arange(n) + 0.5) / n - 0.45 for n in mesh.level_shape(level)),
            indexing="ij",
        )
        radius = 0.24 / (level + 1)
        tags[level] = sum(x**2 for x in points) < radius**2
    return tags


def two_levels(ratio) -> bool:
    """Whether ``ratio`` has a second level ratio (a list, or shorter than three levels)."""
    return isinstance(ratio, list)


def build(shape, ratio, options, *, conservative: bool = True, levels: int = 2):
    mesh = AMRHierarchy(shape, refinement_ratio=ratio, **options)
    mesh.allocate_field("u", halo=1, conservative=conservative)
    return mesh.regrid(tag_ball(mesh, levels))


def base_integral(mesh: AMRHierarchy, name: str) -> float:
    """The integral of ``name`` over the base cells, after a restriction."""
    total = 0.0
    for patch in mesh.patches_at_level(0):
        if not patch.is_local:
            continue
        array = patch.field(name)
        if not array.layout.split and patch.comm.Get_rank() != 0:
            continue  # a replicated patch: counted on its first rank only
        ranges = [
            patch.box[axis][0] + np.arange(b0, b1)
            for axis, (b0, b1) in enumerate(array.layout.index_bounds)
        ]
        volumes = mesh.cell_volumes(0, *np.ix_(*ranges))
        total += float((np.asarray(array.local) * volumes).sum())
    return float(mesh.comm.allreduce(total, op=MPI.SUM))


@pytest.mark.parametrize(("shape", "ratio", "options"), CASES)
def test_restriction_is_the_volume_weighted_mean_on_every_case(shape, ratio, options):
    levels = 2 if two_levels(ratio) else 1
    mesh = build(shape, ratio, options, levels=levels)
    assert mesh.max_level == levels
    rng = np.random.default_rng(0)
    for patch in mesh.local_patches:
        patch.field("u").local[...] = 1.0 + rng.random(patch.field("u").local.shape)
    before = mesh.integral("u")
    mesh.restrict("u")
    assert base_integral(mesh, "u") == pytest.approx(before, rel=1e-13)


@pytest.mark.parametrize(("shape", "ratio", "options"), CASES)
def test_a_refined_pulse_keeps_its_mass_and_stays_bounded(shape, ratio, options):
    # put a pulse in the middle of the base level and refine around it
    fresh = AMRHierarchy(shape, refinement_ratio=ratio, **options)
    fresh.allocate_field("u", halo=1, conservative=True)
    base = fresh.patches_at_level(0)[0]
    values = np.zeros(shape)
    centre = tuple(n // 2 for n in shape)
    values[centre] = 1.0
    base.field("u").local[...] = values
    before = fresh.integral("u")
    tags = {0: np.zeros(shape, dtype=bool)}
    tags[0][centre] = True
    refined = fresh.regrid(tags)
    assert refined.max_level == 1
    assert refined.integral("u") == pytest.approx(before, rel=1e-13)
    fine = np.concatenate(
        [
            np.asarray(patch.field("u").local).ravel()
            for patch in refined.patches_at_level(1)
            if patch.is_local
        ]
    )
    assert fine.size > 0
    # the pulse's fine values are all 0 or 1, and no new extrema appear
    np.testing.assert_allclose(
        np.minimum(np.abs(fine), np.abs(fine - 1.0)), 0.0, atol=1e-13
    )
    assert np.any(fine > 0.5)


def upwind_walls(mesh: AMRHierarchy, name: str, velocity):
    """First-order upwind fluxes with no flux through non-periodic walls."""

    def fluxes(patch):
        array = patch.field(name)
        u = np.asarray(array.local_with_halos)
        h = array.layout.halo[0]
        sizes = tuple(int(b1 - b0) for b0, b1 in array.layout.index_bounds)
        ndim = mesh.ndim
        level_shape = mesh.level_shape(patch.level)
        out = []
        for axis in range(ndim):
            slices = [
                slice(h - 1, h + n + 1) if a == axis else slice(h, h + n)
                for a, n in enumerate(sizes)
            ]
            rows = u[tuple(slices)]
            v = velocity[axis]
            select = [slice(None)] * ndim
            select[axis] = slice(None, -1) if v > 0 else slice(1, None)
            flux = v * rows[tuple(select)]
            if not mesh.periodic[axis]:
                b0, b1 = array.layout.index_bounds[axis]
                faces = patch.box[axis][0] + np.arange(b0, b1 + 1)
                wall = (faces == 0) | (faces == level_shape[axis])
                if wall.any():
                    shape = [1] * ndim
                    shape[axis] = faces.size
                    flux = flux * (~wall).reshape(shape)
            out.append(flux)
        return tuple(out)

    return fluxes


@pytest.mark.parametrize(("shape", "ratio", "options"), CASES)
def test_advection_with_reflux_conserves_on_every_case(shape, ratio, options):
    levels = 2 if two_levels(ratio) else 1
    errors = {}
    for reflux in (True, False):
        mesh = build(shape, ratio, options, conservative=False, levels=levels)
        rng = np.random.default_rng(2)
        for patch in mesh.local_patches:
            patch.field("u").local[...] = 1.0 + rng.random(patch.field("u").local.shape)
        mesh.restrict("u")
        before = mesh.integral("u")
        velocity = tuple(1.0 - 0.25 * axis for axis in range(len(shape)))
        h = min(mesh.spacing(mesh.max_level))
        dt = 0.25 * h / max(abs(v) for v in velocity)
        register = FluxRegister(mesh)
        flux = upwind_walls(mesh, "u", velocity)
        for _ in range(4):
            mesh.exchange_halos("u")
            register.update("u", flux, dt)
            if reflux:
                register.reflux("u")
            else:
                mesh.restrict("u")
        errors[reflux] = abs(mesh.integral("u") - before) / before
    assert errors[True] < 1e-13
    assert errors[False] > 1e-7


def graded_nodes(n: int, strength: float = 0.6) -> np.ndarray:
    """``n + 1`` nodes of a smoothly graded axis (cells from 0.4 to 1.6 of the mean)."""
    s = np.linspace(0.0, 1.0, n + 1)
    return s - strength * np.sin(2.0 * np.pi * s) / (2.0 * np.pi)


GRADED = [
    pytest.param((16, 12), 2, id="2d-r2"),
    pytest.param((16, 12), 3, id="2d-r3"),
    pytest.param((16, 12), (2, 3), id="2d-r2-3"),
    pytest.param((16, 12), [2, 3], id="2d-r2-l2-3"),
    pytest.param((8, 8, 8), 3, id="3d-r3"),
    pytest.param((8, 8, 8), (2, 3, 2), id="3d-r2-3-2"),
    pytest.param((8, 8, 8), [2, 3], id="3d-r2-l2-3"),
]


@pytest.mark.parametrize(("shape", "ratio"), GRADED)
def test_a_linear_field_is_exact_and_conserved_on_graded_axes(shape, ratio):
    axis_nodes = tuple(graded_nodes(n) for n in shape)
    mesh = AMRHierarchy(shape, axis_nodes=axis_nodes, refinement_ratio=ratio)
    mesh.allocate_field("u", halo=1, conservative=True)
    for patch in mesh.local_patches:
        points = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = 1.0 + sum(
            (axis + 2.0) * value for axis, value in enumerate(points)
        )
    before = mesh.integral("u")
    levels = 2 if two_levels(ratio) else 1
    new = mesh.regrid(tag_ball(mesh, levels))
    assert new.max_level == levels
    assert new.integral("u") == pytest.approx(before, rel=1e-13)
    for patch in new.patches:
        if patch.level == 0:
            continue
        points = patch.local_cell_centers(new, "u")
        exact = 1.0 + sum((axis + 2.0) * value for axis, value in enumerate(points))
        # away from the walls, where the coarse neighbour on one side is missing
        ratio = new.level_ratio(patch.level)
        indices = np.meshgrid(
            *(np.arange(lo, hi) for lo, hi in patch.box), indexing="ij"
        )
        deep = np.ones(patch.shape, dtype=bool)
        for axis, r in enumerate(ratio):
            parent = indices[axis] // r
            count = new.level_shape(patch.level - 1)[axis]
            deep &= (parent >= 1) & (parent <= count - 2)
        assert deep.any()
        np.testing.assert_allclose(
            np.asarray(patch.field("u").local)[deep],
            exact[deep],
            rtol=1e-13,
            atol=1e-13,
        )
