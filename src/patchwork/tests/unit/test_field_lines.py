"""Planes joined along the magnetic field lines: derivative, deposit, gather and kernels."""

from __future__ import annotations

import shutil

import cunumpy as xp
import numpy as np
import pytest
from cunumpy.kernel_testing import emulate_cuda_kernel

from patchwork import (
    AMRHierarchy,
    FieldLines,
    FluxSurfaceMap,
    FluxSurfacePoisson,
    FluxSurfaceTorus,
)
from patchwork.kernels.gather_field_lines import kernel as gather_kernel
from patchwork.kernels.gather_line_gradient import kernel as gradient_kernel
from patchwork.kernels.scatter_field_lines import kernel as scatter_kernel

TURN = 2.0 * np.pi
MAJOR = 3.0


def safety(r):
    """The safety factor of the circles without their aspect ratio."""
    return 1.1 + 1.3 * r**2


def circular(r, z):
    """The field of concentric circles: B_phi = R0 / R, B_theta = r / (q R)."""
    radius = np.hypot(r - MAJOR, z)
    rate = 1.0 / (safety(radius) * r)
    return -z * rate, MAJOR / r, (r - MAJOR) * rate


def circles(ndim: int = 2, surfaces: int = 33, angles: int = 128):
    s = np.linspace(0.2, 1.0, surfaces)[:, None]
    angle = TURN * np.arange(angles) / angles
    plane = FluxSurfaceMap(s[:, 0], MAJOR + s * np.cos(angle), s * np.sin(angle))
    return plane if ndim == 2 else FluxSurfaceTorus(plane)


@pytest.fixture(scope="module")
def mapping() -> FluxSurfaceMap:
    return circles().straight_field_lines(circular)


def iota(s):
    """dtheta/dphi in the straight angle: R0 sqrt(1 - eps^2) / (q R0)."""
    return np.sqrt(1.0 - (s / MAJOR) ** 2) / safety(s)


def grids(lines: FieldLines):
    """The nodes' phi, s and theta, and the middles between the planes."""
    planes, surfaces, angles = lines.shape
    phi = lines.cell_size[2] * np.arange(planes)[:, None, None]
    s = np.linspace(0.2, 1.0, surfaces)[None, :, None]
    theta = lines.cell_size[1] * np.arange(angles)[None, None, :]
    return phi, s, theta


def markers(count: int, seed: int = 0) -> np.ndarray:
    """Random markers over many turns; the first on planes, seams and end surfaces."""
    rng = np.random.default_rng(seed)
    found = np.stack(
        [
            rng.uniform(0.2, 1.0, count),
            rng.uniform(-9.0, 9.0, count),
            rng.uniform(-9.0, 9.0, count),
        ]
    )
    special = np.array(
        [
            [0.5, 0.3, 0.0],
            [0.5, 0.3, TURN],
            [0.5, 0.3, TURN / 4],
            [0.2, 0.0, 1.0],
            [1.0, TURN, 1.0],
            [0.6, -1e-17, -1e-17],
            [0.6, 0.0, np.nextafter(TURN, 0.0)],
        ]
    ).T
    found[:, : special.shape[1]] = special
    return found


# The map ------------------------------------------------------------------------------#
def test_the_straight_angle_of_circles_is_the_known_one(mapping) -> None:
    s, angle = np.meshgrid(np.linspace(0.2, 1.0, 11), TURN * np.arange(40) / 40)
    pitch, turning = mapping.field_line_pitch(circular, s, angle)
    np.testing.assert_allclose(pitch, iota(s), rtol=5e-6)
    r, z = mapping.physical((s, angle))
    np.testing.assert_allclose(np.hypot(r - MAJOR, z), s, rtol=1e-6)
    polar = np.arctan2(z, r - MAJOR)
    ratio = np.sqrt((1.0 - s / MAJOR) / (1.0 + s / MAJOR))
    straight = 2.0 * np.arctan(ratio * np.tan(0.5 * polar))
    gap = (straight - angle + np.pi) % TURN - np.pi
    assert np.abs(gap).max() < 2e-6
    strength = np.sqrt(sum(b * b for b in circular(r, z)))
    np.testing.assert_allclose(turning, MAJOR / r**2 / strength, rtol=1e-12)


def test_the_pitch_keeps_its_sign_and_the_map_its_dimension() -> None:
    def reversed_plane(r, z):
        b = circular(r, z)
        return -b[0], b[1], -b[2]

    given = circles(3, 9, 64).straight_field_lines(reversed_plane)
    assert given.ndim == 3
    lines = FieldLines(given, (8, 32, 4), reversed_plane)
    np.testing.assert_allclose(lines.pitch, -iota(np.linspace(0.2, 1, 9)), rtol=1e-3)
    flat = FieldLines(circles().straight_field_lines(circular), (8, 32, 4), circular)
    np.testing.assert_allclose(lines.volumes, flat.volumes, rtol=1e-3)
    exact = TURN**2 / 2 * MAJOR * (1.0 - 0.2**2)
    assert 4 * flat.volumes.sum() == pytest.approx(exact, rel=1e-2)
    assert "4 planes of 9 x 32" in repr(flat)


# The derivative -----------------------------------------------------------------------#
def test_a_function_constant_along_the_field_has_no_derivative(mapping) -> None:
    lines = FieldLines(mapping, (32, 256, 8), circular)
    phi, s, theta = grids(lines)
    mode = 12
    # with the shear it does not close after a turn: the last pair of planes is left out
    values = np.cos(mode * (theta - iota(s) * phi))
    along = lines.derivative(values)[:-1]
    across = mode / 1.0  # the smallest m / r
    assert np.abs(along).max() < 1e-3 * across
    assert np.abs(along).max() > 0.0
    # differences between nodes of the same angle do not see that it is constant
    naive = np.diff(values, axis=0) / lines.cell_size[2] / MAJOR
    assert np.abs(naive).max() > 0.02 * across


def test_the_derivative_is_second_order_in_the_planes(mapping) -> None:
    errors = []
    for planes in (8, 16, 32):
        lines = FieldLines(mapping, (16, 512, planes), circular)
        phi, s, theta = grids(lines)
        found = lines.derivative(np.sin(3 * theta - 2 * phi) * s)
        middle = phi + 0.5 * lines.cell_size[2]
        exact = (3 * iota(s) - 2) * np.cos(3 * theta - 2 * middle) * s
        r, z = mapping.physical((s[0], theta[0]))
        exact = exact * MAJOR / r**2 / np.sqrt(sum(b * b for b in circular(r, z)))
        errors.append(np.abs(found - exact).max())
    orders = np.log2(np.array(errors[:-1]) / errors[1:])
    assert orders.min() > 1.9, (errors, orders)


def test_the_transpose_of_the_derivative(mapping) -> None:
    lines = FieldLines(mapping, (6, 16, 5), circular, wedge=2)
    rng = np.random.default_rng(1)
    f, g = rng.normal(size=(2, *lines.shape))
    ahead = np.sum(g * lines.derivative(f))
    back = np.sum(f * lines.derivative_transpose(g))
    scale = np.abs(g * lines.derivative(f)).sum()
    assert abs(ahead - back) < 1e-13 * scale
    # a constant has no derivative, so the transpose has no net source on any surface
    source = lines.derivative_transpose(lines.volumes * lines.derivative(f))
    assert np.abs(source.sum(axis=(0, 2))).max() < 1e-13 * np.abs(source).sum()
    assert np.sum(f * source) > 0.0


# Markers ------------------------------------------------------------------------------#
@pytest.mark.parametrize("wedge", [1, 3])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_deposit_keeps_the_charge_and_is_the_transpose_of_gather(
    mapping, degree, wedge
) -> None:
    lines = FieldLines(mapping, (8, 24, 4), circular, degree=degree, wedge=wedge)
    where = markers(3000)
    rng = np.random.default_rng(2)
    charges, values = rng.normal(size=3000), rng.normal(size=lines.shape)
    found = lines.deposit(*where, charges=charges)
    assert found.shape == lines.shape
    assert abs(found.sum() - charges.sum()) < 1e-12 * np.abs(charges).sum()
    ones = lines.deposit(*where, charges=1.0)
    assert ones.sum() == pytest.approx(3000.0, rel=1e-12)
    gathered = lines.gather(values, *where)
    scale = np.abs(charges * gathered).sum()
    assert abs(np.sum(values * found) - np.sum(charges * gathered)) < 1e-11 * scale
    # every special marker alone: on a plane, on both seams, on the end surfaces
    for point in where.T[:7]:
        assert lines.deposit(*point, charges=2.0).sum() == pytest.approx(2, rel=1e-13)


def test_a_marker_on_a_plane_goes_to_that_plane_alone(mapping) -> None:
    lines = FieldLines(mapping, (8, 24, 4), circular, degree=1)
    charge = lines.deposit(0.4, lines.cell_size[1] * 5, TURN / 4, charges=1.0)
    assert charge[1, 2, 5] == pytest.approx(1.0, abs=1e-12)
    assert np.abs(np.delete(charge, 1, axis=0)).max() < 1e-12
    # the seam of both angles: the first node, from both sides
    for turns in (0, 1, -3):
        charge = lines.deposit(0.4, turns * TURN, turns * TURN, charges=1.0)
        assert charge[0, 2, 0] == pytest.approx(1.0, abs=1e-12)


def test_markers_beyond_an_end_surface_are_taken_on_it(mapping) -> None:
    lines = FieldLines(mapping, (8, 24, 4), circular)
    values = np.random.default_rng(3).normal(size=lines.shape)
    for outside, end in ((1.3, 1.0), (0.05, 0.2)):
        assert lines.gather(values, outside, 1.0, 2.0) == pytest.approx(
            lines.gather(values, end, 1.0, 2.0), rel=1e-12
        )
        charge = lines.deposit(outside, 1.0, 2.0, charges=1.0)
        assert charge.sum() == pytest.approx(1.0, rel=1e-13)


@pytest.mark.parametrize("degree", [2, 3])
def test_the_gradient_is_that_of_the_interpolated_field(mapping, degree) -> None:
    lines = FieldLines(mapping, (8, 24, 5), circular, degree=degree)
    values = np.random.default_rng(4).normal(size=lines.shape)
    where = markers(400)[:, 7:]
    step = 1e-6
    # away from the planes, where the slope along B jumps
    phase = (where[2] / lines.cell_size[2]) % 1.0
    where = where[:, (phase > 0.01) & (phase < 0.99)]
    where[0] = np.clip(where[0], 0.21, 0.99)
    found = lines.gather_gradient(values, *where)
    for axis in range(3):
        shift = np.zeros((3, 1))
        shift[axis] = step
        ahead = lines.gather(values, *(where + shift))
        slope = (ahead - lines.gather(values, *(where - shift))) / (2.0 * step)
        np.testing.assert_allclose(found[axis], slope, atol=2e-6 * np.abs(found).max())


def test_a_twisted_structure_needs_few_planes(mapping) -> None:
    """Gather and gradient of a function constant along B, between 6 planes."""
    lines = FieldLines(mapping, (64, 256, 6), circular)
    phi, s, theta = grids(lines)
    mode = 10
    values = np.cos(mode * (theta - iota(s) * phi))
    where = markers(2000)[:, 7:]
    where[1:] %= TURN
    where[0] = 0.3 + 0.75 * (where[0] - 0.2)  # off the folded end surfaces
    where[2] *= 5.0 / 6.0  # not between the last plane and the first
    phase = mode * (where[1] - iota(where[0]) * where[2])
    found = lines.gather(values, *where)
    # the splines smooth by (k h)^2 / 6; far along the sheared lines k_s h_s reaches 0.5
    np.testing.assert_allclose(found, np.cos(phase), atol=0.05)
    slope = lines.gather_gradient(values, *where)
    assert np.abs(slope[1] + mode * np.sin(phase)).max() < 0.05 * mode
    along = slope[2] + iota(where[0]) * slope[1]
    assert np.abs(along).max() < 2e-3 * mode


def test_a_quiet_deposit_gives_the_density(mapping) -> None:
    """Markers on a fine regular grid with the weights of a density: charge over volume."""
    lines = FieldLines(mapping, (16, 64, 8), circular, degree=1)
    s = 0.2 + 0.8 * (np.arange(64) + 0.5) / 64
    angle = TURN * (np.arange(192) + 0.5) / 192
    turn = TURN * (np.arange(24) + 0.5) / 24
    s, angle, turn = (a.ravel() for a in np.meshgrid(s, angle, turn, indexing="ij"))
    measure = mapping.det((s, angle)) * mapping.physical((s, angle))[0]
    measure *= 0.8 / 64 * TURN / 192 * TURN / 24

    def density(label, theta, phi):
        return 2.0 + np.cos(2 * theta - phi) * label

    charge = lines.deposit(s, angle, turn, charges=measure * density(s, angle, turn))
    found = (charge / lines.volumes)[:, 1:-1]
    phi, label, theta = grids(lines)
    exact = density(label, theta, phi)[:, 1:-1]
    np.testing.assert_allclose(found, exact, atol=0.06)


def test_a_plane_is_the_mesh_of_the_field_equation(mapping) -> None:
    lines = FieldLines(mapping, (16, 32, 4), circular)
    mesh = AMRHierarchy(
        (16, 32), mapping.bounds, periodic=mapping.periodic, map=mapping
    )
    solver = FluxSurfacePoisson(mesh, coefficient=1.0, reaction=1.0)
    index = tuple(solver.nodes.lattice.T)
    ring = 4 * lines.volumes[index]
    np.testing.assert_allclose(ring, solver.volumes, rtol=5e-3)


@pytest.mark.parametrize("shape", [(0,), (1, 0)])
def test_without_markers(mapping, shape) -> None:
    lines = FieldLines(mapping, (8, 24, 4), circular)
    none = np.zeros(shape[-1:])
    assert not lines.deposit(none, none, none, charges=none).any()
    values = np.ones(lines.shape)
    assert lines.gather(values, none, none, none).shape == (0,)
    assert lines.gather_gradient(values, none, none, none).shape == (3, 0)


# The kernels --------------------------------------------------------------------------#
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_every_version_of_the_kernels_agrees(mapping, dtype, degree) -> None:
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    lines = FieldLines(mapping, (8, 24, 4), circular)
    count = 25000  # enough for the threads of every kernel
    where = np.ascontiguousarray(markers(count).astype(dtype))
    rng = np.random.default_rng(5)
    charges = rng.normal(size=count).astype(dtype)
    charges[::7] = 0.0
    values = rng.normal(size=lines.shape)
    last = lines.kernel_arguments(where)

    def run(kernel, version, *arguments):
        if version == "cuda":
            compiled = kernel.cuda_kernel.instantiate(Real=dtype)
            emulate_cuda_kernel(compiled, *arguments, n_threads=count)
        else:
            host = kernel.host_kernel.kernel
            assert host.available(version), host.errors
            host.get(version)(*arguments)

    # single precision: the angle after 9 / (2 pi / 24) cells keeps 5 digits, and its error
    # is multiplied by the slope of a random field
    tolerance = 1e-12 if dtype is np.float64 else 2e-4
    found = {}
    for version in ("numpy", "cpp", "cuda"):
        total = np.zeros(lines.shape)
        run(scatter_kernel, version, where, charges, total, *last)
        value = np.zeros(count, dtype)
        run(gather_kernel, version, where, values, value, *last)
        slope = np.zeros((3, count), dtype)
        run(gradient_kernel, version, where, values, slope, *last)
        found[version] = total, value, slope
    for version in ("cpp", "cuda"):
        for name, one, two in zip(
            ("deposit", "gather", "gradient"),
            found["numpy"],
            found[version],
            strict=True,
        ):
            if name == "gradient" and degree == 1:
                # its slope jumps at the nodes: round-off chooses the side there
                close = np.isclose(one, two, atol=tolerance * np.abs(one).max(), rtol=0)
                assert np.mean(close.all(axis=0)) > 0.999, version
                continue
            np.testing.assert_allclose(
                two, one, atol=tolerance * np.abs(one).max(), rtol=0, err_msg=version
            )


def test_the_compiled_kernels_run_and_numpy_replaces_them(mapping) -> None:
    lines = FieldLines(mapping, (8, 24, 4), circular)
    where = markers(500)
    values = np.random.default_rng(6).normal(size=lines.shape)
    slope = lines.gather_gradient(values, *where)
    if shutil.which("c++") is not None:
        for kernel in (scatter_kernel, gather_kernel, gradient_kernel):
            assert kernel.host_kernel.kernel.selected() == "cpp"
    with xp.kernels.use_host_kernel_implementation("numpy"):
        plain = lines.gather_gradient(values, *where)
    np.testing.assert_allclose(plain, slope, atol=1e-11)
    single = [p.astype(np.float32) for p in where]
    assert lines.gather(values, *single).dtype == np.float32


# Refusals -----------------------------------------------------------------------------#
@pytest.mark.parametrize(
    ("cells", "options", "message"),
    [
        ((8, 24, 1), {}, "at least 3 planes, got 1"),
        ((8, 24, 2), {}, "at least 3 planes, got 2"),
        ((8, 24), {}, "planes"),
        ((0, 24, 4), {}, "1 cell across"),
        ((8, 3, 4), {}, "4 around"),
        ((8, 24, 4), {"degree": 4}, "degree 1, 2 or 3"),
        ((8, 24, 4), {"wedge": 0}, "wedge"),
    ],
)
def test_refused_planes(mapping, cells, options, message) -> None:
    with pytest.raises(ValueError, match=message):
        FieldLines(mapping, cells, circular, **options)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        (lambda r, z: (-z, 0.0, r - MAJOR), "no toroidal part"),
        (lambda r, z: (-z, z, r - MAJOR), "no toroidal part"),
        (lambda r, z: (0.1, 1.0, 0.0), "crosses the surfaces"),
        (lambda r, z: (np.nan, 1.0, 0.0), "finite"),
        (lambda r, z: (0.0, 1.0), "components"),
    ],
)
def test_refused_fields(mapping, field, message) -> None:
    with pytest.raises(ValueError, match=message):
        FieldLines(mapping, (8, 24, 4), field)


def test_a_map_without_a_straight_angle_is_refused() -> None:
    with pytest.raises(ValueError, match="straight_field_lines"):
        FieldLines(circles(), (8, 24, 4), circular)
    with pytest.raises(ValueError, match="vanishes on a surface"):
        circles().straight_field_lines(lambda r, z: (0.0 * r, 1.0 / r, 0.0 * r))


def test_refused_markers_and_values(mapping) -> None:
    lines = FieldLines(mapping, (2, 24, 4), circular)
    with pytest.raises(ValueError, match="s, theta, phi"):
        lines.deposit(0.5, 0.0, charges=1.0)
    with pytest.raises(ValueError, match="one charge or 2"):
        lines.deposit(np.ones(2), 0.0, 0.0, charges=np.ones(3))
    with pytest.raises(ValueError, match="shape"):
        lines.derivative(np.ones((4, 2, 24)))
