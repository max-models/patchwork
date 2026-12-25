"""The field on the faces of a grid from the circulation of its vector potential."""

from __future__ import annotations

import cunumpy as xp
import numpy as np
import pytest

from patchwork import BlockGrid, FaceField, splines

EPS = np.finfo(float).eps


class Waves:
    """``A = sum_m a_m cos(k_m . x + p_m)`` and its curl, three components of each."""

    def __init__(self, ndim: int) -> None:
        self.k = np.array([[1.0, 2.0, -1.5], [-2.0, 0.7, 1.1], [0.4, -1.3, 2.3]])
        self.k[:, ndim:] = 0.0
        self.a = np.array([[1.0, -0.6, 0.8], [0.5, 1.2, -0.9], [-0.7, 0.4, 1.1]])
        self.phase = np.array([0.3, 1.9, 4.0])

    def _angles(self, points):
        return self.k[:, : len(points)] @ points + self.phase[:, None]

    def potential(self, points):
        return self.a.T @ np.cos(self._angles(points))

    def curl(self, points):
        return -np.cross(self.k, self.a).T @ np.sin(self._angles(points))

    def face_mean(self, normal, centres, widths):
        """The mean of the curl over faces: every wave at the centre times its sincs."""
        damping = np.ones((3, centres.shape[1]))
        for axis, width in enumerate(widths):
            if axis != normal:
                damping *= np.sinc(self.k[:, axis, None] * width / (2 * np.pi))
        waves = -np.cross(self.k, self.a)[:, normal]
        return waves @ (damping * np.sin(self._angles(centres)))


def grid(ndim, graded, refine=1):
    """Axes with other lengths, numbers of cells and spacings, off the origin."""
    axes = []
    for cells, lower, length in [(6, -0.4, 1.0), (8, 0.3, 1.7), (5, 1.1, 0.8)][:ndim]:
        s = np.linspace(0.0, 1.0, cells * refine + 1)
        if graded:
            s = (np.exp(1.5 * s) - 1.0) / (np.exp(1.5) - 1.0)
        axes.append(lower + length * s)
    return axes


def on_faces(field, normal):
    """The middles of the faces normal to ``normal``, ``(ndim, n)``."""
    centres = np.meshgrid(*field.centres(normal), indexing="ij")
    return np.stack([c.ravel() for c in centres])


def net_outflow(values, points):
    """The divergence on every cell of a bounded grid, by its definition, cell by cell."""
    shape = tuple(p.size - 1 for p in points)
    result = np.zeros(shape)
    for cell in np.ndindex(shape):
        for axis, p in enumerate(points):
            upper = list(cell)
            upper[axis] += 1
            width = p[upper[axis]] - p[cell[axis]]
            result[cell] += (values[(*upper, axis)] - values[(*cell, axis)]) / width
    return result


def round_off(points, largest):
    """The round-off of the divergence: eps max|A| times the sum of 1/(h_a h_b) of a cell."""
    inverse = np.meshgrid(*(1 / np.diff(p) for p in points), indexing="ij")
    return 100 * EPS * largest * (sum(inverse) ** 2 - sum(i**2 for i in inverse)).max()


@pytest.mark.parametrize("quadrature_points", [1, 4])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_no_flux_out_of_any_cell(ndim, graded, quadrature_points):
    axes = grid(ndim, graded)
    field = FaceField.from_vector_potential(
        Waves(ndim).potential, axes, quadrature_points=quadrature_points
    )
    bound = round_off(axes, 3.0)
    assert bound < 1e-9
    assert np.abs(net_outflow(field.values, axes)).max() < bound
    assert np.abs(field.divergence()).max() < bound


def test_the_divergence_is_that_of_its_definition():
    """On values that have a divergence, bounded and periodic."""
    axes = grid(3, True)
    field = FaceField.from_vector_potential(Waves(3).potential, axes)
    values = np.random.default_rng(3).random(field.values.shape)
    field = FaceField(values, field.lines)
    expected = net_outflow(values, axes)
    np.testing.assert_allclose(field.divergence(), expected, rtol=1e-12)

    periodic = FaceField.from_vector_potential(np.zeros_like, axes, (1.5, None, None))
    values = np.random.default_rng(4).random(periodic.values.shape)
    periodic = FaceField(values, periodic.lines)
    wrapped = np.concatenate([values, values[:1]])
    points = [np.append(axes[0], axes[0][0] + 1.5), *axes[1:]]
    np.testing.assert_allclose(
        periodic.divergence(), net_outflow(wrapped, points), rtol=1e-12
    )


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_values_are_the_means_over_the_faces(ndim, graded):
    """Stokes: exact but for the quadrature along the edges, on every face."""
    waves, axes = Waves(ndim), grid(ndim, graded)
    field = FaceField.from_vector_potential(waves.potential, axes, quadrature_points=10)
    for normal in range(3):
        widths = [
            np.zeros(p.size) if axis == normal else np.diff(p)
            for axis, p in enumerate(axes)
        ]
        widths = np.stack([w.ravel() for w in np.meshgrid(*widths, indexing="ij")])
        expected = waves.face_mean(normal, on_faces(field, normal), widths)
        np.testing.assert_allclose(
            field.component(normal).ravel(), expected, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("ndim", [2, 3])
def test_second_order_at_the_middle_of_the_faces(ndim, graded):
    waves = Waves(ndim)
    errors = np.zeros((3, 3))
    for level, refine in enumerate((1, 2, 4)):
        field = FaceField.from_vector_potential(
            waves.potential, grid(ndim, graded, refine)
        )
        for normal in range(3):
            exact = waves.curl(on_faces(field, normal))[normal]
            error = np.abs(field.component(normal).ravel() - exact).max()
            errors[level, normal] = error
    orders = np.log2(errors[:-1] / errors[1:])
    assert (np.abs(orders[-1] - 2.0) < 0.15).all(), orders


def test_the_missing_faces_are_zero():
    axes = grid(3, False)
    values = FaceField.from_vector_potential(Waves(3).potential, axes).values
    assert values.shape == (7, 9, 6, 3)
    for normal in range(3):
        for axis in range(3):
            last = values[..., normal].take(-1, axis=axis)
            assert (last != 0).any() == (axis == normal)


def test_the_face_weighting_gathers_the_values_of_the_faces():
    """`fluxes` has the layout of `Splines.faces`: its gather over the area is the field."""
    axes = grid(3, False)
    field = FaceField.from_vector_potential(Waves(3).potential, axes)
    spacing = [p[1] - p[0] for p in axes]
    block = BlockGrid.from_geometry([p[0] for p in axes], spacing, (7, 9, 6))
    for normal in range(3):
        positions = on_faces(field, normal)
        gathered = np.zeros_like(positions)
        splines(1).faces.gather_block(positions, field.fluxes, gathered, block)
        area = np.prod(spacing) / spacing[normal]
        np.testing.assert_allclose(
            gathered[normal] / area, field.component(normal).ravel(), rtol=1e-11
        )


def test_the_fluxes_are_the_values_times_the_areas_of_graded_cells():
    axes = grid(3, True)
    field = FaceField.from_vector_potential(Waves(3).potential, axes)
    dx, dy, dz = (np.diff(p) for p in axes)
    v, f = field.values, field.fluxes
    np.testing.assert_allclose(f[3, 2, 1, 0], v[3, 2, 1, 0] * dy[2] * dz[1], rtol=1e-14)
    np.testing.assert_allclose(f[3, 2, 1, 1], v[3, 2, 1, 1] * dx[3] * dz[1], rtol=1e-14)
    np.testing.assert_allclose(f[3, 2, 1, 2], v[3, 2, 1, 2] * dx[3] * dy[2], rtol=1e-14)
    flat = FaceField.from_vector_potential(Waves(2).potential, axes[:2])
    v, f = flat.values, flat.fluxes
    np.testing.assert_allclose(f[3, 2, 0], v[3, 2, 0] * dy[2], rtol=1e-14)
    np.testing.assert_allclose(f[3, 2, 2], v[3, 2, 2] * dx[3] * dy[2], rtol=1e-14)


def test_a_table_interpolated_from_the_nodes_has_a_divergence():
    """The reason for the faces: B tabulated on the same nodes, 16 cells per wavelength."""
    s = np.linspace(0.0, 1.0, 17)

    def angles(points):
        x, y, z = np.pi * points
        return y + 2 * z, z + 2 * x, x + 2 * y

    def potential(points):
        return np.stack([np.sin(angle) for angle in angles(points)]) / np.pi

    def curl(points):
        a, b, c = (np.cos(angle) for angle in angles(points))
        return np.stack([2 * c - b, 2 * a - c, 2 * b - a])

    nodes = np.stack([c.ravel() for c in np.meshgrid(s, s, s, indexing="ij")])
    # the curl is that of the potential, by central differences
    step = 1e-5 * np.eye(3)[:, :, None]
    slope = [(potential(nodes + d) - potential(nodes - d)) / 2e-5 for d in step]
    for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        np.testing.assert_allclose(
            curl(nodes)[i], slope[j][k] - slope[k][j], rtol=0, atol=1e-8
        )
    table = np.moveaxis(curl(nodes).reshape(3, 17, 17, 17), 0, -1)
    # the net flux of the trilinear field: the mean of the corners on every face
    faces = np.zeros_like(table)
    cells = slice(0, 16)
    for a in range(3):
        mean = table[..., a]
        for axis in range(3):
            if axis != a:
                mean = 0.5 * (mean + np.roll(mean, -1, axis=axis))
        inside = tuple(slice(None) if axis == a else cells for axis in range(3))
        faces[(*inside, a)] = mean[inside]
    tabulated = np.abs(net_outflow(faces, (s, s, s))).max()
    field = FaceField.from_vector_potential(potential, (s, s, s))
    ours = np.abs(net_outflow(field.values, (s, s, s))).max()
    strength = np.abs(table).max()
    assert tabulated > 1e-3 * strength
    assert ours < 1e-10 * tabulated


def periodic_waves(points):
    """A potential of period 1 along x and 2 along y."""
    x, y = 2 * np.pi * points[0], np.pi * points[1]
    z = points[2] if len(points) == 3 else 0.0 * x
    return np.stack([np.cos(y + z), np.sin(x - y), np.cos(x + 2 * y) * (1 + z)])


@pytest.mark.parametrize("periods", [(1.0, None), (None, 2.0), (1.0, 2.0)])
@pytest.mark.parametrize("ndim", [2, 3])
def test_a_periodic_axis_is_the_bounded_grid_with_its_seam_closed(ndim, periods):
    axes = [np.array([0.1, 0.3, 0.4, 0.8]), np.linspace(0.0, 1.8, 7), grid(3, 1)[2]]
    axes = axes[:ndim]
    periods = (*periods, None)[:ndim]
    field = FaceField.from_vector_potential(periodic_waves, axes, periods)
    closed = [
        p if period is None else np.append(p, p[0] + period)
        for p, period in zip(axes, periods, strict=True)
    ]
    bounded = FaceField.from_vector_potential(periodic_waves, closed)
    assert field.num_cells == bounded.num_cells
    assert field.values.shape == (*(p.size for p in axes), 3)
    kept = tuple(slice(p.size) for p in axes)
    np.testing.assert_allclose(field.values, bounded.values[kept], rtol=0, atol=1e-13)
    assert np.abs(field.divergence()).max() < round_off(closed, 3.0)


@pytest.mark.parametrize("quadrature_points", [1, 4, 8])
@pytest.mark.parametrize("ndim", [2, 3])
def test_a_periodic_field_whose_edge_integrals_cancel(ndim, quadrature_points):
    """One cell across a whole wave: the integrals are round-off, A is not."""

    def potential(points):
        x, y = 2 * np.pi * points[:2]
        zero = 0.0 * x
        height = 1 + points[2] if ndim == 3 else 1.0
        return np.stack([zero, np.sin(y) * np.cos(x + 0.7) * height, zero])

    for start in np.linspace(0.0, 0.9, 10):
        axes = [np.linspace(0.0, 0.9, 10) + start, [start], np.linspace(0.0, 1.0, 4)]
        field = FaceField.from_vector_potential(
            potential, axes[:ndim], (1.0, 1.0, None)[:ndim], quadrature_points
        )
        assert np.isfinite(field.values).all()


def test_a_periodic_field_with_one_component_at_round_off():
    """B_x is the slope of an A_z of round-off, next to A_x and A_y of order one."""

    def potential(points):
        x, y = 2 * np.pi * points
        noise = 1e-16 * np.sin(1e3 * (points[0] + 3 * points[1]))
        return np.stack([np.cos(y), np.sin(x), noise])

    axes = (np.linspace(0.0, 0.9, 10), np.linspace(0.0, 1.0, 9))
    field = FaceField.from_vector_potential(potential, axes, (1.0, None))
    assert np.abs(field.values[..., 0]).max() < 1e-14


@pytest.mark.parametrize("place", ["everywhere", "nodes", "first point", "last point"])
@pytest.mark.parametrize("ndim", [2, 3])
def test_how_far_the_two_sides_of_a_seam_may_differ(ndim, place):
    """1e-12 of max|A| (1 / h_b + 1 / h_c), with max|A| over all components and points.

    The largest A is an A_x, which B_x does not contain, at every point, only on the
    nodes of x (never on an edge along x) or only at the first or last point of the quadrature.
    """
    axes = [np.linspace(0.0, 0.75, 4), np.linspace(0.0, 1.0, 5), np.linspace(0, 2, 5)]
    allowed = 1e-12 * 3.0 * (4.0 if ndim == 2 else 4.0 + 2.0)

    def field_with(jump):  # B_x is larger by ``jump`` on the far side of the seam
        def potential(points):
            values = np.zeros((3, points.shape[1]))
            within = points[0] / 0.25 % 1.0
            values[0] = (
                -3.0
                * {
                    "everywhere": within >= 0.0,
                    "nodes": within == 0.0,
                    "first point": (within > 0.0) & (within < 0.2),
                    "last point": within > 0.8,
                }[place]
            )
            values[2] = jump * points[1] * (points[0] >= 1.0)
            return values

        periods = (1.0, None, None)[:ndim]
        return FaceField.from_vector_potential(potential, axes[:ndim], periods)

    field_with(0.95 * allowed)
    with pytest.raises(ValueError, match="not periodic along axis 0"):
        field_with(1.05 * allowed)


def test_a_uniform_field_in_a_periodic_box():
    def potential(points):
        x, y, z = points
        return np.stack([0.5 * z, 0.3 * x, 0.2 * y])

    axes = [np.linspace(0.0, 0.9, 10), np.linspace(0.0, 1.5, 6), [0.0, 0.2]]
    field = FaceField.from_vector_potential(potential, axes, (1.0, 1.8, 0.7))
    np.testing.assert_allclose(field.values[..., 0], 0.2, rtol=1e-12)
    np.testing.assert_allclose(field.values[..., 1], 0.5, rtol=1e-12)
    np.testing.assert_allclose(field.values[..., 2], 0.3, rtol=1e-12)


@pytest.mark.parametrize("offset", [0.0, 5.0])
def test_a_uniform_field_through_a_periodic_plane(offset):
    """Its potential is not periodic, the field is; a constant in A does not matter."""

    def potential(points):
        zero = np.zeros(points.shape[1])
        return np.stack([zero, 0.3 * points[0], zero]) + offset

    axes = (np.linspace(0.0, 0.9, 10), np.linspace(0.0, 1.5, 6))
    field = FaceField.from_vector_potential(potential, axes, (1.0, 1.8))
    np.testing.assert_allclose(field.values[..., 2], 0.3, rtol=1e-12)
    np.testing.assert_allclose(field.values[..., :2], 0.0, atol=1e-13)


def test_a_field_that_is_not_periodic_is_refused():
    axes = [np.linspace(0.0, 0.9, 10), np.linspace(0.0, 1.0, 6), np.arange(3.0)]
    for ndim, axis in [(2, 0), (3, 0), (3, 1), (3, 2)]:
        periods = [None] * ndim
        periods[axis] = 5.0
        with pytest.raises(ValueError, match=f"not periodic along axis {axis}"):
            FaceField.from_vector_potential(Waves(ndim).potential, axes[:ndim], periods)

    def almost(points):  # B_x differs by 1e-9 of max|A| / h between the two sides
        potential = periodic_waves(points)
        potential[2] += 1e-9 * (points[0] >= 1.0) * points[1]
        return potential

    with pytest.raises(ValueError, match="not periodic along axis 0"):
        FaceField.from_vector_potential(almost, axes[:2], (1.0, None))


def test_one_cell_per_axis():
    """The circulation around the faces of one cell, also of a cell that is its own neighbour."""

    def potential(points):
        x, y, z = points
        return np.stack([2.0 * y, 3.0 * z, 5.0 * x])

    axes = ([0.0, 0.5], [1.0, 3.0], [0.0, 4.0])
    field = FaceField.from_vector_potential(potential, axes)
    for normal, expected in enumerate((-3.0, -5.0, -2.0)):
        np.testing.assert_allclose(field.component(normal), expected, rtol=1e-13)
    assert field.divergence().shape == (1, 1, 1)
    loop = FaceField.from_vector_potential(
        periodic_waves, ([0.2], [0.0, 1.0]), (1.0, None)
    )
    assert loop.values.shape == (1, 2, 3)
    np.testing.assert_allclose(loop.divergence(), 0.0, atol=1e-13)


def test_no_potential_no_field():
    axes = grid(3, True)
    field = FaceField.from_vector_potential(np.zeros_like, axes, (1.5, None, None))
    assert (field.values == 0.0).all()


def test_a_constant_in_the_potential_changes_round_off_only():
    waves, axes = Waves(3), grid(3, True)
    field = FaceField.from_vector_potential(waves.potential, axes)
    shifted = FaceField.from_vector_potential(lambda p: waves.potential(p) + 1e3, axes)
    difference = np.abs(shifted.values - field.values).max()
    assert difference < 10 * EPS * 1e3 / min(np.diff(p).min() for p in axes)


@pytest.mark.parametrize("scale", [1e-9, 1e9])
def test_the_unit_of_length_does_not_matter(scale):
    waves = Waves(3)
    field = FaceField.from_vector_potential(waves.potential, grid(3, True))
    scaled = FaceField.from_vector_potential(
        lambda p: scale * waves.potential(p / scale),
        [scale * p for p in grid(3, True)],
    )
    np.testing.assert_allclose(scaled.values, field.values, rtol=0, atol=1e-12)


def test_float32_nodes_and_potential():
    """Each edge has one value, so the divergence stays at the round-off of float64."""
    waves = Waves(3)
    axes = [p.astype(np.float32) for p in grid(3, True)]

    def single(points):
        assert points.dtype == np.float64
        return waves.potential(points).astype(np.float32)

    field = FaceField.from_vector_potential(single, axes)
    assert field.values.dtype == np.float64
    points = [p.astype(float) for p in axes]
    assert np.abs(net_outflow(field.values, points)).max() < round_off(points, 3.0)
    double = FaceField.from_vector_potential(waves.potential, points)
    np.testing.assert_allclose(field.values, double.values, rtol=0, atol=1e-4)


def test_two_blocks_have_the_faces_of_the_whole_grid():
    """A rank passes the nodes of its own block: the shared faces agree."""
    waves, axes = Waves(3), grid(3, True)
    whole = FaceField.from_vector_potential(waves.potential, axes)
    for block in (slice(0, 4), slice(3, 7)):
        part = FaceField.from_vector_potential(
            waves.potential, (axes[0][block], *axes[1:])
        )
        np.testing.assert_allclose(
            part.component(0), whole.component(0)[block], rtol=0, atol=1e-13
        )
        cells = slice(block.start, block.stop - 1)
        for normal in (1, 2):
            np.testing.assert_allclose(
                part.component(normal),
                whole.component(normal)[cells],
                rtol=0,
                atol=1e-13,
            )


def test_a_is_called_once_per_direction_and_quadrature_point():
    calls = []

    def potential(points):
        calls.append(points.shape)
        return np.zeros((3, points.shape[1]))

    FaceField.from_vector_potential(potential, grid(3, True), quadrature_points=2)
    x, y, z = 7, 9, 6
    edges = [(x - 1) * y * z, x * (y - 1) * z, x * y * (z - 1)]
    assert calls == [(3, n) for n in edges for _ in range(2)]
    calls.clear()
    FaceField.from_vector_potential(potential, grid(2, True), quadrature_points=2)
    edges = [(x - 1) * y] * 2 + [x * (y - 1)] * 2 + [x * y]
    assert calls == [(2, n) for n in edges]
    calls.clear()
    FaceField.from_vector_potential(potential, grid(2, True))  # four points
    assert len(calls) == 4 + 4 + 1


def test_cupy_nodes_give_cupy_arrays():
    cupy = pytest.importorskip("cupy")
    seen = []

    def potential(points):
        seen.append(type(points))
        return cupy.stack([cupy.cos(points[1]), cupy.sin(points[0]), points[0]])

    def on_host(points):
        return np.stack([np.cos(points[1]), np.sin(points[0]), points[0]])

    axes = grid(3, True)
    field = FaceField.from_vector_potential(potential, [cupy.asarray(p) for p in axes])
    host = FaceField.from_vector_potential(on_host, axes)
    assert set(seen) == {cupy.ndarray}
    for name in ("values", "fluxes"):
        assert isinstance(getattr(field, name), cupy.ndarray)
        np.testing.assert_allclose(
            xp.to_numpy(getattr(field, name)), getattr(host, name), rtol=0, atol=1e-13
        )
    assert isinstance(field.divergence(), cupy.ndarray)
    # one axis on the GPU is enough
    mixed = FaceField.from_vector_potential(
        potential, [axes[0], cupy.asarray(axes[1]), axes[2]]
    )
    assert isinstance(mixed.values, cupy.ndarray)


@pytest.mark.parametrize("num_axes", [0, 1, 4])
def test_other_dimensions_are_refused(num_axes):
    with pytest.raises(ValueError, match=f"2 or 3 dimensions, got {num_axes}"):
        FaceField.from_vector_potential(np.zeros_like, [np.arange(3.0)] * num_axes)


@pytest.mark.parametrize(
    ("nodes", "period", "message"),
    [
        ([0.0], None, "axis 1: a line needs at least 2 nodes"),
        ([0.0, 0.0], None, "axis 1: .* strictly increasing"),
        ([0.0, np.nan], None, "axis 1: .* finite"),
        ([0.0, 1.0], 1.0, "axis 1: the period"),
        ([0.0, 1.0], np.nan, "axis 1: the period"),
    ],
)
def test_bad_axes_are_refused(nodes, period, message):
    with pytest.raises(ValueError, match=message):
        FaceField.from_vector_potential(
            np.zeros_like, ([0.0, 1.0], nodes, [0.0, 1.0]), (None, period, None)
        )


def test_one_period_per_axis():
    with pytest.raises(ValueError, match="1 periods for 3 axes"):
        FaceField.from_vector_potential(np.zeros_like, grid(3, True), (1.5,))


@pytest.mark.parametrize("points", [0, -1, 2.0, None])
def test_bad_quadrature_points(points):
    with pytest.raises(ValueError, match="quadrature_points"):
        FaceField.from_vector_potential(
            np.zeros_like, grid(3, True), quadrature_points=points
        )


def test_a_potential_of_another_shape_is_refused():
    with pytest.raises(ValueError, match=r"\(3, 42\), got \(2, 42\)"):
        FaceField.from_vector_potential(np.zeros_like, grid(2, True)[:1] * 2)
    with pytest.raises(ValueError, match="is an array"):
        FaceField.from_vector_potential(lambda p: p.T, grid(3, True))


@pytest.mark.parametrize("component", [0, 1, 2])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_potential_that_is_not_finite_is_refused(component, bad):
    def potential(points):  # also where that component is not integrated
        values = np.zeros((3, points.shape[1]))
        if points[(component + 1) % 3, 0] not in grid(3, True)[(component + 1) % 3]:
            values[component, -1] = bad
        return values

    with pytest.raises(ValueError, match="not finite"):
        FaceField.from_vector_potential(potential, grid(3, True))
