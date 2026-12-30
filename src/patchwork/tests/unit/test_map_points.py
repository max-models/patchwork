"""The compiled formulas of the maps and the correction of the table's inverse."""

from __future__ import annotations

import shutil

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing

import patchwork.kernels.map_table_correct as correct_folder
import patchwork.kernels.map_table_inverse as inverse_folder
import patchwork.maps.fast_inverse as fast
from patchwork import (
    AnnulusMap,
    ColellaMap,
    CoreDiscMap,
    MillerMap,
    PolarSplineMap,
    Shaped,
    SquareRingMap,
    TokamakMap,
    Torus,
)
from patchwork.kernels.map_points import KINDS, kernel
from patchwork.kernels.map_points.map_points_numpy import map_points
from patchwork.kernels.torus_points import kernel as torus_kernel
from patchwork.maps.mapping import _formula_of, _torus, compiled_points
from patchwork.maps.polar_map import PolarDiscMap

TURN = 2.0 * np.pi
needs_compiler = pytest.mark.skipif(shutil.which("c++") is None, reason="needs g++")


def square_ring(p, s, t):
    """The ring of the class's docstring, with the quarter turns as angles."""
    inner, radius, outer, x0, y0 = p
    side = np.minimum(np.floor(t % 4.0), 3.0)
    u = 2.0 * (t % 4.0 - side) - 1.0
    w, half = (1.0 - s, inner) if s <= 1.0 else (s - 1.0, outer)
    x = (1.0 - w) * radius * np.cos(np.pi * u / 4.0) + w * half
    y = (1.0 - w) * radius * np.sin(np.pi * u / 4.0) + w * half * u
    c, d = np.cos(np.pi / 2.0 * side), np.sin(np.pi / 2.0 * side)
    return x0 + c * x - d * y, y0 + d * x + c * y


#: Each map and its formula written out, for one point.
MAPS = {
    "annulus": (AnnulusMap(2), lambda r, t: (r * np.cos(t), r * np.sin(t))),
    "colella": (
        ColellaMap(2, 0.07, (2.0, 0.5)),
        lambda x, y: (
            2.0 * (x + 0.07 * np.sin(TURN * x) * np.sin(TURN * y)),
            0.5 * (y + 0.07 * np.sin(TURN * x) * np.sin(TURN * y)),
        ),
    ),
    "square_ring": (
        SquareRingMap(2, 0.4, 0.7, 1.1, (0.3, -0.2)),
        lambda s, t: square_ring((0.4, 0.7, 1.1, 0.3, -0.2), s, t),
    ),
    "miller": (
        MillerMap(2, 3.0, 0.9, 1.6, 0.3),
        lambda r, t: (
            3.0 + 0.9 * r * np.cos(t + 0.3 * np.sin(t)),
            1.6 * 0.9 * r * np.sin(t),
        ),
    ),
}
ALL = {
    **{name: mapping for name, (mapping, _) in MAPS.items()},
    "core_disc": CoreDiscMap(2, 0.4, 0.5, 1.2),
    "polar_2": PolarDiscMap(9, 2),
    "polar_3": PolarDiscMap(12, 3),
}


def points(mapping) -> np.ndarray:
    """Points in the box, on its edges and kinks, outside it and not finite."""
    rng = np.random.default_rng(2)
    lower, upper = np.array(mapping.bounds).T[:, :, None]
    inside = lower + (upper - lower) * rng.uniform(-0.6, 1.6, (2, 300))
    lines = [
        np.unique([*np.linspace(*box, 5), *kinks])
        for box, kinks in zip(mapping.bounds, mapping.kinks, strict=True)
    ]
    grid = np.stack([v.ravel() for v in np.meshgrid(*lines)])
    bad = np.array([[np.nan, 0.5, np.inf, 0.5], [0.5, np.nan, 0.5, -np.inf]])
    return np.concatenate([inside, grid, bad], axis=1)


@pytest.mark.parametrize("name", MAPS)
@pytest.mark.parametrize(
    "version", ["numpy", pytest.param("cpp", marks=needs_compiler)]
)
def test_the_kernel_has_the_formula_of_the_map(name, version) -> None:
    mapping, formula = MAPS[name]
    given = points(mapping)[:, :300]
    with xp.kernels.use_host_kernel_implementation(version):
        found = np.stack(mapping.physical(tuple(given)))
    expected = np.array([formula(*point) for point in given.T]).T
    np.testing.assert_allclose(found, expected, rtol=0, atol=2e-14)


@needs_compiler
@pytest.mark.parametrize("shape", [(), (3.0, 0.8, 1.5, 0.25)])
@pytest.mark.parametrize("name", ALL)
def test_every_version_gives_the_same(name, shape) -> None:
    formula = _formula_of(ALL[name])
    given = points(ALL[name])
    results = []
    for version in ("numpy", "cpp"):
        with xp.kernels.use_host_kernel_implementation(version):
            results.append(np.stack(compiled_points(formula, tuple(given), shape)))
    kind, own = formula
    emulated = np.empty_like(given)
    kernel_testing.emulate_cuda_kernel(
        kernel.cuda_kernel,
        given,
        emulated,
        np.array([*(shape or (0.0,) * 4), *own]),
        KINDS.index(kind),
        int(bool(shape)),
        n_threads=given.shape[1],
    )
    for found in (results[1], emulated):
        np.testing.assert_allclose(found, results[0], rtol=0, atol=2e-14)
    finite = np.isfinite(given).all(axis=0)
    assert np.isfinite(results[0][:, finite]).all()
    if name != "core_disc":  # which gives zeros
        assert not np.isfinite(results[0][:, ~finite]).all(axis=0).any()


def test_the_numpy_version_leaves_its_input_alone() -> None:
    given = points(ALL["square_ring"])
    before, values = given.copy(), np.empty_like(given)
    parameters = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 0.8, 1.0, 0.0, 0.0])
    map_points(given, values, parameters, KINDS.index("square_ring"), 0)
    np.testing.assert_array_equal(given, before)


@pytest.mark.parametrize("name", ALL)
def test_scalars_shapes_and_types(name) -> None:
    mapping = ALL[name]
    assert [np.shape(v) for v in mapping.physical((0.5, 0.25))] == [(), ()]
    grid = mapping.physical((np.array([[0.25], [0.5]]), np.array([0.25, 0.5, 0.75])))
    assert [v.shape for v in grid] == [(2, 3), (2, 3)]
    np.testing.assert_array_equal(
        [v[1, 0] for v in grid], mapping.physical((0.5, 0.25))
    )
    assert [v.shape for v in mapping.physical((np.empty(0), np.empty(0)))] == [(0,)] * 2
    single = mapping.physical((np.float32(0.5), np.array([0.25], np.float32)))
    np.testing.assert_array_equal(np.ravel(single), mapping.physical((0.5, 0.25)))
    whole = mapping.physical((np.array([1]), 1))
    np.testing.assert_array_equal(np.ravel(whole), mapping.physical((1.0, 1.0)))
    # a view that is not contiguous
    wide = points(mapping)[:, :300]
    np.testing.assert_array_equal(
        mapping.physical(tuple(wide[:, ::3])),
        np.stack(mapping.physical(tuple(wide)))[:, ::3],
    )
    with pytest.raises(TypeError, match="real"):
        mapping.physical((np.array([0.5 + 0.0j]), 0.25))


def test_a_subclass_keeps_the_formula_it_writes() -> None:
    class Moved(AnnulusMap):
        """An annulus elsewhere."""

        def physical(self, logical):
            """Moved by 5 along the first axis."""
            x, y = super().physical(logical)
            return x + 5.0, y

    class Named(AnnulusMap):
        """An annulus with another name."""

    assert _formula_of(Moved(2)) is None
    assert _formula_of(Named(2)) == _formula_of(AnnulusMap(2)) == ("annulus", ())
    assert _formula_of(TokamakMap(2)) is None  # itself shaped
    logical = (np.array([1.5]), np.array([0.3]))
    x, y = Shaped(Moved(2), 1.0, 2.0, 1.5, 0.1).physical(logical)
    p, q = 1.5 * np.cos(0.3) + 5.0, 1.5 * np.sin(0.3)
    np.testing.assert_allclose([x[0], y[0]], [1.0 + 2.0 * (p - 0.1 * q * q), 3.0 * q])
    twice = Shaped(Shaped(AnnulusMap(2), 1.0, 2.0), 0.5, 3.0).physical(logical)
    np.testing.assert_allclose(twice[0], 0.5 + 3.0 * (1.0 + 3.0 * np.cos(0.3)))


def test_a_changed_parameter_is_seen() -> None:
    mapping = ColellaMap(2)
    mapping.amplitude = 0.1
    np.testing.assert_allclose(mapping.physical((0.25, 0.25)), 0.35)


@needs_compiler
@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize(
    "mapping", [CoreDiscMap(2), SquareRingMap(), ColellaMap(2), MillerMap(2)]
)
def test_the_correction_is_the_same_in_every_version(mapping) -> None:
    """More points than one thread takes: the flags, the points and the box."""
    inverse = fast.FastInverse(mapping, mapping.bounds, mapping.periodic)
    table = inverse._build()
    given = points(mapping)[:, :300]
    lower, upper = np.array(mapping.bounds).T[:, :, None]
    rng = np.random.default_rng(3)
    logical = np.concatenate(
        [lower + (upper - lower) * rng.uniform(size=(2, 5000)), given], axis=1
    )
    # on faces, kinks and corners, and off them by less and more than the margins
    lines = [
        np.concatenate([np.linspace(*box, 5), kinks])
        for box, kinks in zip(mapping.bounds, mapping.kinks, strict=True)
    ]
    near = np.stack([v.ravel() for v in np.meshgrid(*lines)])
    logical = np.concatenate([logical, near, near + 1e-11, near - 2e-5], axis=1)
    physical = np.stack(mapping.physical(tuple(logical)))
    physical = np.concatenate([physical, [[np.nan, 0.1], [0.1, np.inf]]], axis=1)
    results = {}
    for version in ("numpy", "cpp"):
        with xp.kernels.use_host_kernel_implementation(version):
            results[version] = inverse._by_table(table, physical, (12, 24))
    (expected, again), (found, flags) = results["numpy"], results["cpp"]
    np.testing.assert_array_equal(flags, again)
    assert again[-2:].all() and 0 < again.sum() < again.size / 2
    np.testing.assert_allclose(found[:, ~again], expected[:, ~again], atol=2e-14)
    exact = np.stack(mapping.inverse(tuple(physical[:, ~again])))
    off = np.abs(found[:, ~again] - exact) / (upper - lower)
    assert np.minimum(off, np.abs(1.0 - off)).max() < 1e-12


@needs_compiler
def test_the_cuda_versions_of_the_inverse_agree(monkeypatch) -> None:
    """The two kernels of the inverse, emulated in place of the C++ ones."""
    mapping = CoreDiscMap(2)
    inverse = fast.FastInverse(mapping, mapping.bounds, mapping.periodic)
    table = inverse._build()
    logical = np.random.default_rng(1).uniform(size=(2, 500))
    logical[0, :4], logical[1, 4:8] = 0.5, 1.0 / 3.0
    physical = np.stack(mapping.physical(tuple(logical)))
    physical[0, 9] = np.nan
    physical[1, 10] = 7.0
    expected, again = inverse._by_table(table, physical, (12, 12))

    def emulated(folder, axis):
        def run(*args):
            kernel_testing.emulate_cuda_kernel(
                folder.kernel.cuda_kernel, *args, n_threads=args[axis].shape[1]
            )

        return run

    monkeypatch.setattr(
        "patchwork.maps.table._map_table_inverse", emulated(inverse_folder, 2)
    )
    monkeypatch.setattr(fast, "_map_table_correct", emulated(correct_folder, 1))
    found, flags = inverse._by_table(table, physical, (12, 12))
    np.testing.assert_array_equal(flags, again)
    assert again[:11].sum() >= 10
    np.testing.assert_allclose(found[:, ~again], expected[:, ~again], atol=2e-14)


def test_the_torus_and_the_splines_take_the_formula_inside() -> None:
    disc = PolarSplineMap(16, 3, 0.8, 1.4, 0.2, 3.0)
    s, angle, phi = np.array([0.3, 0.9]), np.array([1.0, 4.0]), np.array([0.5, 5.0])
    vc, vs, _, _ = disc.inner._circle(angle)
    radius = 3.0 + 0.8 * (s * vc - 0.2 * (s * vs) ** 2)
    x, y, z = Torus(disc).physical((s, angle, phi))
    np.testing.assert_allclose(x, radius * np.cos(phi), rtol=1e-14)
    np.testing.assert_allclose(y, -radius * np.sin(phi), rtol=1e-14)
    np.testing.assert_allclose(z, 1.4 * 0.8 * s * vs, rtol=1e-14)


def torus_extremes() -> np.ndarray:
    """Points ``(x, y, z)`` around the seam of the angle, on the axis and not finite."""
    small = [0.0, -0.0, 1e-300, -1e-300, 1e-17, -1e-17, 1.0, -1.0, np.nan, np.inf]
    x, y = (v.ravel() for v in np.meshgrid([2.0, -2.0, 0.0, 1e-17], small))
    return np.stack([x, y, np.linspace(-1.0, 1.0, x.size)])


@needs_compiler
@pytest.mark.parametrize("to_plane", [0, 1])
def test_every_version_of_the_torus_gives_the_same(to_plane) -> None:
    rng = np.random.default_rng(4)
    given = np.concatenate([rng.uniform(-4.0, 9.0, (3, 5000)), torus_extremes()], 1)
    results = []
    for version in ("numpy", "cpp"):
        with xp.kernels.use_host_kernel_implementation(version):
            results.append(np.empty_like(given))
            torus_kernel(given, results[-1], to_plane)
    results.append(np.empty_like(given))
    kernel_testing.emulate_cuda_kernel(
        torus_kernel.cuda_kernel,
        given,
        results[-1],
        to_plane,
        n_threads=given.shape[1],
    )
    for found in results[1:]:
        np.testing.assert_allclose(found, results[0], rtol=1e-15, atol=4e-15)


@pytest.mark.parametrize(
    "version", ["numpy", pytest.param("cpp", marks=needs_compiler)]
)
def test_the_torus_conversion_is_its_formula(version) -> None:
    radius, height = np.array([2.0, 3.0, 0.5]), np.array([-1.0, 0.0, 1.0])
    phi = np.array([0.0, 2.5, 6.2])
    with xp.kernels.use_host_kernel_implementation(version):
        x, y, z = _torus((radius, height, phi), False)
        back = _torus((x, y, z), True)
        edge = _torus(tuple(torus_extremes()), True)[2]
        alone = _torus((-2.0, 0.0, 1.0), True)
        grid = _torus((np.ones((2, 1)), np.zeros(3), np.float32(0.5)), False)
    np.testing.assert_allclose(x, radius * np.cos(phi), rtol=1e-15)
    np.testing.assert_allclose(y, -radius * np.sin(phi), rtol=1e-15, atol=1e-15)
    np.testing.assert_array_equal(z, height)
    np.testing.assert_allclose(back, [radius, height, phi], rtol=1e-14, atol=1e-15)
    edge = edge[np.isfinite(edge)]
    assert ((edge >= 0.0) & (edge < TURN)).all() and not np.signbit(edge).any()
    assert [np.shape(v) for v in alone] == [()] * 3
    np.testing.assert_allclose(alone, (2.0, 1.0, np.pi))
    assert [v.shape for v in grid] == [(2, 3)] * 3
    with pytest.raises(TypeError, match="real"):
        _torus((1.0j, 0.0, 0.0), True)


def test_points_of_the_core_do_not_hold_up_the_inverse_of_the_disc(monkeypatch) -> None:
    """Newton's method cannot reach them, and all other points waited for its last step."""
    mapping, steps = CoreDiscMap(2), []
    right = CoreDiscMap._right
    monkeypatch.setattr(
        CoreDiscMap,
        "_right",
        lambda self, u, v: (steps.append(1), right(self, u, v))[1],
    )
    # the core is within 1/3 and 2/3
    logical = np.array([[0.4, 0.6, 0.5, 0.8, 0.12], [0.45, 0.62, 0.5, 0.55, 0.3]])
    found = mapping.inverse(mapping.physical(tuple(logical)))
    np.testing.assert_allclose(found, logical, atol=1e-13)
    assert len(steps) < 90  # one round at most; it took four


DEVICE_JOB = """
import cunumpy as xp
import numpy as np
from cunumpy import kernel_testing

from patchwork import AnnulusMap, PolarSplineMap, SquareRingMap, TokamakMap

maps = [AnnulusMap(2), SquareRingMap(), PolarSplineMap(9), TokamakMap(3)]
points = np.random.default_rng(1).uniform(0.0, 1.0, (3, 200))
with (
    kernel_testing.fake_cupy_session(),
    xp.kernels.use_device_kernel_implementation("cuda"),
):
    import cupy as cp

    for mapping in maps:
        given = tuple(points[: mapping.ndim])
        found = mapping.physical(tuple(cp.asarray(v) for v in given))
        assert all(xp.is_gpu(v) for v in found)
        for one, two in zip(found, mapping.physical(given), strict=True):
            np.testing.assert_allclose(xp.to_numpy(one), two, rtol=0, atol=1e-13)
        if mapping.ndim == 3:
            plane, angle = mapping._to_inner(found)
            assert xp.is_gpu(angle[0])
            np.testing.assert_allclose(xp.to_numpy(angle[0]), given[2], atol=1e-13)
print("FORMULAS_DEVICE_OK")
"""


@needs_compiler
def test_the_formulas_run_on_device_arrays() -> None:
    done = kernel_testing.run_in_fake_cupy_subprocess(DEVICE_JOB, timeout=120)
    assert "FORMULAS_DEVICE_OK" in done.stdout, done.stderr
