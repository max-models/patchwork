"""Composing maps from simpler ones: Extruded, Torus and Shaped by the chain rule."""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    ColellaMap,
    CoreDiscMap,
    Extruded,
    FluxSurfaceMap,
    FluxSurfaceTorus,
    PolarSplineMap,
    Shaped,
    TokamakMap,
    Torus,
)
from patchwork.maps.polar_map import PolarDiscMap


def test_extruded_matches_the_2d_map_and_leaves_the_third_axis() -> None:
    inner = ColellaMap(2, amplitude=0.07, lengths=(2.0, 0.6))
    mapping = Extruded(inner)
    rng = np.random.default_rng(0)
    logical = (
        rng.uniform(0.0, 1.0, 30),
        rng.uniform(0.0, 1.0, 30),
        rng.uniform(-1.0, 2.0, 30),
    )
    px, py = inner.physical(logical[:2])
    x, y, z = mapping.physical(logical)
    np.testing.assert_array_equal(x, px)
    np.testing.assert_array_equal(y, py)
    np.testing.assert_array_equal(z, logical[2])
    jacobian = mapping.jacobian(logical)
    np.testing.assert_array_equal(jacobian[:2, :2], inner.jacobian(logical[:2]))
    np.testing.assert_array_equal(jacobian[2, 2], np.ones(30))
    np.testing.assert_array_equal(jacobian[:2, 2], np.zeros((2, 30)))
    np.testing.assert_array_equal(jacobian[2, :2], np.zeros((2, 30)))
    np.testing.assert_array_equal(mapping.det(logical), inner.det(logical[:2]))
    back = mapping.inverse((x, y, z))
    np.testing.assert_allclose(back, logical, atol=1e-12)


def test_tokamak_is_the_shaped_core_disc_and_its_torus() -> None:
    major, minor, kappa, delta = 1.7, 0.5, 1.8, 0.4
    mapping = TokamakMap(3, major, minor, kappa, delta, core=0.4, half_side=0.4)
    assert isinstance(mapping, Torus)
    assert isinstance(mapping.inner, TokamakMap)
    assert isinstance(mapping.inner.inner, CoreDiscMap)
    rng = np.random.default_rng(3)
    logical = [rng.uniform(0.01, 0.99, 2000) for _ in range(2)]
    away = np.ones(2000, dtype=bool)
    for axis in range(2):
        for line in mapping.inner.kinks[axis]:
            away &= np.abs(logical[axis] - line) > 1e-5
    logical = (logical[0][away], logical[1][away])
    logical += (rng.uniform(0.0, 2.0 * np.pi, logical[0].size),)
    # the closed form of the former 3D tokamak map
    disc = CoreDiscMap(2, core=0.4, half_side=0.4)
    p, q = disc.physical(logical[:2])
    radius = major + minor * (p - delta * q * q)
    height = kappa * minor * q
    angle = logical[2]
    expected = (radius * np.cos(angle), -radius * np.sin(angle), height)
    physical = mapping.physical(logical)
    for got, want in zip(physical, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-14)
    # the chain rule against finite differences
    jacobian = mapping.jacobian(logical)
    step = 1e-6
    for axis in range(3):
        ahead, behind = list(logical), list(logical)
        ahead[axis] = ahead[axis] + step
        behind[axis] = behind[axis] - step
        difference = np.array(mapping.physical(tuple(ahead))) - np.array(
            mapping.physical(tuple(behind))
        )
        np.testing.assert_allclose(
            jacobian[:, axis], difference / (2.0 * step), atol=1e-7
        )
    np.testing.assert_allclose(
        mapping.det(logical),
        radius * kappa * minor**2 * disc.det(logical[:2]),
        rtol=1e-14,
    )
    back = mapping.inverse(physical)
    for axis in range(3):
        np.testing.assert_allclose(back[axis], logical[axis], atol=1e-10)


def test_shaped_and_torus_follow_their_inner_declarations() -> None:
    inner = ColellaMap(2, amplitude=0.03, lengths=(2.0, 0.5))
    shaped = Shaped(inner, major_radius=1.5, minor_radius=0.4, elongation=1.3)
    torus = Torus(shaped)
    assert shaped.bounds == inner.bounds and shaped.periodic == inner.periodic
    assert (
        shaped.kinks == inner.kinks
        and shaped.singular_corners == inner.singular_corners
    )
    assert torus.bounds == shaped.bounds + ((0.0, 2.0 * np.pi),)
    assert torus.periodic == shaped.periodic + (True,)
    assert torus.kinks == shaped.kinks + ((),)
    assert torus.singular_corners == shaped.singular_corners
    # a scalar point works for each composed map
    point = (np.array(0.37), np.array(0.61), np.array(0.83))
    for mapping in (shaped, torus):
        coordinates = point[: mapping.ndim]
        physical = mapping.physical(coordinates)
        assert all(np.shape(value) == () for value in physical)
        assert np.shape(mapping.jacobian(coordinates)) == (
            mapping.ndim,
            mapping.ndim,
        )
        back = mapping.inverse(physical)
        np.testing.assert_allclose(back, coordinates, atol=1e-12)


def test_the_compositions_refuse_a_non_2d_or_invalid_map() -> None:
    with pytest.raises(ValueError, match="2D map"):
        Extruded(TokamakMap(3))
    with pytest.raises(ValueError, match="2D map"):
        Torus(AnnulusMap(3))
    with pytest.raises(ValueError, match="2D map"):
        Shaped(AnnulusMap(3))
    with pytest.raises(TypeError, match="CoordinateMap"):
        Extruded("annulus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive"):
        Shaped(CoreDiscMap(2), minor_radius=0.0)
    with pytest.raises(ValueError, match="positive"):
        Shaped(CoreDiscMap(2), elongation=-1.0)
    with pytest.raises(ValueError, match="triangularity"):
        Shaped(CoreDiscMap(2), triangularity=1.0)
    with pytest.raises(ValueError, match="no default"):
        AMRHierarchy((8, 8), map="shaped")
    with pytest.raises(ValueError, match="no default"):
        AMRHierarchy((8, 8, 4), map="torus")


def test_the_3d_constructors_are_the_compositions() -> None:
    assert isinstance(AnnulusMap(3), Extruded)
    assert isinstance(ColellaMap(3), Extruded)
    assert isinstance(CoreDiscMap(3), Extruded)
    assert isinstance(TokamakMap(3), Torus)
    mesh = AMRHierarchy(
        (4, 8, 2),
        ((1.0, 2.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        periodic=(False, True, False),
        map="annulus",
    )
    assert isinstance(mesh.map, Extruded) and isinstance(mesh.map.inner, AnnulusMap)
    torus = AMRHierarchy((12, 12, 4), periodic=(False, False, True), map="tokamak")
    assert isinstance(torus.map, Torus) and isinstance(torus.map.inner, TokamakMap)


def test_flux_surfaces_and_polar_splines_are_compositions() -> None:
    rng = np.random.default_rng(9)
    labels = np.linspace(0.2, 1.0, 8)
    angles = 2.0 * np.pi * np.arange(16) / 16
    radius = 3.0 + labels[:, None] * np.cos(angles)
    height = 0.8 * labels[:, None] * np.sin(angles)
    flat = FluxSurfaceMap(labels, radius, height)
    torus = FluxSurfaceTorus(flat)
    assert isinstance(torus, Torus)
    assert type(torus.inner) is FluxSurfaceMap
    reference = Torus(flat)
    logical = (
        rng.uniform(0.2, 1.0, 50),
        rng.uniform(0.0, 2.0 * np.pi, 50),
        rng.uniform(0.0, 2.0 * np.pi, 50),
    )
    for got, want in zip(
        torus.physical(logical), reference.physical(logical), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(torus.jacobian(logical), reference.jacobian(logical))
    np.testing.assert_array_equal(torus.det(logical), reference.det(logical))
    physical = torus.physical(logical)
    for got, want in zip(
        torus.inverse(physical), reference.inverse(physical), strict=True
    ):
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-15)

    shape = {
        "minor_radius": 0.7,
        "elongation": 1.4,
        "triangularity": 0.3,
        "major_radius": 2.0,
    }
    disc = PolarSplineMap(8, **shape)
    assert isinstance(disc, Shaped) and type(disc.inner) is PolarDiscMap
    # the shaping is that of a Shaped map of the disc, not written twice
    shaped = Shaped(PolarDiscMap(8), **shape)
    plane = (
        rng.uniform(0.05, 1.0, 50),
        rng.uniform(0.0, 2.0 * np.pi, 50),
    )
    for got, want in zip(disc.physical(plane), shaped.physical(plane), strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(disc.jacobian(plane), shaped.jacobian(plane))
    np.testing.assert_array_equal(disc.det(plane), shaped.det(plane))
    for got, want in zip(
        disc.inverse(disc.physical(plane)),
        shaped.inverse(disc.physical(plane)),
        strict=True,
    ):
        np.testing.assert_array_equal(got, want)
    column = Extruded(disc)
    bent = Torus(disc)
    assert isinstance(column, Extruded) and column.inner is disc
    assert isinstance(bent, Torus) and bent.inner is disc
    bent_logical = (
        rng.uniform(0.05, 1.0, 50),
        rng.uniform(0.0, 2.0 * np.pi, 50),
        rng.uniform(0.0, 2.0 * np.pi, 50),
    )
    for got, want in zip(
        bent.physical(bent_logical),
        Torus(disc).physical(bent_logical),
        strict=True,
    ):
        np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(
        bent.jacobian(bent_logical), Torus(disc).jacobian(bent_logical)
    )
    np.testing.assert_array_equal(bent.det(bent_logical), Torus(disc).det(bent_logical))
    column_logical = (
        rng.uniform(0.05, 1.0, 50),
        rng.uniform(0.0, 2.0 * np.pi, 50),
        rng.uniform(0.0, 2.0, 50),
    )
    np.testing.assert_array_equal(
        column.physical(column_logical)[:2], disc.physical(column_logical[:2])
    )
    np.testing.assert_array_equal(
        column.jacobian(column_logical),
        Extruded(disc).jacobian(column_logical),
    )
    np.testing.assert_array_equal(
        column.det(column_logical), Extruded(disc).det(column_logical)
    )


def test_a_composed_map_comes_back_from_a_file(tmp_path) -> None:
    mapping = Torus(
        Shaped(
            CoreDiscMap(2, core=1.0 / 3.0, half_side=0.45),
            major_radius=1.7,
            minor_radius=0.5,
            elongation=1.8,
            triangularity=0.4,
        )
    )
    mesh = AMRHierarchy((12, 12, 4), periodic=(False, False, True), map=mapping)
    path = tmp_path / "composed.h5"
    mesh.save(str(path))
    loaded = AMRHierarchy.load(str(path))
    assert type(loaded.map) is Torus
    assert type(loaded.map.inner) is Shaped
    assert type(loaded.map.inner.inner) is CoreDiscMap
    logical = (
        np.array([0.11, 0.57, 0.83]),
        np.array([0.19, 0.71, 0.43]),
        np.array([0.5, 2.1, 5.7]),
    )
    physical = mapping.physical(logical)
    for got, want in zip(loaded.map.physical(logical), physical, strict=True):
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(
        loaded.map.jacobian(logical), mapping.jacobian(logical)
    )
    np.testing.assert_array_equal(loaded.map.det(logical), mapping.det(logical))
    for got, want in zip(
        loaded.map.inverse(physical), mapping.inverse(physical), strict=True
    ):
        np.testing.assert_array_equal(got, want)
