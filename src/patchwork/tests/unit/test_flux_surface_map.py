r"""The flux-surface map, on Solov'ev's equilibrium, whose surfaces are known in closed form.

$\psi = A\,(R^2 Z^2 + \kappa^2 (R^2 - R_0^2)^2 / 4)$ is $A c^2$ on the curve
$R^2 = R_0^2 + 2 c \cos\theta / \kappa$, $Z = c \sin\theta / R$, and the determinant of
$(c, \theta) \to (R, Z)$ is $c / (\kappa R^2)$.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CompositeEdges,
    CompositeFaces,
    CompositeNodes,
    CoordinateMap,
    CurlCurl,
    Dirichlet,
    NodalPoisson,
)
from patchwork.maps.flux_surface_map import FluxSurfaceMap, FluxSurfaceTorus

TURN = 2.0 * np.pi
MAJOR, KAPPA = 3.0, 1.7
#: $c$ of the last surface, which goes through $(R_0 + 1, 0)$
EDGE = 0.5 * KAPPA * ((MAJOR + 1.0) ** 2 - MAJOR**2)


def normalised_flux(radius, height):
    """The flux, 0 at the axis and 1 on the last surface."""
    value = (radius * height) ** 2 + (0.5 * KAPPA * (radius**2 - MAJOR**2)) ** 2
    return value / EDGE**2


def surface(s, angle):
    """The point of the surface with the normalised flux ``s**2``."""
    c = EDGE * np.asarray(s)
    radius = np.sqrt(MAJOR**2 + 2.0 * c * np.cos(angle) / KAPPA)
    return radius, c * np.sin(angle) / radius


def table(num_s: int = 33, num_angle: int = 64, first: float = 0.1):
    labels = np.linspace(first, 1.0, num_s)
    angles = TURN * np.arange(num_angle) / num_angle
    return labels, *surface(labels[:, None], angles)


def solovev(ndim: int = 2, *args) -> CoordinateMap:
    plane = FluxSurfaceMap(*table(*args))
    return plane if ndim == 2 else FluxSurfaceTorus(plane)


def random_points(ndim: int, count: int = 2000):
    rng = np.random.default_rng(5)
    s = rng.uniform(0.1, 1.0, count)
    return (s, *rng.uniform(0.0, TURN, (ndim - 1, count)))


def check_map(mapping, points) -> None:
    """The checks of every map: DF against differences, det, metric and the round trip."""
    jacobian = mapping.jacobian(points)
    step = 1e-5
    inner = tuple(np.array(values) for values in points)
    ends = mapping.bounds[0]
    inner = (np.clip(inner[0], ends[0] + step, ends[1] - step), *inner[1:])
    at_inner = mapping.jacobian(inner)
    for axis in range(mapping.ndim):
        ahead, behind = list(inner), list(inner)
        ahead[axis] = ahead[axis] + step
        behind[axis] = behind[axis] - step
        difference = np.array(mapping.physical(tuple(ahead))) - np.array(
            mapping.physical(tuple(behind))
        )
        np.testing.assert_allclose(
            at_inner[:, axis], difference / (2.0 * step), rtol=0.0, atol=2e-7
        )
    determinant = mapping.det(points)
    assert np.all(determinant > 0.0)
    moved = np.moveaxis(jacobian, (0, 1), (-2, -1))
    np.testing.assert_allclose(determinant, np.linalg.det(moved), rtol=1e-10)
    product = np.einsum(
        "ia...,aj...->ij...", mapping.metric(points), mapping.inverse_metric(points)
    )
    unit = np.broadcast_to(np.eye(mapping.ndim)[:, :, None], product.shape)
    np.testing.assert_allclose(product, unit, atol=1e-10)
    back = np.array(mapping.inverse(mapping.physical(points)))
    np.testing.assert_allclose(back[0], points[0], rtol=0.0, atol=1e-12)
    turned = (back[1:] - np.array(points[1:]) + np.pi) % TURN - np.pi
    np.testing.assert_allclose(turned, 0.0, atol=1e-12)


def poisson_errors(mapping, cells=(8, 16, 32), refined=False) -> list[float]:
    """The errors of a Poisson solve with a known potential, in the root mean square."""

    def exact(radius, height):
        return np.exp(0.5 * radius) * np.sin(0.8 * height) + radius**2

    errors = []
    for n in cells:
        mesh = AMRHierarchy(
            (n, 2 * n), mapping.bounds, periodic=mapping.periodic, map=mapping
        )
        if refined:  # a patch across the outer midplane, on the angle's upper side
            mesh.add_patch(1, ((n, 3 * n // 2), (n // 2, 2 * n)))
        nodes = CompositeNodes(mesh)
        radius, height = nodes.coordinates.T
        faces = {name: Dirichlet(exact) for name in ("x_lower", "x_upper")}
        solver = NodalPoisson(mesh, faces=faces, backend="lu", mass="consistent")
        wave = np.exp(0.5 * radius) * np.sin(0.8 * height)
        potential = solver.solve(source=(0.8**2 - 0.5**2) * wave - 2.0)
        errors.append(np.sqrt(np.mean((potential - exact(radius, height)) ** 2)))
    return errors


# The map ------------------------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_the_jacobian_det_and_inverse(ndim: int) -> None:
    mapping = solovev(ndim)
    points = random_points(ndim)
    check_map(mapping, points)
    # and against the determinant of the equilibrium itself
    radius, _ = surface(*points[:2])
    exact = EDGE**2 * points[0] / (KAPPA * radius**2)
    if ndim == 3:
        exact = exact * radius
    np.testing.assert_allclose(mapping.det(points), exact, rtol=5e-4)


def test_the_flux_is_constant_along_the_angle_at_fourth_order() -> None:
    errors = []
    for num_s, num_angle in ((17, 32), (33, 64), (65, 128)):
        mapping = solovev(2, num_s, num_angle)
        s, angle = np.meshgrid(
            np.linspace(0.1, 1.0, 101), np.linspace(0.0, TURN, 777), indexing="ij"
        )
        flux = normalised_flux(*mapping.physical((s, angle)))
        errors.append(np.max(np.abs(flux - s**2)))
        assert np.max(np.ptp(flux, axis=1)) <= 2.0 * errors[-1]
    assert errors[1] < 1e-5 and errors[2] < 1e-6
    assert errors[0] / errors[1] > 10.0 and errors[1] / errors[2] > 10.0


def test_the_table_is_met_and_the_angle_closes() -> None:
    labels, radius, height = table()
    mapping = FluxSurfaceMap(labels, radius, height)
    angles = TURN * np.arange(64) / 64
    points = mapping.physical((labels[:, None], angles))
    np.testing.assert_allclose(points, (radius, height), atol=1e-13)
    for around in (angles - TURN, angles + TURN):
        again = mapping.physical((labels[:, None], around))
        np.testing.assert_allclose(again, points, atol=1e-13)
    first, last = (mapping.jacobian((labels, turn)) for turn in (0.0, TURN))
    np.testing.assert_allclose(first, last, atol=1e-12)


@pytest.mark.parametrize("ndim", [2, 3])
def test_points_beyond_the_end_surfaces_are_found_outside(ndim: int) -> None:
    mapping = solovev(ndim)
    angle = np.linspace(0.0, TURN, 50, endpoint=False)
    others = (angle,) if ndim == 2 else (angle, np.full(50, 0.3))
    far = (20.0,) if ndim == 2 else ()  # the torus has no points at R < 0
    for s in (0.0, 0.05, 0.0999, 0.1, 1.0, 1.001, 1.5, *far):
        back = mapping.inverse(mapping.physical((np.full(50, s), *others)))
        np.testing.assert_allclose(back[0], s, rtol=1e-12, atol=1e-13)
        if s > 0.0:
            wrapped = (back[1] - angle + np.pi) % TURN - np.pi
            np.testing.assert_allclose(wrapped, 0.0, atol=1e-12)
        if 0.1 <= s <= 1.0:  # a point of an end surface stays in the domain
            assert back[0].min() >= 0.1 and back[0].max() <= 1.0
    if ndim == 2:
        # by the flux itself, not only by the map's own extension
        rng = np.random.default_rng(6)
        radius, height = rng.uniform(1.5, 4.5, 4000), rng.uniform(-2.5, 2.5, 4000)
        flux = normalised_flux(radius, height)
        clear = (np.abs(flux - 1.0) > 1e-4) & (np.abs(flux - 0.01) > 1e-4)
        s, _ = mapping.inverse((radius, height))
        np.testing.assert_array_equal((s > 1.0)[clear], (flux > 1.0)[clear])
        np.testing.assert_array_equal((s < 0.1)[clear], (flux < 0.01)[clear])
        assert np.sum(flux > 1.0) > 100 and np.sum(flux < 0.01) > 10


def test_the_inverse_of_a_point_does_not_depend_on_the_others() -> None:
    mapping = solovev()
    radius, height = mapping.physical(random_points(2, 50))
    radius[3], height[4], radius[5] = np.nan, np.inf, 9.0
    together = np.array(mapping.inverse((radius, height)))
    alone = np.array(
        [mapping.inverse((r, z)) for r, z in zip(radius, height, strict=True)]
    ).T
    np.testing.assert_array_equal(together, alone)
    assert np.isnan(together[:, 3:5]).all() and np.isfinite(together[:, 5:]).all()
    assert np.array(mapping.inverse((np.zeros(0), np.zeros(0)))).shape == (2, 0)


def test_an_inverse_that_does_not_converge_is_an_error() -> None:
    mapping = solovev()
    mapping.max_newton_steps = 1
    with pytest.raises(RuntimeError, match="did not converge for 1 points"):
        mapping.inverse(mapping.physical((0.512, 1.234)))


def test_what_is_no_set_of_nested_surfaces_is_refused() -> None:
    labels, radius, height = table()
    with pytest.raises(ValueError, match="one row per label"):
        FluxSurfaceMap(labels[1:], radius, height)
    with pytest.raises(ValueError, match="one row per label"):
        FluxSurfaceMap(labels[None], radius, height)
    with pytest.raises(ValueError, match="at least 4"):
        FluxSurfaceMap(labels[:3], radius[:3], height[:3])
    with pytest.raises(ValueError, match="at least 4"):
        FluxSurfaceMap(labels, labels, labels)
    with pytest.raises(ValueError, match="finite"):
        FluxSurfaceMap(labels, np.where(radius > 3.9, np.nan, radius), height)
    with pytest.raises(ValueError, match="magnetic axis"):
        FluxSurfaceMap(*table(first=0.0))
    with pytest.raises(ValueError, match="magnetic axis"):
        FluxSurfaceMap(labels[::-1], radius, height)
    with pytest.raises(ValueError, match="clockwise"):
        FluxSurfaceMap(labels, radius[:, ::-1], height[:, ::-1])
    with pytest.raises(ValueError, match="not nested"):
        FluxSurfaceMap(labels, *surface(np.sin(3.0 * labels)[:, None], TURN * np.arange(64) / 64))  # fmt: skip
    with pytest.raises(ValueError, match="R = 0"):
        FluxSurfaceMap(labels, radius - 2.5, height)
    # nested bananas, det = 0.6 s: the last one is not star-shaped about the first
    angles = TURN * np.arange(64) / 64
    x, y = labels[:, None] * np.cos(angles), labels[:, None] * np.sin(angles)
    with pytest.raises(ValueError, match="star-shaped"):
        FluxSurfaceMap(labels, 9.0 + x + 3.0 * y**2, 0.6 * y)


# On a hierarchy -------------------------------------------------------------------#
def test_the_hierarchy_takes_it_and_its_volumes_are_those_of_the_surfaces() -> None:
    mapping = solovev()
    mesh = AMRHierarchy((16, 32), mapping.bounds, periodic=(False, True), map=mapping)
    cells = np.ix_(np.arange(16), np.arange(32))
    # the area between two surfaces, by the shoelace formula on their exact curves
    angle = np.linspace(0.0, TURN, 20001)
    areas = [
        np.sum(r[:-1] * z[1:] - r[1:] * z[:-1]) / 2.0
        for r, z in (surface(0.1, angle), surface(1.0, angle))
    ]
    volume = mesh.cell_volumes(0, *cells).sum()
    assert volume == pytest.approx(areas[1] - areas[0], rel=1e-5)
    torus = solovev(3)
    solid = AMRHierarchy(
        (16, 32, 4), torus.bounds, periodic=torus.periodic, map=torus
    ).cell_volumes(0, *np.ix_(np.arange(16), np.arange(32), np.arange(4)))
    # det = R c / (kappa R^2) and the mean of 1 / R over the angle, by the trapezoidal rule
    s = np.linspace(0.1, 1.0, 2001)
    mean = (EDGE**2 * s / KAPPA) * np.mean(
        1.0 / surface(s[:, None], angle[:-1:50])[0], axis=1
    )
    exact = TURN**2 * np.sum(0.5 * (mean[1:] + mean[:-1]) * np.diff(s))
    assert solid.sum() == pytest.approx(exact, rel=1e-5)


def test_a_hierarchy_beyond_the_surfaces_is_refused() -> None:
    for ends in ((0.05, 1.0), (0.1, 1.1), (0.0, 1.0)):
        with pytest.raises(ValueError, match="flux surfaces for s in"):
            AMRHierarchy(
                (8, 16),
                (ends, (0.0, TURN)),
                periodic=(False, True),
                map=solovev(),
            )


@pytest.mark.slow
@pytest.mark.parametrize("ndim", [2, 3])
def test_spaces_fields_and_markers_work_up_to_the_end_surfaces(ndim: int) -> None:
    mapping = solovev(ndim)

    def refined() -> AMRHierarchy:
        mesh = AMRHierarchy(
            (8, 16, 8)[:ndim], mapping.bounds, periodic=mapping.periodic, map=mapping
        )
        mesh.add_patch(1, ((8, 16), (4, 20), (2, 10))[:ndim])  # at the last surface
        mesh.add_patch(1, ((0, 6), (20, 28), (2, 10))[:ndim])  # at the hole
        return mesh

    mesh = refined()
    nodes = CompositeNodes(mesh)
    edges = CompositeEdges(nodes)
    for space in (nodes, edges, CompositeFaces(edges)):
        for lumped in (True, False):
            mass = space.mass(lumped=lumped)
            assert np.isfinite(mass.data).all() and np.all(mass.diagonal() > 0.0)
    walls = {name: Dirichlet(1.0) for name in ("x_lower", "x_upper")}
    operator = CellOperator(mesh, faces=walls)
    ones = operator.solve(np.zeros(operator.matrix.shape[0]))
    np.testing.assert_allclose(ones, 1.0, rtol=1e-8)
    assert np.isfinite(CurlCurl(mesh, gauge=1.0).matrix.data).all()

    mesh.allocate_field("density", conservative=True)
    for patch in mesh.local_patches:
        s, angle = patch.local_cell_centers(mesh, "density")[:2]
        patch.field("density").local[...] = 1.0 + s + np.sin(angle)
    before = mesh.integral("density")
    mesh.restrict("density")
    assert mesh.integral("density") == pytest.approx(before, rel=1e-12)
    tags = {0: np.zeros((8, 16, 8)[:ndim], dtype=bool)}
    tags[0][5:8, 3:9] = tags[0][:2, 9:12] = True
    # the volumes are quadratures: those of the fine cells add up to it, not to round-off
    after = mesh.regrid(tags).integral("density")
    assert after == pytest.approx(before, rel=1e-6)

    logical = random_points(ndim)
    logical[0][:200], logical[0][200:400] = 0.1, 1.0  # on both end surfaces
    points = mapping.physical(logical)
    mesh = refined()
    nodes = CompositeNodes(mesh)
    mesh.allocate_field("charge", centering="node", halo=1)
    mesh.deposit(*points, np.ones(2000), "charge")
    mesh.accumulate_halos("charge")
    assert nodes.from_patches("charge").sum() == pytest.approx(2000.0, rel=1e-12)
    mesh.allocate_field("label", centering="node", halo=1)
    nodes.to_patches(mapping.inverse(tuple(nodes.coordinates.T))[0], "label")
    mesh.exchange_halos("label")
    np.testing.assert_allclose(
        mesh.interpolate(*points, "label"), logical[0], atol=1e-12
    )


@pytest.mark.parametrize("refined", [False, True])
def test_the_poisson_solve_is_second_order(refined: bool) -> None:
    errors = poisson_errors(solovev(), refined=refined)
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5


def test_the_grad_shafranov_solve_gives_back_the_flux() -> None:
    errors = []
    mapping = solovev()
    for n in (8, 16, 32):
        mesh = AMRHierarchy(
            (n, 2 * n), mapping.bounds, periodic=(False, True), map=mapping
        )
        nodes = CompositeNodes(mesh)
        radius, height = nodes.coordinates.T
        solver = NodalPoisson(
            mesh,
            faces={"x_lower": Dirichlet(0.01), "x_upper": Dirichlet(1.0)},
            backend="lu",
            mass="consistent",
            coefficient=1.0 / radius[nodes.cell_corners].mean(axis=1),
        )
        psi = solver.solve(source=-2.0 * (KAPPA**2 + 1.0) * radius / EDGE**2)
        errors.append(np.sqrt(np.mean((psi - normalised_flux(radius, height)) ** 2)))
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5


# From polarfeec -------------------------------------------------------------------#
class Equilibrium:
    """Solov'ev's equilibrium behind the one method of ``polarfeec.Equilibrium`` in use."""

    def __init__(self, sense: float = 1.0, ripple: float = 0.0) -> None:
        self.sense, self.ripple = sense, ripple

    def to_cartesian(self, logical):
        rho, y, z = np.moveaxis(np.asarray(logical), -1, 0)
        radius, height = surface(rho, self.sense * TURN * y)
        radius = radius + self.ripple * np.sin(TURN * z)
        return np.stack(
            [radius * np.cos(TURN * z), radius * np.sin(TURN * z), height], axis=-1
        )


@pytest.mark.parametrize("sense", [1.0, -1.0])
def test_the_table_comes_from_an_equilibrium(sense: float) -> None:
    mapping = FluxSurfaceMap.from_polarfeec(Equilibrium(sense))
    s, angle = random_points(2)
    # the angle runs counterclockwise from the same origin, whatever that of the source
    np.testing.assert_allclose(
        mapping.physical((s, angle)), surface(s, angle), atol=1e-6
    )
    assert mapping.bounds == ((0.1, 1.0), (0.0, TURN))
    chosen = FluxSurfaceTorus(
        FluxSurfaceMap.from_polarfeec(
            Equilibrium(sense), labels=np.linspace(0.3, 0.8, 9), num_angle=48
        )
    )
    assert chosen.ndim == 3 and chosen.bounds[0] == pytest.approx((0.3, 0.8))


def test_an_equilibrium_that_is_not_axisymmetric_is_refused() -> None:
    with pytest.raises(ValueError, match="not axisymmetric"):
        FluxSurfaceMap.from_polarfeec(Equilibrium(ripple=0.01))


def test_a_path_is_read_by_polarfeec(monkeypatch) -> None:
    read = []
    stand_in = types.ModuleType("polarfeec")
    stand_in.load_equilibrium = lambda path: read.append(path) or Equilibrium()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polarfeec", stand_in)
    assert FluxSurfaceMap.from_polarfeec(Path("g1.1")).bounds[0] == (0.1, 1.0)
    assert read == [Path("g1.1")]
    monkeypatch.setitem(sys.modules, "polarfeec", None)
    with pytest.raises(ImportError, match="uv pip install"):
        FluxSurfaceMap.from_polarfeec("g1.1")


def write_geqdsk(path, num: int = 129) -> None:
    """Solov'ev's equilibrium as a G-EQDSK file (COCOS 1, the flux ``normalised_flux``)."""
    radius, height = np.linspace(1.2, 4.4, num), np.linspace(-3.0, 3.0, num)
    flux = normalised_flux(radius[:, None], height)
    # mu_0 R J_phi = 2 (kappa^2 + 1) R^2 / EDGE^2, integrated over the plasma
    cell = (radius[1] - radius[0]) * (height[1] - height[0])
    current = 2.0 * (KAPPA**2 + 1.0) / EDGE**2 / (4e-7 * np.pi)
    current *= cell * np.sum(np.where(flux < 1.0, radius[:, None], 0.0))
    flat = np.zeros(num)
    header = [3.2, 6.0, MAJOR, 1.2, 0.0, MAJOR, 0.0, 0.0, 1.0, 5.0]
    header += [current, 0.0, 0.0, MAJOR, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    blocks = (header, flat + 15.0, flat, flat, flat, flux.T.ravel(), flat)
    with open(path, "w") as file:
        file.write(f"{'  SOLOVEV':<48}{0:4d}{num:4d}{num:4d}\n")
        for block in blocks:
            for start in range(0, len(block), 5):
                file.write("".join(f"{v:16.9E}" for v in block[start : start + 5]))
                file.write("\n")
        file.write("    0    0\n")


def test_a_polarfeec_without_the_tokamak_import_says_so(tmp_path, monkeypatch) -> None:
    """Its error does not name the format; any other error of polarfeec is passed on."""
    known = "a GVEC run directory or a DESC file"

    def load(path):
        raise RuntimeError(f"cannot tell which code wrote {path}: expected {known}")

    fake = types.ModuleType("polarfeec")
    fake.load_equilibrium = load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "polarfeec", fake)
    with pytest.raises(ValueError, match="need its tokamak import"):
        FluxSurfaceMap.from_polarfeec(tmp_path / "g000001.01000")
    known += ", an IMAS or a G-EQDSK file"
    with pytest.raises(RuntimeError, match="cannot tell"):
        FluxSurfaceMap.from_polarfeec(tmp_path / "g000001.01000")


def test_the_map_of_a_geqdsk_file(tmp_path) -> None:
    """The whole chain, with a polarfeec that has the tokamak import.

    CI has no polarfeec: run this by hand with one (1 to 2 minutes, Julia included).
    """
    polarfeec = pytest.importorskip("polarfeec")
    (tmp_path / "unknown").write_text("no equilibrium")
    with pytest.raises(Exception, match="cannot tell") as unknown:
        polarfeec.load_equilibrium(tmp_path / "unknown")
    if "IMAS" not in str(unknown.value):  # the formats it knows
        pytest.skip("this polarfeec has no tokamak import (polarfeec.jl!104)")
    write_geqdsk(tmp_path / "g000001.01000")
    plane = FluxSurfaceMap.from_polarfeec(tmp_path / "g000001.01000")
    for ndim in (3, 2):
        mapping = plane if ndim == 2 else FluxSurfaceTorus(plane)
        check_map(mapping, random_points(ndim))
    s, angle = np.meshgrid(
        np.linspace(0.1, 1.0, 101), np.linspace(0.0, TURN, 777), indexing="ij"
    )
    flux = normalised_flux(*mapping.physical((s, angle)))
    assert np.max(np.ptp(flux, axis=1)) < 1e-5
    errors = poisson_errors(mapping, cells=(16, 32, 64))
    assert errors[0] / errors[1] > 3.5 and errors[1] / errors[2] > 3.5
