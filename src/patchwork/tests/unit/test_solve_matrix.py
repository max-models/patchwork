"""Manufactured Poisson solves across the cross product of mesh and map options.

Every case solves ``-laplacian(u) + u = f`` with ``u(x) = sin(k . x)`` and
``f = (|k|^2 + 1) u``, on two resolutions at the same refinement level, and checks
second order in the volume-weighted L2 norm.  The matrix covers dimensions 1 to 3,
the box, annulus, core-disc, tokamak and flux-surface domains, identity, analytic
and bicubic-table maps, ratios 2, 3 and (2, 4), and zero to two refinement levels.

The nodal solver takes every mapped domain.  The cell-centred operator takes every
orthogonal domain (the Cartesian box and the annulus, in 1 to 3 dimensions) and, in
two dimensions, the non-orthogonal Colella, core-disc, tokamak, Miller, square-ring
and flux-surface maps, including table maps of them.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    CellOperator,
    ColellaMap,
    CoreDiscMap,
    Dirichlet,
    FluxSurfaceMap,
    FluxSurfaceTorus,
    IdentityMap,
    MillerMap,
    NodalPoisson,
    SquareRingMap,
    TableMap,
    TokamakMap,
)
from patchwork.spaces.boundaries import faces_of

TURN = 2.0 * np.pi
DOMAINS = ("box", "annulus", "core_disc", "tokamak", "flux_surface")
#: The pair of base cell counts per axis, with the refined patches aligned to the ratio.
RESOLUTIONS = {
    ("box", 1, 2): (8, 16),
    ("box", 1, 3): (12, 24),
    ("box", 2, 2): (8, 16),
    ("box", 2, 3): (6, 12),
    ("box", 2, (2, 4)): (8, 16),
    ("box", 3, 2): (4, 8),
    ("box", 3, 3): (6, 12),
    ("annulus", 2, 2): (8, 16),
    ("annulus", 2, 3): (6, 12),
    ("annulus", 2, (2, 4)): (8, 16),
    ("annulus", 3, 2): (4, 8),
    ("annulus", 3, 3): (6, 12),
    ("core_disc", 2, 2): (12, 24),
    ("core_disc", 2, 3): (6, 12),
    ("core_disc", 2, (2, 4)): (12, 24),
    ("core_disc", 3, 2): (6, 12),
    ("core_disc", 3, 3): (6, 12),
    ("tokamak", 2, 2): (12, 24),
    ("tokamak", 2, 3): (6, 12),
    ("tokamak", 2, (2, 4)): (16, 32),
    ("tokamak", 3, 2): (6, 12),
    ("tokamak", 3, 3): (6, 12),
    ("flux_surface", 2, 2): (8, 16),
    ("flux_surface", 2, 3): (6, 12),
    ("flux_surface", 2, (2, 4)): (8, 16),
    ("flux_surface", 3, 2): (4, 8),
    ("flux_surface", 3, 3): (4, 8),
    ("miller", 2, 2): (8, 16),
    ("miller", 2, 3): (6, 12),
    ("miller", 2, (2, 4)): (8, 16),
    ("square_ring", 2, 2): (16, 32),
    ("square_ring", 2, 3): (12, 24),
    ("square_ring", 2, (2, 4)): (16, 32),
}


def _solovev() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surfaces of Solov'ev's equilibrium, in closed form."""
    major, kappa = 3.0, 1.7
    edge = 0.5 * kappa * ((major + 1.0) ** 2 - major**2)
    labels = np.linspace(0.2, 1.0, 33)
    angles = TURN * np.arange(64) / 64
    c = edge * labels[:, None]
    radius = np.sqrt(major**2 + 2.0 * c * np.cos(angles) / kappa)
    return labels, radius, c * np.sin(angles) / radius


def _analytic_map(domain: str, ndim: int):
    if domain == "box":
        return None if ndim == 1 else ColellaMap(ndim, amplitude=0.05)
    if domain == "annulus":
        return AnnulusMap(ndim)
    if domain == "core_disc":
        return CoreDiscMap(ndim)
    if domain == "tokamak":
        return TokamakMap(ndim)
    if domain == "miller":
        return MillerMap(2)
    if domain == "square_ring":
        return SquareRingMap()
    plane = FluxSurfaceMap(*_solovev())
    return plane if ndim == 2 else FluxSurfaceTorus(plane)


def _base_shape(domain: str, dims: int, n: int) -> tuple[int, ...]:
    if domain == "box":
        shape = (n,) * dims
    elif domain == "annulus":
        shape = (n, 2 * n) + ((n,) if dims == 3 else ())
    elif domain in ("core_disc", "tokamak"):
        shape = (n, n) if dims == 2 else (n, n, 2 * n)
    elif domain in ("miller", "square_ring"):
        shape = (n, 2 * n)
    else:
        shape = (n, 2 * n) if dims == 2 else (n, 2 * n, 2 * n)
    if domain in ("core_disc", "tokamak"):
        # the kinks of the map at 1/3 and 2/3 must be faces of the base cells
        shape = tuple(int(round(k / 3)) * 3 for k in shape[:2]) + shape[2:]
    return shape


def _map_for(domain: str, ndim: int, kind: str, shape: tuple[int, ...]):
    if domain == "box" and kind == "identity":
        return IdentityMap(ndim)
    source = _analytic_map(domain, ndim)
    if kind == "analytic":
        return source
    if kind == "table":
        assert ndim == 2
        return TableMap(source, cells=shape)
    raise ValueError(kind)


def _mesh(domain, dims, kind, ratio, level, n) -> AMRHierarchy:
    shape = _base_shape(domain, dims, n)
    mapping = _map_for(domain, dims, kind, shape)
    source = mapping if mapping is not None else _analytic_map(domain, dims)
    mesh = AMRHierarchy(
        shape,
        source.bounds,
        periodic=source.periodic,
        map=mapping,
        refinement_ratio=ratio,
    )
    if level == 0:
        return mesh
    if ratio == 3:
        f1, f2 = (1 / 3, 2 / 3), (4 / 9, 5 / 9)
    elif ratio == 2 and domain in ("core_disc", "tokamak"):
        f1, f2 = (1 / 3, 2 / 3), (5 / 12, 7 / 12)
    elif ratio == 2 and domain == "flux_surface" and dims == 3:
        f1, f2 = (1 / 3, 2 / 3), (5 / 12, 7 / 12)
    else:
        f1, f2 = (1 / 4, 3 / 4), (3 / 8, 5 / 8)

    def aligned(shape_at_level, r, fraction):
        return [
            int(round(shape_at_level[a] * fraction / r[a])) * r[a] for a in range(dims)
        ]

    ls1, r1 = mesh.level_shape(1), mesh.level_ratio(1)
    lo1 = aligned(ls1, r1, f1[0])
    hi1 = aligned(ls1, r1, f1[1])
    mesh.add_patch(1, list(zip(lo1, hi1, strict=True)))
    if level >= 2:
        ls2, r2 = mesh.level_shape(2), mesh.level_ratio(2)
        if dims == 3 and (ratio == 3 or domain == "flux_surface"):
            # a narrow central patch in 3D keeps the solve small
            divisor = 18 if ratio == 3 else 8
            lo2, hi2 = [], []
            for a in range(dims):
                width = max(r2[a], (ls2[a] // divisor // r2[a]) * r2[a])
                lo = (((ls2[a] - width) // 2) // r2[a]) * r2[a]
                lo2.append(lo)
                hi2.append(lo + width)
        else:
            lo2 = aligned(ls2, r2, f2[0])
            hi2 = aligned(ls2, r2, f2[1])
        lo2 = [max(lo2[a], lo1[a] * r2[a]) for a in range(dims)]
        hi2 = [min(hi2[a], hi1[a] * r2[a]) for a in range(dims)]
        mesh.add_patch(2, list(zip(lo2, hi2, strict=True)))
    return mesh


def _manufactured(ndim: int):
    wave = np.array([0.7, -0.4, 0.3][:ndim]) * 1.1
    scale = float(np.sum(wave**2)) + 1.0

    def exact(*points):
        return np.sin(sum(wave[i] * points[i] for i in range(ndim)))

    def source(*points):
        return scale * exact(*points)

    return exact, source


def _error(mesh: AMRHierarchy, solver: str) -> tuple[float, float]:
    exact, source = _manufactured(mesh.ndim)
    faces = {
        name: Dirichlet(lambda *points: exact(*points))
        for name, (axis, _) in faces_of(mesh.ndim).items()
        if not mesh.periodic[axis]
    }
    start = time.perf_counter()
    if solver == "nodal":
        operator = NodalPoisson(
            mesh, faces=faces, mass="consistent", reaction=1.0, backend="lu"
        )
        points, volume = operator.nodes.coordinates.T, operator.nodes.volumes
    else:
        operator = CellOperator(
            mesh, faces=faces, diffusion=1.0, reaction=1.0, backend="lu"
        )
        points, volume = operator.cells.centers.T, operator.cells.volumes
    found = operator.solve(source(*points))
    elapsed = time.perf_counter() - start
    difference = found - exact(*points)
    error = float(np.sqrt(np.sum(difference**2 * volume)))
    return error, elapsed


def _check(domain, dims, kind, ratio, level, solver) -> None:
    coarse, fine = RESOLUTIONS[(domain, dims, ratio)]
    errors, times = [], []
    for count in (coarse, fine):
        error, elapsed = _error(_mesh(domain, dims, kind, ratio, level, count), solver)
        errors.append(error)
        times.append(elapsed)
        # a tiny case that takes tens of seconds is a pathological slowdown
        assert elapsed < 30.0, (domain, dims, kind, ratio, level, solver, elapsed)
    order = float(np.log2(errors[0] / errors[1]))
    assert order > 1.7, (
        domain,
        dims,
        kind,
        ratio,
        level,
        solver,
        errors,
        order,
        times,
    )


def _nodal_cases():
    cases = []
    for domain in DOMAINS:
        dims_list = (1, 2, 3) if domain == "box" else (2, 3)
        for dims in dims_list:
            ratios = [2, 3] + ([(2, 4)] if dims == 2 else [])
            kinds = ["identity"] if domain == "box" else ["analytic"]
            if dims >= 2 and domain == "box":
                kinds.append("analytic")
            if dims == 2:
                kinds.append("table")
            for ratio in ratios:
                for kind in kinds:
                    for level in (0, 1, 2):
                        name = f"{domain}-{dims}d-{kind}-r{ratio}-L{level}"
                        cases.append(
                            pytest.param(
                                domain,
                                dims,
                                kind,
                                ratio,
                                level,
                                id=name.replace(" ", ""),
                            )
                        )
    return cases


def _cell_cases():
    cases = []
    for dims in (1, 2, 3):
        ratios = [2, 3] + ([(2, 4)] if dims == 2 else [])
        for ratio in ratios:
            for level in (0, 1, 2):
                name = f"box-{dims}d-identity-r{ratio}-L{level}"
                cases.append(
                    pytest.param(
                        "box", dims, "identity", ratio, level, id=name.replace(" ", "")
                    )
                )
    for dims in (2, 3):
        ratios = [2, 3] + ([(2, 4)] if dims == 2 else [])
        for ratio in ratios:
            for level in (0, 1, 2):
                name = f"annulus-{dims}d-analytic-r{ratio}-L{level}"
                cases.append(
                    pytest.param(
                        "annulus",
                        dims,
                        "analytic",
                        ratio,
                        level,
                        id=name.replace(" ", ""),
                    )
                )
    # non-orthogonal maps: the cell operator reconstructs the physical gradient
    # across faces and kinks, with analytic and table maps in two dimensions
    for domain in (
        "box",
        "core_disc",
        "tokamak",
        "miller",
        "square_ring",
        "flux_surface",
    ):
        for kind in ("analytic", "table"):
            for ratio in (2, 3, (2, 4)):
                for level in (0, 1, 2):
                    name = f"{domain}-2d-{kind}-r{ratio}-L{level}"
                    cases.append(
                        pytest.param(
                            domain, 2, kind, ratio, level, id=name.replace(" ", "")
                        )
                    )
    return cases


@pytest.mark.parametrize(("domain", "dims", "kind", "ratio", "level"), _nodal_cases())
def test_the_nodal_matrix_is_second_order(domain, dims, kind, ratio, level) -> None:
    """NodalPoisson on every domain, map, ratio, dimension and level."""
    _check(domain, dims, kind, ratio, level, "nodal")


@pytest.mark.parametrize(("domain", "dims", "kind", "ratio", "level"), _cell_cases())
def test_the_cell_matrix_is_second_order(domain, dims, kind, ratio, level) -> None:
    """CellOperator on the orthogonal maps (Cartesian box and annulus)."""
    _check(domain, dims, kind, ratio, level, "cell")
