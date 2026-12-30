"""The iterative multigrid matrix over domains, maps, ratios, dimensions and levels.

Every case builds one hierarchy, solves ``-laplacian(u) + u = f`` with the direct LU
and again with ``backend="multigrid"``, and checks that the iterative solve reaches the
direct one.  The matrix covers dimensions 1 to 3, the box, annulus, core-disc, tokamak,
Miller, square-ring and flux-surface domains, identity, analytic and bicubic-table maps,
ratios 2, 3 and (2, 4), and zero to one refinement levels, plus a few two-level mapped
hierarchies.  Nodal multigrid runs both the stencil path on Cartesian boxes and the
composite path on mapped hierarchies; cell multigrid builds its coarse cell levels on
the mapped lattice.
"""

from __future__ import annotations

import numpy as np
import pytest

from patchwork import CellOperator, Dirichlet, NodalPoisson
from patchwork.solvers.multigrid import MultigridBackend
from patchwork.spaces.boundaries import faces_of
from patchwork.tests.unit.test_solve_matrix import _manufactured, _mesh

DOMAINS_2D = (
    "box",
    "annulus",
    "core_disc",
    "tokamak",
    "miller",
    "square_ring",
    "flux_surface",
)
DOMAINS_3D = ("box", "annulus", "core_disc", "tokamak", "flux_surface")


def _resolution(domain: str, dims: int) -> int:
    if dims == 1:
        return 16
    if dims == 3:
        return 4 if domain == "annulus" else 6
    if domain in ("box", "annulus", "miller", "square_ring", "flux_surface"):
        return 8
    return 12 if domain in ("core_disc", "tokamak") else 8


def _kinds(domain: str, dims: int) -> tuple[str, ...]:
    if domain == "box":
        kinds = ("identity", "analytic")
        return kinds + (("table",) if dims == 2 else ())
    return ("analytic", "table") if dims == 2 else ("analytic",)


def _cases() -> list:
    cases = []
    for ratio in (2, 3):
        for level in (0, 1):
            cases.append(
                pytest.param(
                    "box",
                    1,
                    "identity",
                    ratio,
                    level,
                    id=f"1d-box-identity-r{ratio}-L{level}",
                )
            )
    for dims, domains in ((2, DOMAINS_2D), (3, DOMAINS_3D)):
        ratios = (2, 3, (2, 4)) if dims == 2 else (2, 3)
        for domain in domains:
            for kind in _kinds(domain, dims):
                for ratio in ratios:
                    for level in (0, 1):
                        name = f"{dims}d-{domain}-{kind}-r{ratio}-L{level}"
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


def _faces(mesh, exact):
    return {
        name: Dirichlet(lambda *points: exact(*points))
        for name, (axis, _) in faces_of(mesh.ndim).items()
        if not mesh.periodic[axis]
    }


def _nodal_solve(mesh, exact, source):
    faces = _faces(mesh, exact)
    direct = NodalPoisson(mesh, faces=faces, reaction=1.0, backend="lu")
    points = direct.nodes.coordinates.T
    right = source(*points)
    expected = direct.solve(right)
    iterative = NodalPoisson(
        mesh, faces=faces, reaction=1.0, backend="multigrid", nodes=direct.nodes
    )
    found = iterative.solve(right)
    return expected, found, iterative.solver.iterations


def _cell_solve(mesh, exact, source):
    faces = _faces(mesh, exact)
    direct = CellOperator(mesh, faces=faces, reaction=1.0, backend="lu")
    points = direct.cells.centers.T
    right = source(*points)
    expected = direct.solve(right)
    iterative = CellOperator(mesh, faces=faces, reaction=1.0, backend="multigrid")
    found = iterative.solve(right)
    assert iterative.last_solve == "iterative"
    return expected, found, iterative.solver.iterations


@pytest.mark.parametrize(("domain", "dims", "kind", "ratio", "level"), _cases())
def test_the_nodal_multigrid_matrix_matches_the_lu(
    domain, dims, kind, ratio, level
) -> None:
    mesh = _mesh(domain, dims, kind, ratio, level, _resolution(domain, dims))
    exact, source = _manufactured(dims)
    expected, found, iterations = _nodal_solve(mesh, exact, source)
    scale = max(float(np.abs(expected).max()), 1.0)
    assert float(np.abs(found - expected).max()) <= 1.0e-6 * scale
    assert 0 < iterations <= 40, (domain, dims, kind, ratio, level, iterations)


@pytest.mark.parametrize(("domain", "dims", "kind", "ratio", "level"), _cases())
def test_the_cell_multigrid_matrix_matches_the_lu(
    domain, dims, kind, ratio, level
) -> None:
    mesh = _mesh(domain, dims, kind, ratio, level, _resolution(domain, dims))
    exact, source = _manufactured(dims)
    expected, found, iterations = _cell_solve(mesh, exact, source)
    scale = max(float(np.abs(expected).max()), 1.0)
    assert float(np.abs(found - expected).max()) <= 1.0e-6 * scale
    assert 0 < iterations <= 40, (domain, dims, kind, ratio, level, iterations)


@pytest.mark.parametrize(
    ("domain", "kind", "ratio", "n"),
    [
        ("box", "analytic", 2, 8),
        ("annulus", "analytic", 2, 8),
        ("annulus", "table", 3, 8),
        ("core_disc", "analytic", 2, 12),
        ("tokamak", "table", 3, 12),
        ("square_ring", "analytic", 2, 16),
    ],
)
def test_two_level_mapped_hierarchies_take_both_multigrids(
    domain, kind, ratio, n
) -> None:
    """A second nested patch keeps the iterative solves close to the LU."""
    mesh = _mesh(domain, 2, kind, ratio, 2, n)
    assert mesh.max_level == 2
    exact, source = _manufactured(2)
    for solve in (_nodal_solve, _cell_solve):
        expected, found, iterations = solve(mesh, exact, source)
        scale = max(float(np.abs(expected).max()), 1.0)
        assert float(np.abs(found - expected).max()) <= 1.0e-6 * scale
        assert 0 < iterations <= 60, (solve.__name__, domain, kind, ratio, iterations)


@pytest.mark.parametrize("kind", ["analytic", "table"])
@pytest.mark.parametrize("ratio", [2, 3, (2, 4)], ids=["2", "3", "2x4"])
def test_a_stretched_mapped_hierarchy_takes_geometric_coarsening(kind, ratio) -> None:
    """A small coarsest level forces the geometric path on the stretched annulus."""
    mesh = _mesh("annulus", 2, kind, ratio, 1, 8)
    exact, source = _manufactured(2)
    faces = _faces(mesh, exact)
    direct = NodalPoisson(mesh, faces=faces, reaction=1.0)
    points = direct.nodes.coordinates.T
    right = source(*points)
    expected = direct.solve(right)
    iterative = NodalPoisson(
        mesh,
        faces=faces,
        reaction=1.0,
        backend=MultigridBackend(coarsest_unknowns=20),
    )
    found = iterative.solve(right)
    solver = iterative.solver
    assert solver._geometric == (ratio != 3)
    if solver._geometric:
        # the strong radial axis halves while the refinement level and its box stay
        assert solver.hierarchies
        assert all(hierarchy.max_level == 1 for hierarchy in solver.hierarchies)
    scale = max(float(np.abs(expected).max()), 1.0)
    assert float(np.abs(found - expected).max()) <= 1.0e-6 * scale
    assert 0 < solver.iterations <= 20, (kind, ratio, solver.iterations)
