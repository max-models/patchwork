"""Tests for the geometric multigrid over the patches (`MultigridBackend`)."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    CompositeNodes,
    CoreDiscMap,
    Dirichlet,
    EmbeddedDirichlet,
    MultigridBackend,
    Neumann,
    NodalPoisson,
    Shaped,
    Torus,
)
from patchwork.solvers.multigrid import (
    _orphans,
    _unknowns,
    coarser_hierarchies,
    prolongation,
)
from patchwork.spaces.boundaries import EmbeddedNeumann


def _nested(n: int, levels: int, **kwargs) -> AMRHierarchy:
    """``n`` x ``n`` base cells and ``levels`` patches, each over the middle of the last."""
    mesh = AMRHierarchy(base_shape=(n, n), **kwargs)
    lower, upper = n // 4, 3 * n // 4
    for level in range(1, levels + 1):
        width = upper - lower
        lower, upper = 2 * lower + width // 2, 2 * lower + 3 * width // 2
        lower, upper = lower - lower % 2, upper - upper % 2
        mesh.add_patch(level=level, box=((lower, upper), (lower, upper + 2)))
    return mesh


def _tensor(solver: NodalPoisson) -> np.ndarray:
    """A smooth, anisotropic, positive definite coefficient per leaf cell."""
    x, y = solver.nodes.cell_centers.T
    tensor = np.zeros((x.size, 2, 2))
    tensor[:, 0, 0] = 1.0 + 10.0 * x * y
    tensor[:, 1, 1] = 1.0 + 5.0 * np.sin(3.0 * x) ** 2
    tensor[:, 0, 1] = tensor[:, 1, 0] = 0.3 * np.cos(y)
    return tensor


def _source(solver: NodalPoisson) -> np.ndarray:
    x, y = solver.nodes.coordinates.T
    return np.cos(3.0 * x) * np.sin(2.0 * np.pi * y)


def _iterations(n: int, levels: int, periodic: bool = False) -> tuple[int, float]:
    mesh = _nested(n, levels, periodic=(periodic, periodic))
    solver = NodalPoisson(mesh, backend="multigrid")
    solver.set_coefficient(_tensor(solver))
    potential = solver.solve(_source(solver))
    error = 0.0
    if not periodic:
        direct = NodalPoisson(mesh, nodes=solver.nodes, coefficient=_tensor(solver))
        exact = direct.solve(_source(solver))
        error = float(abs(potential - exact).max() / abs(exact).max())
    return solver.solver.iterations, error


@pytest.mark.parametrize("periodic", [False, True])
def test_iterations_do_not_grow_with_levels_or_cells(periodic: bool) -> None:
    counts = {}
    for n in (32, 64):
        for levels in (0, 1, 2, 3):
            counts[n, levels], error = _iterations(n, levels, periodic)
            assert error < 1e-9
    assert max(counts.values()) <= 13
    assert max(counts.values()) - min(counts.values()) <= 3


def test_the_spaces_are_nested_and_the_interpolation_exact_for_linears() -> None:
    mesh = _nested(16, 2)
    hierarchies = coarser_hierarchies(mesh, unknowns=50)
    # two levels dropped, then the base level halved twice (16 -> 8 -> 4)
    assert [h.max_level for h in hierarchies] == [1, 0, 0, 0]
    assert [h.base_shape for h in hierarchies[1:]] == [(16, 16), (8, 8), (4, 4)]
    # Neumann faces: every node is an unknown (a Dirichlet face's nodes are not,
    # and the coarse correction is zero there)
    faces = {
        face: Neumann(0.0) for face in ("x_lower", "x_upper", "y_lower", "y_upper")
    }
    solver = NodalPoisson(mesh, faces=faces, backend="multigrid")
    fine, fine_unknowns = solver.nodes, solver.free
    for hierarchy in hierarchies:
        coarse = CompositeNodes(hierarchy)
        coarse_unknowns = _unknowns(coarse, solver.system)
        matrix = prolongation(coarse, coarse_unknowns, fine, fine_unknowns)
        x, y = coarse.coordinates[coarse_unknowns].T
        fx, fy = fine.coordinates[fine_unknowns].T
        assert np.allclose(matrix @ (2.0 * x - y + 1.0), 2.0 * fx - fy + 1.0)
        fine, fine_unknowns = coarse, coarse_unknowns


def test_conditions_layouts_and_masses_match_the_lu() -> None:
    body = EmbeddedDirichlet(
        lambda points: (points[0] - 0.3) ** 2 + (points[1] - 0.6) ** 2 < 0.02, 1.0
    )
    cases = [
        ({"faces": {"x_lower": Neumann(1.0), "y_upper": Dirichlet(0.5)}}, (32, 32), {}),
        ({"mass": "consistent"}, (32, 32), {}),
        ({"embedded": (body,)}, (32, 32), {}),
        ({}, (32, 32), {"refinement_ratio": 4}),
        ({}, (32, 32), {"geometry": "cylindrical"}),
        ({}, (32, 32), {"base_boxes": [((0, 32), (0, 16)), ((0, 16), (16, 32))]}),
        ({}, (30, 34), {}),
    ]
    for options, shape, mesh_options in cases:
        mesh = AMRHierarchy(base_shape=shape, **mesh_options)
        ratio = mesh.refinement_ratio
        mesh.add_patch(level=1, box=((4 * ratio, 12 * ratio), (2 * ratio, 10 * ratio)))
        direct = NodalPoisson(mesh, **options)
        source = _source(direct)
        exact = direct.solve(source)
        multigrid = NodalPoisson(
            mesh, nodes=direct.nodes, backend="multigrid", **options
        )
        assert np.allclose(multigrid.solve(source), exact, atol=1e-9 * abs(exact).max())
        assert multigrid.solver.iterations <= 20, (options, mesh_options)


def test_mapped_coarse_hierarchies_keep_the_map_and_its_kinks() -> None:
    cases = {
        "annulus": ((32, 32), (2, 2)),
        "tokamak": ((24, 24), (3, 3)),
        "square_ring": ((24, 16), (6, 4)),
    }
    for name, (shape, last) in cases.items():
        mesh = AMRHierarchy(base_shape=shape, map=name)
        hierarchies = coarser_hierarchies(mesh, unknowns=1)
        assert hierarchies
        assert all(hierarchy.map is mesh.map for hierarchy in hierarchies)
        assert all(hierarchy.mapped for hierarchy in hierarchies)
        assert hierarchies[-1].base_shape == last


def test_a_stretched_map_coarsens_its_strong_axes_and_keeps_patches() -> None:
    torus = Torus(Shaped(CoreDiscMap(2), major_radius=1.0, minor_radius=0.5))
    mesh = AMRHierarchy((12, 12, 6), refinement_ratio=2, map=torus)
    mesh.add_patch(level=1, box=((8, 16), (8, 16), (4, 8)))
    solver = NodalPoisson(mesh, backend="multigrid")
    assert [h.base_shape for h in solver.solver.hierarchies] == [(6, 6, 6)]
    assert all(h.max_level == 1 for h in solver.solver.hierarchies)
    source = np.cos(3.0 * solver.nodes.coordinates[:, 0])
    exact = NodalPoisson(mesh).solve(source)
    assert np.allclose(solver.solve(source), exact, atol=1e-8 * abs(exact).max())
    assert solver.solver.iterations <= 12


def test_a_moved_geometrically_coarsened_mesh_matches_a_fresh_solver() -> None:
    torus = Torus(Shaped(CoreDiscMap(2), major_radius=1.0, minor_radius=0.5))

    def mesh(box):
        refined = AMRHierarchy((24, 24, 12), refinement_ratio=2, map=torus)
        refined.add_patch(level=1, box=box)
        return refined

    old = NodalPoisson(mesh(((16, 32), (16, 32), (8, 16))), backend="multigrid")
    assert old.solver._geometric
    moved = old.rebuild(mesh(((20, 36), (16, 32), (8, 16))))
    fresh = NodalPoisson(mesh(((20, 36), (16, 32), (8, 16))), backend="multigrid")
    source = np.cos(3.0 * fresh.nodes.coordinates[:, 0])
    assert moved.assembled_rows < fresh.assembled_rows
    assert moved.solver.coarse_rows
    assert np.allclose(moved.solve(source), fresh.solve(source), atol=1e-8)
    assert moved.solver.iterations <= fresh.solver.iterations + 1


def test_mapped_hierarchies_match_the_lu() -> None:
    cases = [
        ("annulus", 32, 1, {}),
        ("annulus", 32, 2, {"reaction": 2.0}),
        ("annulus", 32, 1, {"coefficient": 2.5}),
        (
            "annulus",
            32,
            1,
            {"faces": {"x_lower": Neumann(0.0), "x_upper": Dirichlet(1.0)}},
        ),
        ("tokamak", 24, 1, {}),
        ("core_disc", 24, 1, {}),
        ("colella", 16, 1, {}),
        ("square_ring", 16, 1, {}),
    ]
    for name, n, levels, options in cases:
        mesh = _nested(n, levels, map=name)
        direct = NodalPoisson(mesh, **options)
        source = _source(direct)
        exact = direct.solve(source)
        multigrid = NodalPoisson(
            mesh, nodes=direct.nodes, backend="multigrid", **options
        )
        potential = multigrid.solve(source)
        assert np.allclose(potential, exact, atol=1e-8 * abs(exact).max()), name
        assert multigrid.solver.iterations <= 50, (name, multigrid.solver.iterations)
        assert multigrid.solver.num_levels >= 2, name


def test_the_annulus_takes_line_smoothing() -> None:
    mesh = AMRHierarchy(base_shape=(32, 32), map="annulus")
    solver = NodalPoisson(mesh, backend="multigrid")
    assert solver.solver.levels[0]._lines is not None
    assert solver.solver.levels[0]._lines.axis == 0
    assert solver.solver.iterations <= 15
    source = _source(solver)
    exact = NodalPoisson(mesh).solve(source)
    assert np.allclose(solver.solve(source), exact, atol=1e-8 * abs(exact).max())
    assert solver.solver.iterations <= 15


def test_an_isotropic_box_keeps_point_smoothing() -> None:
    solver = NodalPoisson(_nested(32, 1), backend="multigrid")
    assert all(level._lines is None for level in solver.solver.levels)


def test_a_refined_annulus_takes_line_smoothing() -> None:
    mesh = _nested(32, 1, map="annulus")
    solver = NodalPoisson(mesh, backend="multigrid")
    assert solver.solver.levels[0]._lines is not None
    source = _source(solver)
    exact = NodalPoisson(mesh).solve(source)
    assert np.allclose(solver.solve(source), exact, atol=1e-8 * abs(exact).max())
    assert solver.solver.iterations <= 20


@pytest.mark.parametrize("name", ["annulus", "tokamak", "core_disc"])
def test_mapped_prolongation_matches_the_physical_inverse_map(name: str) -> None:
    mesh = _nested(24, 1, map=name)
    solver = NodalPoisson(mesh, backend="multigrid")
    fine, fine_unknowns = solver.nodes, solver.free
    for coarse, coarse_unknowns in solver.solver._spaces:
        logical = prolongation(coarse, coarse_unknowns, fine, fine_unknowns)
        points = fine.coordinates[fine_unknowns].T
        physical = coarse.evaluation(points) @ coarse.reduction[:, coarse_unknowns]
        assert np.abs((logical - physical).toarray()).max() < 1.0e-12
        fine, fine_unknowns = coarse, coarse_unknowns


@pytest.mark.parametrize(
    ("name", "center"),
    [("annulus", (1.5, 0.0)), ("tokamak", (3.0, 0.0))],
)
def test_a_body_on_a_mapped_mesh_matches_the_lu(name, center) -> None:
    mesh = _nested(24 if name == "tokamak" else 32, 1, map=name)
    body = EmbeddedDirichlet(
        lambda points: (
            (points[0] - center[0]) ** 2 + (points[1] - center[1]) ** 2 < 0.25**2
        ),
        1.0,
    )
    direct = NodalPoisson(mesh, embedded=[body])
    exact = direct.solve(np.ones(direct.nodes.num_nodes))
    multigrid = NodalPoisson(
        mesh, nodes=direct.nodes, backend="multigrid", embedded=[body]
    )
    potential = multigrid.solve(np.ones(direct.nodes.num_nodes))
    assert np.allclose(potential, exact, atol=1e-8 * abs(exact).max())
    assert multigrid.solver.iterations <= 50


def test_a_mapped_base_coarsens_on_its_lattice() -> None:
    mesh = AMRHierarchy(base_shape=(25, 25), map="colella")
    multigrid = NodalPoisson(mesh, backend=MultigridBackend(coarsest_unknowns=100))
    assert multigrid.solver.num_levels >= 2
    direct = NodalPoisson(mesh)
    source = _source(direct)
    exact = direct.solve(source)
    assert np.allclose(multigrid.solve(source), exact, atol=1e-9 * abs(exact).max())
    assert multigrid.solver.iterations <= 12


@pytest.mark.parametrize(
    ("name", "shape", "coarsest"),
    [("annulus", (8, 8, 4), 50), ("tokamak", (12, 12, 4), 100)],
)
def test_mapped_3d_multigrid_matches_the_lu(name, shape, coarsest) -> None:
    mesh = AMRHierarchy(base_shape=shape, map=name)
    multigrid = NodalPoisson(mesh, backend=MultigridBackend(coarsest_unknowns=coarsest))
    assert multigrid.solver.num_levels >= 2
    direct = NodalPoisson(mesh)
    source = np.cos(3.0 * direct.nodes.coordinates[:, 0])
    exact = direct.solve(source)
    assert np.allclose(multigrid.solve(source), exact, atol=1e-8 * abs(exact).max())


def test_a_line_and_a_box() -> None:
    line = AMRHierarchy(base_shape=(64,))
    line.add_patch(level=1, box=((40, 80),))
    box = AMRHierarchy(base_shape=(16, 16, 16))
    box.add_patch(level=1, box=((8, 24),) * 3)
    for mesh in (line, box):
        direct = NodalPoisson(mesh, coefficient=2.0)
        source = np.sin(np.pi * direct.nodes.coordinates[:, 0])
        exact = direct.solve(source)
        multigrid = NodalPoisson(
            mesh,
            nodes=direct.nodes,
            coefficient=2.0,
            backend=MultigridBackend(coarsest_unknowns=20),
        )
        assert np.allclose(multigrid.solve(source), exact, atol=1e-9 * abs(exact).max())
        assert multigrid.solver.num_levels > 2
        assert multigrid.solver.iterations <= 12


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_mesh_of_one_level_is_solved_directly(smoother: str) -> None:
    mesh = AMRHierarchy(base_shape=(8, 6, 5))
    direct = NodalPoisson(mesh)
    source = np.sin(np.pi * direct.nodes.coordinates[:, 0])
    multigrid = NodalPoisson(mesh, backend=MultigridBackend(smoother=smoother))
    assert multigrid.solver.num_levels == 1
    exact = direct.solve(source)
    assert np.allclose(multigrid.solve(source), exact, atol=1e-10 * abs(exact).max())


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_singular_operator_gives_the_solution_of_zero_mean(smoother: str) -> None:
    mesh = _nested(32, 1, periodic=(True, True))
    multigrid = NodalPoisson(mesh, backend=MultigridBackend(smoother=smoother))
    source = _source(multigrid)
    potential = multigrid.solve(source)
    volumes = multigrid.nodes.volumes
    assert abs(volumes @ potential) < 1e-12
    right = multigrid.load @ source
    residual = multigrid.matrix @ potential[multigrid.free] - (right - right.mean())
    assert np.linalg.norm(residual) < 1e-9 * np.linalg.norm(right)
    # a uniform periodic mesh: the FFT's answer
    uniform = AMRHierarchy(base_shape=(32, 32), periodic=(True, True))
    fft = NodalPoisson(uniform, backend="fft")
    multigrid = NodalPoisson(
        uniform, nodes=fft.nodes, backend=MultigridBackend(smoother=smoother)
    )
    source = _source(fft)
    assert np.allclose(multigrid.solve(source), fft.solve(source), atol=1e-10)


def test_set_coefficient_keeps_the_interpolations() -> None:
    mesh = _nested(32, 2)
    backend = MultigridBackend(rtol=1e-12, matrix_free=False)
    solver = NodalPoisson(mesh, backend=backend)
    built = solver.solver
    interpolations = built.interpolations
    solver.set_coefficient(_tensor(solver))
    assert solver.solver is built and solver.solver.interpolations is interpolations
    direct = NodalPoisson(mesh, nodes=solver.nodes, coefficient=_tensor(solver))
    source = _source(solver)
    assert np.allclose(solver.solve(source), direct.solve(source), atol=1e-11)


def test_one_cycle_is_a_preconditioner() -> None:
    import scipy.sparse.linalg

    mesh = _nested(32, 2)
    solver = NodalPoisson(mesh, backend="multigrid", coefficient=3.0)
    cycle = solver.solver
    b = solver.load @ _source(solver)
    # one V-cycle reduces the residual by a factor of about ten
    x = cycle.cycle(b)
    assert np.linalg.norm(b - solver.matrix @ x) < 0.2 * np.linalg.norm(b)
    x, info = scipy.sparse.linalg.cg(
        solver.matrix, b, rtol=1e-10, M=cycle.as_linear_operator()
    )
    assert info == 0
    assert np.allclose(x, cycle.solve(b), atol=1e-8 * abs(x).max())


def test_no_convergence_and_zero_right_hand_sides() -> None:
    mesh = _nested(32, 1)
    solver = NodalPoisson(mesh, backend=MultigridBackend(max_iterations=2))
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(_source(solver))
    assert not solver.solver.solve(np.zeros(solver.free.size)).any()
    body = EmbeddedDirichlet(lambda points: points[0] > 0.8, 1.0)
    bodies = NodalPoisson(
        mesh, embedded=(body,), backend=MultigridBackend(max_iterations=1)
    )
    assert not bodies.solver.solve(np.zeros(bodies.free.size)).any()
    with pytest.raises(RuntimeError, match="did not converge"):
        bodies.solve(_source(bodies))
    small = NodalPoisson(AMRHierarchy(base_shape=(8, 8)), backend="multigrid")
    assert small.solver.num_levels == 1
    assert "rtol=1e-10" in repr(MultigridBackend())


def _box_3d(shape: tuple[int, int, int], **kwargs) -> NodalPoisson:
    """A 3D box: Dirichlet on the x faces, Neumann on the others, a body in the middle."""
    mesh = AMRHierarchy(base_shape=shape)
    faces = {"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)}
    for face in ("y_lower", "y_upper", "z_lower", "z_upper"):
        faces[face] = Neumann(0.0)
    body = EmbeddedDirichlet(
        lambda p: (np.abs(p[0] - 0.5) < 0.06) & (p[1] ** 2 + p[2] ** 2 > 0.35**2), 0.3
    )
    return NodalPoisson(mesh, faces=faces, embedded=(body,), **kwargs)


def test_linear_interpolation_on_an_odd_lattice() -> None:
    from patchwork.solvers.multigrid import _linear_1d

    for n, coarse in ((2, [0, 1]), (3, [0, 2]), (6, [0, 2, 4, 5]), (7, [0, 2, 4, 6])):
        matrix = _linear_1d(n)
        assert matrix.shape == (n, len(coarse))
        line = 0.3 + 2.0 * np.arange(n)
        assert np.allclose(matrix @ line[coarse], line)  # exact for linears


@pytest.mark.parametrize("shape", [(24, 12, 12), (25, 13, 11)])
def test_odd_base_levels_coarsen_on_their_lattice(shape) -> None:
    """A base level `_halved` cannot coarsen goes on with linear interpolation on its nodes."""
    solver = _box_3d(shape, backend=MultigridBackend(rtol=1e-10, coarsest_unknowns=100))
    multigrid = solver.solver
    assert multigrid.num_levels >= 3
    direct = _box_3d(shape)
    source = np.ones(solver.nodes.num_nodes)
    assert np.allclose(solver.solve(source), direct.solve(source), atol=1e-8)
    assert multigrid.iterations < 30


def test_gauss_seidel_cycles_compiled_and_uncompiled_agree() -> None:
    import cunumpy as xp

    solver = _box_3d(
        (25, 13, 11),
        backend=MultigridBackend(
            smoother="gauss-seidel", smoothing_steps=1, coarsest_unknowns=100
        ),
    )
    multigrid = solver.solver
    assert multigrid._compiled is not None
    b = np.random.default_rng(0).standard_normal(multigrid.matrix.shape[0])
    arguments, multigrid._compiled = multigrid._compiled, None
    uncompiled = multigrid.cycle(b)
    multigrid._compiled = arguments
    results = []
    for implementation in ("numpy", "python", "pyccel"):
        try:
            with xp.kernels.use_host_kernel_implementation(implementation):
                results.append(multigrid.cycle(b))
        except Exception:  # noqa: BLE001 -- no Pyccel, or no compiler
            assert implementation == "pyccel"
    for result in results:
        assert np.allclose(
            result, uncompiled, rtol=0, atol=1e-12 * abs(uncompiled).max()
        )
    direct = _box_3d((25, 13, 11))
    source = np.ones(solver.nodes.num_nodes)
    assert np.allclose(solver.solve(source), direct.solve(source), atol=1e-8)
    with pytest.raises(ValueError, match="smoother"):
        MultigridBackend(smoother="jacobi").setup(solver.system)


def test_a_new_diagonal_is_taken_without_the_galerkin_product() -> None:
    """`update_diagonal`, `update_operator` and `set_reaction` give the levels of a full update."""
    import scipy.sparse as sparse

    from patchwork.solvers.multigrid import _galerkin_of_diagonal

    backend = MultigridBackend(
        smoother="gauss-seidel", smoothing_steps=1, coarsest_unknowns=100
    )
    solver = _box_3d((25, 13, 11), backend=backend)
    multigrid = solver.solver
    b = np.random.default_rng(1).standard_normal(multigrid.matrix.shape[0])
    reaction = np.random.default_rng(2).uniform(0.0, 50.0, solver.nodes.num_nodes)
    solver.set_reaction(reaction)  # through update(system): only the diagonal changed
    assert multigrid._diagonal_map is not None
    fast = multigrid.cycle(b)
    jacobian = multigrid.matrix.copy()
    multigrid._reference = None
    solver.set_reaction(reaction)  # a full update
    assert multigrid._diagonal_map is None
    full = multigrid.cycle(b)
    assert np.allclose(fast, full, rtol=0, atol=1e-12 * abs(full).max())
    solver.set_reaction(None)
    multigrid.update_diagonal(jacobian.diagonal())
    assert np.allclose(multigrid.cycle(b), full, rtol=0, atol=1e-12 * abs(full).max())
    multigrid.update_operator(jacobian)
    assert np.allclose(multigrid.cycle(b), full, rtol=0, atol=1e-12 * abs(full).max())
    # the map itself: P^T diag(d) P on the pattern
    p = multigrid.interpolations[0]
    d = np.random.default_rng(3).uniform(size=p.shape[0])
    pattern, mapping = _galerkin_of_diagonal(p, sparse.csr_matrix(p.T @ p))
    product = sparse.csr_matrix(
        (mapping @ d, pattern.indices, pattern.indptr), shape=pattern.shape
    )
    assert abs(product - p.T @ sparse.diags(d) @ p).max() < 1e-14
    # pairs that the coarse matrix does not hold are added to its pattern
    lacking = sparse.identity(p.shape[1], format="csr")
    pattern, mapping = _galerkin_of_diagonal(p, lacking)
    assert abs(pattern - lacking).max() == 0.0
    product = sparse.csr_matrix(
        (mapping @ d, pattern.indices, pattern.indptr), shape=pattern.shape
    )
    assert abs(product - p.T @ sparse.diags(d) @ p).max() < 1e-14
    multigrid._reference = None
    with pytest.raises(ValueError, match="full update"):
        multigrid.update_diagonal(jacobian.diagonal())


def test_a_singular_3d_box_with_the_compiled_cycle() -> None:
    """Neumann on every face: the compiled cycle's coarsest solve pins the constant."""
    mesh = AMRHierarchy(base_shape=(17, 9, 9))
    faces = {
        face: Neumann(0.0)
        for face in ("x_lower", "x_upper", "y_lower", "y_upper", "z_lower", "z_upper")
    }
    backend = MultigridBackend(
        smoother="gauss-seidel", smoothing_steps=1, coarsest_unknowns=50
    )
    solver = NodalPoisson(mesh, faces=faces, backend=backend)
    assert solver.solver._compiled is not None and solver.solver.singular
    x, y, z = solver.nodes.coordinates.T
    source = np.cos(np.pi * x) * np.cos(np.pi * y)
    potential = solver.solve(source)
    assert abs(solver.nodes.volumes @ potential) < 1e-12
    right = solver.load @ source
    residual = solver.matrix @ potential[solver.free] - (right - right.mean())
    assert np.linalg.norm(residual) < 1e-8 * np.linalg.norm(right)
    solver.set_coefficient(2.0)  # not only the diagonal: a full update
    assert solver.solver._diagonal_map is None


def _independent(matrix, groups) -> bool:
    """Whether the colours cover every row once and no two coupled rows share one."""
    import scipy.sparse as sparse

    size = matrix.shape[0]
    colour = np.full(size, -1)
    for number, group in enumerate(groups):
        colour[group] = number
    coo = sparse.coo_matrix(matrix)
    off = coo.row != coo.col
    return (
        sum(g.size for g in groups) == size
        and (colour >= 0).all()
        and not np.any(colour[coo.row[off]] == colour[coo.col[off]])
    )


def test_colours_are_parities_on_lattices_and_independent_sets_elsewhere() -> None:
    from patchwork.solvers.multigrid import _colour_groups

    backend = MultigridBackend(
        smoother="gauss-seidel", smoothing_steps=1, coarsest_unknowns=50
    )
    box = _box_3d((24, 13, 11), backend=backend).solver
    assert len(box._groups[0]) <= 2  # red-black on the seven-point stencil
    assert all(len(groups) <= 8 for groups in box._groups[1:])  # 27 points: parities
    for level, groups in zip(box.levels, box._groups, strict=True):
        assert _independent(level.matrix, groups)
    # refined patches: no lattice parity works on the composite level, the general colours do
    nested = NodalPoisson(
        _nested(32, 2), backend=MultigridBackend(smoother="gauss-seidel")
    )
    for level, groups in zip(nested.solver.levels, nested.solver._groups, strict=True):
        assert _independent(level.matrix, groups)
    matrix = nested.solver.levels[0].matrix
    assert _independent(matrix, _colour_groups(matrix))  # without coordinates
    assert _colour_groups(matrix[:0, :0]) == []


def test_the_compiled_cycle_does_not_depend_on_the_threads() -> None:
    backend = MultigridBackend(
        smoother="gauss-seidel", smoothing_steps=1, coarsest_unknowns=50
    )
    multigrid = _box_3d((25, 13, 11), backend=backend).solver
    b = np.random.default_rng(4).standard_normal(multigrid.matrix.shape[0])
    results = []
    for threads in (1, 3):
        multigrid.num_threads = threads
        results.append(multigrid.cycle(b))
    assert np.array_equal(results[0], results[1])
    system = _box_3d((8, 8, 8)).system
    assert MultigridBackend(num_threads=2).setup(system).num_threads == 2


def test_the_interpolation_has_no_round_off_weights() -> None:
    from patchwork.solvers.multigrid import ROUND_OFF_WEIGHT

    solver = NodalPoisson(AMRHierarchy(base_shape=(32, 16, 16)), backend="multigrid")
    for interpolation in solver.solver.interpolations:
        assert np.abs(interpolation.data).min() >= ROUND_OFF_WEIGHT


@pytest.mark.parametrize("levels", [0, 2])
def test_a_reaction_is_taken_without_the_finest_galerkin_products(levels: int) -> None:
    """`update_reaction` gives the operator and the cycle of `set_reaction`, refined too."""
    backend = MultigridBackend(smoother="gauss-seidel", smoothing_steps=1)
    solver = NodalPoisson(_nested(32, levels), backend=backend)
    multigrid = solver.solver
    reaction = np.random.default_rng(6).uniform(0.0, 40.0, solver.nodes.num_nodes)
    b = np.random.default_rng(7).standard_normal(multigrid.matrix.shape[0])
    multigrid.update_reaction(solver.volumes * reaction)
    taken, fast = multigrid.matrix.copy(), multigrid.cycle(b)
    solver.set_reaction(reaction)  # assembled and reduced by NodalPoisson
    assert abs(taken - solver.matrix).max() < 1e-12 * abs(solver.matrix).max()
    multigrid._reference = None
    solver.set_reaction(reaction)  # a full update
    full = multigrid.cycle(b)
    assert np.allclose(fast, full, rtol=0, atol=1e-11 * abs(full).max())
    solver.set_reaction(None)
    without = NodalPoisson(_nested(32, levels), backend=backend).solver
    without._stiffness = None
    with pytest.raises(ValueError, match="without a reaction"):
        without.update_reaction(np.zeros(solver.nodes.num_nodes))


@pytest.mark.parametrize("threads", [1, 3])
def test_blas_runs_on_one_thread_while_the_compiled_cycle_runs_threaded(
    threads: int,
) -> None:
    from threadpoolctl import threadpool_info

    backend = MultigridBackend(
        smoother="gauss-seidel", coarsest_unknowns=50, num_threads=threads
    )
    multigrid = _box_3d((17, 17, 17), backend=backend).solver
    assert multigrid._compiled is not None
    seen = []
    cycle = multigrid.cycle

    def recording(b: np.ndarray) -> np.ndarray:
        seen.append(
            {
                pool["num_threads"]
                for pool in threadpool_info()
                if pool["user_api"] == "blas"
            }
        )
        return cycle(b)

    multigrid.cycle = recording
    before = [pool["num_threads"] for pool in threadpool_info()]
    blas = {
        pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"
    }
    b = np.random.default_rng(5).standard_normal(multigrid.matrix.shape[0])
    x = multigrid.solve(b)
    assert seen
    # one BLAS thread beside a threaded cycle; BLAS keeps its own beside one thread
    assert all(pools == ({1} if threads > 1 else blas) for pools in seen)
    # the limit ends with the solve
    assert [pool["num_threads"] for pool in threadpool_info()] == before
    assert np.linalg.norm(b - multigrid.matrix @ x) <= 1e-8 * np.linalg.norm(b)


def _discs(kind, *discs) -> list:
    """Bodies of value or normal derivative 1 in the ``discs`` (centre and radius)."""
    return [
        kind(
            lambda p, c=c, r=r: (p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 < r * r,
            1.0,
        )
        for c, r in discs
    ]


def _check_against_the_lu(mesh: AMRHierarchy, smoother: str, **options) -> None:
    backend = MultigridBackend(smoother=smoother)
    solver = NodalPoisson(mesh, backend=backend, **options)
    source = _source(solver)
    expected = NodalPoisson(mesh, backend="lu", **options).solve(source)
    error = np.abs(solver.solve(source) - expected).max()
    assert error < 1.0e-8 * np.abs(expected).max()
    assert solver.solver.iterations <= 13  # hundreds if regular by round-off only


#: Two coarse nodes in the smaller disc reach the same single free fine node.
SHARED = [((0.61378, 0.33336), 0.19603), ((0.30585, 0.30855), 0.09386)]


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
@pytest.mark.parametrize("kind", [EmbeddedDirichlet, EmbeddedNeumann])
def test_two_coarse_nodes_in_a_body_reach_the_same_fine_node(kind, smoother) -> None:
    mesh = AMRHierarchy(base_shape=(16, 16))
    for box in (
        ((0, 4), (16, 28)),
        ((4, 12), (4, 16)),
        ((16, 24), (0, 4)),
        ((16, 28), (16, 28)),
    ):
        mesh.add_patch(1, box)
    options = {"reaction": 1.0, "embedded": _discs(kind, *SHARED)}
    solver = NodalPoisson(mesh, backend=MultigridBackend(smoother=smoother), **options)
    p = solver.solver.interpolations[0]
    orphans = _orphans(p)
    np.testing.assert_array_equal(orphans, p.max(axis=0).toarray().ravel() < 1.0)
    reached = p.getnnz(axis=0) > 0
    if kind is EmbeddedDirichlet:
        columns = p[:, orphans & reached].toarray()
        assert np.linalg.matrix_rank(columns) < columns.shape[1]
    _check_against_the_lu(mesh, smoother, **options)


@pytest.mark.slow
@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
@pytest.mark.parametrize("kind", [EmbeddedDirichlet, EmbeddedNeumann])
def test_random_patches_and_discs_match_the_lu(kind, smoother) -> None:
    """Also discs smaller than a base cell (radius 0.02 to 0.2, cells of 1/16)."""
    rng = np.random.default_rng([kind is EmbeddedNeumann, smoother == "chebyshev"])
    for _ in range(125):
        mesh = AMRHierarchy(base_shape=(16, 16))
        for _ in range(int(rng.integers(1, 8))):
            lower, width = 2 * rng.integers(0, 5, 2), 2 * rng.integers(1, 4, 2)
            box = tuple(
                (int(2 * a), int(2 * min(a + w, 16)))
                for a, w in zip(lower, width, strict=True)
            )
            try:
                mesh.add_patch(1, box)
            except ValueError:  # it overlaps another
                pass
        discs = [
            (rng.uniform(0.2, 0.8, 2), rng.uniform(0.02, 0.2))
            for _ in range(int(rng.integers(1, 3)))
        ]
        _check_against_the_lu(
            mesh, smoother, reaction=1.0, embedded=_discs(kind, *discs)
        )


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_box_with_two_balls_matches_the_lu(smoother: str) -> None:
    rng = np.random.default_rng(5)
    for _ in range(12):
        mesh = AMRHierarchy(base_shape=(8, 8, 8))
        mesh.add_patch(1, ((4, 12),) * 3)
        balls = [(rng.uniform(0.2, 0.8, 3), rng.uniform(0.1, 0.25)) for _ in range(2)]
        bodies = [
            EmbeddedDirichlet(
                lambda p, c=c, r=r: sum((p[a] - c[a]) ** 2 for a in range(3)) < r * r,
                1.0,
            )
            for c, r in balls
        ]
        backend = MultigridBackend(smoother=smoother)
        solver = NodalPoisson(mesh, reaction=1.0, embedded=bodies, backend=backend)
        source = np.ones(solver.nodes.num_nodes)
        potential = solver.solve(source)
        lu = NodalPoisson(mesh, reaction=1.0, embedded=bodies, backend="lu")
        assert np.abs(potential - lu.solve(source)).max() < 1.0e-8
        assert solver.solver.iterations <= 13


GAUSS_SEIDEL = {"smoother": "gauss-seidel", "coarsest_unknowns": 100}


def _varying(nodes: CompositeNodes) -> np.ndarray:
    """A coefficient per leaf cell whose operators have no exact single-precision values."""
    x, y = nodes.cell_centers.T
    return 1.0 + 0.7 * np.sin(5.0 * x) * np.cos(3.0 * y)


def _refined(**options) -> NodalPoisson:
    mesh = _nested(32, 2)
    backend = MultigridBackend(**{**GAUSS_SEIDEL, **options})
    solver = NodalPoisson(mesh, backend=backend)
    solver.set_coefficient(_varying(solver.nodes))
    return solver


def _types(multigrid) -> tuple:
    arguments = multigrid._compiled
    assert {arguments[k][2].dtype for k in "apr"} == {arguments["order"].dtype}
    (values,) = {arguments[k][3].dtype for k in "apr"}
    return arguments["order"].dtype, values


def test_the_compiled_cycle_agrees_to_round_off_with_both_index_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Above the limit of 4-byte indices it takes 8 bytes; in double it is the uncompiled cycle."""
    from patchwork.solvers import multigrid as module

    monkeypatch.setattr(module, "CYCLE_VALUES", np.float64)
    narrow = _refined().solver
    monkeypatch.setattr(module, "index_type", lambda n: np.int32 if n < 9 else np.int64)
    wide = _refined().solver
    assert _types(narrow) == (np.int32, np.float64)
    assert _types(wide) == (np.int64, np.float64)
    b = np.random.default_rng(8).standard_normal(narrow.matrix.shape[0])
    found = narrow.cycle(b)
    # not always the same bits: the compiler fuses multiply-adds differently on some processors
    assert np.allclose(found, wide.cycle(b), rtol=0, atol=1e-14 * abs(found).max())
    assert np.allclose(
        found, narrow._cycle(0, b), rtol=0, atol=1e-13 * abs(found).max()
    )


@pytest.mark.parametrize("periodic", [False, True])
def test_single_precision_values_in_the_cycle_do_not_change_the_solution(
    periodic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The matrices of the cycle only precondition: the same iterations and answer."""
    mesh = _nested(32, 2, periodic=(periodic, periodic))
    results = []
    for values in (np.float32, np.float64):
        monkeypatch.setattr("patchwork.solvers.multigrid.CYCLE_VALUES", values)
        solver = NodalPoisson(mesh, backend=MultigridBackend(**GAUSS_SEIDEL))
        solver.set_coefficient(_varying(solver.nodes))
        assert solver.solver.singular == periodic
        assert _types(solver.solver) == (np.int32, values)
        assert solver.solver._single_vectors == (values is np.float32)
        b = np.random.default_rng(8).standard_normal(solver.solver.matrix.shape[0])
        cycle = solver.solver.cycle(b)
        results.append((solver.solve(_source(solver)), solver.solver.iterations, cycle))
    (single, count, cycle), (double, expected, reference) = results
    assert count == expected
    assert np.allclose(single, double, rtol=0, atol=1e-9 * abs(double).max())
    difference = abs(cycle - reference).max() / abs(reference).max()
    assert 1e-12 < difference < 1e-4  # it did run in single precision


@pytest.mark.parametrize("jump", [1e3, 1e6, 1e9])
def test_single_precision_values_hold_at_a_jump_of_the_coefficient(
    jump: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A disc that conducts ``jump`` times better: at most one iteration more."""
    results = []
    for values in (np.float32, np.float64):
        monkeypatch.setattr("patchwork.solvers.multigrid.CYCLE_VALUES", values)
        solver = _refined()
        x, y = solver.nodes.cell_centers.T
        inside = (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.05
        solver.set_coefficient(np.where(inside, jump, 1.0))
        assert _types(solver.solver)[1] == values
        assert not solver.solver._single_vectors  # they would cost iterations
        results.append((solver.solve(_source(solver)), solver.solver.iterations))
    (single, count), (double, expected) = results
    assert abs(count - expected) <= 1
    assert np.allclose(single, double, rtol=0, atol=1e-9 * abs(double).max())


def test_values_beyond_single_precision_and_orphans_keep_double() -> None:
    """New coefficients on one pattern: the transfers follow the type of the operators."""
    solver = _refined()
    multigrid = solver.solver
    coefficient = _varying(solver.nodes)
    source = _source(solver)
    expected = solver.solve(source)
    iterations = multigrid.iterations
    for scale, values in ((1e-35, np.float64), (1.0, np.float32), (1e35, np.float64)):
        solver.set_coefficient(scale * coefficient)
        assert solver.solver is multigrid
        assert _types(multigrid) == (np.int32, values)
        found = scale * solver.solve(source)
        assert np.allclose(found, expected, rtol=0, atol=1e-9 * abs(expected).max())
        assert multigrid.iterations == iterations
    broken = multigrid._reference.copy()
    broken.setdiag(np.nan)
    assert multigrid._value_type([broken]) == (np.float64, None)
    backend = MultigridBackend(**GAUSS_SEIDEL)
    assert _types(_box_3d((24, 12, 12), backend=backend).solver)[1] == np.float64


def test_the_conjugate_gradients_run_the_cycle_in_single_precision() -> None:
    """Their cycle differs from the public one by its rounding; the public one is linear."""
    multigrid = _refined().solver
    first, second = np.random.default_rng(3).standard_normal(
        (2, multigrid.matrix.shape[0])
    )
    public = multigrid.cycle(first)
    single = multigrid._scaled_cycle(first, float(np.linalg.norm(first)))
    assert multigrid._single_work[0].dtype == np.float32
    assert 1e-9 < abs(single - public).max() / abs(public).max() < 1e-4
    both = multigrid.cycle(first + 3.0 * second)
    linear = public + 3.0 * multigrid.cycle(second)
    assert np.allclose(both, linear, rtol=0, atol=1e-13 * abs(both).max())


def test_the_single_precision_cycle_scales_exactly_and_takes_any_threads() -> None:
    multigrid = _refined().solver
    b = np.random.default_rng(3).standard_normal(multigrid.matrix.shape[0])
    norm = float(np.linalg.norm(b))
    expected = multigrid._scaled_cycle(b, norm)
    for power in (-900, -300, 60, 900):  # far beyond the range of single precision
        scaled = multigrid._scaled_cycle(
            np.ldexp(b, power), float(np.ldexp(norm, power))
        )
        assert np.array_equal(scaled, np.ldexp(expected, power))
    for threads in (2, 4):
        multigrid.num_threads = threads
        assert np.array_equal(multigrid._scaled_cycle(b, norm), expected)


@pytest.mark.parametrize("size", [1e-100, 1e-40, 1e40, 1e100])
def test_a_source_of_any_size_takes_the_same_iterations(size: float) -> None:
    solver = _refined()
    source = _source(solver)
    expected, iterations = solver.solve(source), solver.solver.iterations
    found = solver.solve(size * source)
    assert solver.solver._single_work is not None
    assert solver.solver.iterations == iterations
    atol = 1e-9 * size * abs(expected).max()
    assert np.allclose(found, size * expected, rtol=0, atol=atol)


def test_the_vectors_follow_the_range_of_the_operators() -> None:
    """New coefficients on one pattern, single and double vectors in turn."""
    solver = _refined()
    multigrid = solver.solver
    coefficient, source = _varying(solver.nodes), _source(solver)
    expected, iterations = solver.solve(source), multigrid.iterations
    for scale, single in (
        (1e-19, True), (1e-22, False), (1.0, True), (1e22, False), (1e18, True),
        (1e35, False), (1.0, True),
    ):  # fmt: skip
        solver.set_coefficient(scale * coefficient)
        assert multigrid._single_vectors == single
        multigrid._single_work = None
        found = scale * solver.solve(source)
        assert (multigrid._single_work is not None) == single
        assert np.allclose(found, expected, rtol=0, atol=1e-9 * abs(expected).max())
        assert multigrid.iterations == iterations
    # the diagonals within the range, but a large jump
    x, _ = solver.nodes.cell_centers.T
    solver.set_coefficient(np.where(x < 0.5, 1e-3, 1e3))
    assert _types(multigrid)[1] == np.float32
    assert not multigrid._single_vectors
    orphans = _box_3d((24, 12, 12), backend=MultigridBackend(**GAUSS_SEIDEL)).solver
    assert not orphans._single_vectors


@pytest.mark.parametrize(("reaction", "single"), [(1.0, True), (1e-8, False)])
def test_a_nearly_singular_operator_keeps_double_vectors(
    reaction: float, single: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No flux and a small reaction: single vectors would take twice the iterations."""
    faces = dict.fromkeys(("x_lower", "x_upper", "y_lower", "y_upper"), Neumann(0.0))
    results = []
    for values in (np.float32, np.float64):
        monkeypatch.setattr("patchwork.solvers.multigrid.CYCLE_VALUES", values)
        solver = NodalPoisson(
            _nested(64, 2), faces=faces, backend=MultigridBackend(**GAUSS_SEIDEL)
        )
        solver.set_reaction(np.full(solver.nodes.num_nodes, reaction))
        assert not solver.solver.singular
        if values is np.float32:
            assert solver.solver._single_vectors == single
        solver.solve(_source(solver))
        results.append(solver.solver.iterations)
    assert results[0] == results[1]


@pytest.mark.parametrize(("jump", "single"), [(10.0, True), (1e2, False)])
def test_a_large_jump_of_the_coefficient_keeps_double_vectors(
    jump: float, single: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ball in 3D: from a jump of 100 single vectors would take more iterations."""
    results = []
    for values in (np.float32, np.float64):
        monkeypatch.setattr("patchwork.solvers.multigrid.CYCLE_VALUES", values)
        mesh = AMRHierarchy(base_shape=(24, 24, 24))
        mesh.add_patch(level=1, box=((12, 36), (12, 36), (12, 36)))
        solver = NodalPoisson(mesh, backend=MultigridBackend(**GAUSS_SEIDEL))
        inside = ((solver.nodes.cell_centers - 0.5) ** 2).sum(axis=1) < 0.05
        solver.set_coefficient(np.where(inside, jump, 1.0))
        if values is np.float32:
            assert solver.solver._single_vectors == single
        solver.solve(np.ones(solver.nodes.num_nodes))
        results.append(solver.solver.iterations)
    assert results[0] == results[1]


def test_gmres_keeps_double_vectors() -> None:
    """It needs a linear cycle: its true residual is within the tolerance too."""
    multigrid = _refined(rtol=1e-11).solver
    multigrid.symmetric = False
    assert multigrid._single_vectors  # the operator would allow them
    b = np.random.default_rng(6).standard_normal(multigrid.matrix.shape[0])
    x = multigrid.solve(b)
    assert multigrid._single_work is None
    assert np.linalg.norm(b - multigrid.matrix @ x) <= 1.1e-11 * np.linalg.norm(b)


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_read_only_arrays_are_taken(smoother: str) -> None:
    backend = MultigridBackend(**{**GAUSS_SEIDEL, "smoother": smoother})
    multigrid = NodalPoisson(_nested(32, 1), backend=backend).solver
    b = np.ones(multigrid.matrix.shape[0])
    expected, cycle = multigrid.solve(b), multigrid.cycle(b)
    matrix = multigrid.matrix
    for array in (b, matrix.data, matrix.indices, matrix.indptr):
        array.flags.writeable = False
    assert np.array_equal(multigrid.solve(b), expected)
    assert np.array_equal(multigrid.cycle(b), cycle)


@pytest.mark.slow
def test_a_threaded_solve_gives_the_serial_one() -> None:
    """Above the rows from which the conjugate gradients take the threads."""
    solver = NodalPoisson(_nested(96, 2), backend=MultigridBackend(**GAUSS_SEIDEL))
    solver.set_coefficient(_varying(solver.nodes))
    multigrid = solver.solver
    assert multigrid.matrix.shape[0] > 8192
    source = _source(solver)
    b = np.random.default_rng(9).standard_normal(multigrid.matrix.shape[0])
    results = []
    for threads in (1, 2, 4):
        multigrid.num_threads = threads
        potential = solver.solve(source)
        results.append((potential, multigrid.iterations, multigrid.cycle(b)))
        assert np.array_equal(potential, solver.solve(source))  # the bits repeat
    for potential, iterations, cycle in results[1:]:
        assert iterations == results[0][1]
        assert np.array_equal(cycle, results[0][2])
        scale = abs(results[0][0]).max()
        assert np.allclose(potential, results[0][0], rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize("smoother", ["chebyshev", "gauss-seidel"])
def test_a_valid_source_is_solved_after_a_nan(smoother: str) -> None:
    backend = MultigridBackend(**{**GAUSS_SEIDEL, "smoother": smoother})
    solver = NodalPoisson(_nested(32, 1), backend=backend)
    source = _source(solver)
    expected = solver.solve(source)
    broken = source.copy()
    broken[solver.free[0]] = np.nan
    with pytest.raises(RuntimeError, match="did not converge"):
        solver.solve(broken)
    assert np.array_equal(solver.solve(source), expected)


FORK = """
import os
import signal
import numpy as np
from patchwork.tests.unit import test_multigrid as t

solver = t.NodalPoisson(
    t._nested(96, 2), backend=t.MultigridBackend(**t.GAUSS_SEIDEL, num_threads=2)
)
source = t._source(solver)
expected = solver.solve(source)
child = os.fork()
if child == 0:
    signal.alarm(20)  # ends a child that waits for ever
    found = solver.solve(source)
    os._exit(0 if np.allclose(found, expected, rtol=0, atol=1e-10) else 1)
print("FORKED", os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="forks")
def test_a_forked_child_solves_after_a_threaded_solve() -> None:
    done = subprocess.run(
        [sys.executable, "-c", FORK],
        env={**os.environ, "OMP_NUM_THREADS": "2"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert "FORKED 0" in done.stdout, done.stderr


@pytest.mark.parametrize("strong", [0, 1])
@pytest.mark.parametrize("far", [0, 10**7])
def test_the_strong_axis_is_found_on_a_dense_and_on_a_sparse_lattice(
    strong: int, far: int
) -> None:
    """Two blocks of cells next to each other (looked up in a table) or 10^7 cells apart
    (looked up by sorting): the axis with the 100 times stronger coupling, or none."""
    from scipy import sparse

    from patchwork.solvers.multigrid import _line_axis

    n = 12
    line = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    one = sparse.identity(n)
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    block = np.stack([x.ravel(), y.ravel()], axis=1)
    coordinates = np.concatenate([block, block + [n + 1 + far, 0]])
    order = np.random.default_rng(0).permutation(len(coordinates))

    def axis(along_x: float, along_y: float) -> int | None:
        part = along_x * sparse.kron(line, one) + along_y * sparse.kron(one, line)
        matrix = sparse.block_diag([part, part]).tocsr()[order][:, order]
        return _line_axis(matrix, coordinates[order])

    assert axis(*((100.0, 1.0) if strong == 0 else (1.0, 100.0))) == strong
    assert axis(1.0, 1.0) is None
