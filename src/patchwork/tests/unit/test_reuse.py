"""Solver setup reuse on coefficient changes, invalidation and a new hierarchy."""

from __future__ import annotations

import gc
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import weakref
from pathlib import Path

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing
from scipy import sparse

from patchwork import (
    AMRHierarchy,
    CellOperator,
    Dirichlet,
    EmbeddedDirichlet,
    Neumann,
    NodalPoisson,
)
from patchwork.maps.mapping import AnnulusMap
from patchwork.solvers.multigrid import (
    ORPHAN_DIAGONAL,
    MultigridBackend,
    _galerkin,
    _moved_galerkin,
    _orphans,
)
from patchwork.solvers.reuse import LevelChange, hierarchy_layout
from patchwork.spaces.boundaries import EmbeddedFloating, EmbeddedNeumann
from patchwork.spaces.cells import CompositeCells
from patchwork.spaces.moves import any_corner, spliced, transposed_rows
from patchwork.spaces.nodes import CompositeNodes

FACES = ("x_lower", "x_upper", "y_lower", "y_upper")


def _nested(n: int = 24) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * 2)
    mesh.add_patch(level=2, box=((3 * n // 2, 5 * n // 2),) * 2)
    return mesh


def _diffusion(x, y):
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)


def _source(x, y):
    return np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)


def _relative(found: np.ndarray, expected: np.ndarray) -> float:
    scale = max(float(np.abs(expected).max()), 1.0)
    return float(np.abs(found - expected).max() / scale)


def test_cell_operator_reuses_numbering_pattern_and_multigrid() -> None:
    mesh = _nested(24)
    faces = {
        "x_lower": Dirichlet(0.0),
        "x_upper": Dirichlet(0.0),
        "y_lower": Neumann(0.0),
        "y_upper": Neumann(0.0),
    }
    options = {
        "faces": faces,
        "reaction": 1.0,
        "coarse_fine": "conservative",
        "backend": "multigrid",
        "rtol": 1.0e-11,
    }
    operator = CellOperator(mesh, diffusion=1.0, **options)
    original_solver = operator.solver
    original_pattern = operator._pattern
    original_free = operator.free.copy()
    assert operator.solver_setups == 1
    assert operator.solver_updates == 0
    operator.solve(_source)

    operator.set_diffusion(_diffusion)
    assert operator.solver_setups == 1
    assert operator.solver_updates == 1
    assert operator.solver is original_solver
    assert operator._pattern is original_pattern
    np.testing.assert_array_equal(operator.free, original_free)
    expected = CellOperator(
        mesh, diffusion=_diffusion, **(options | {"backend": "lu"})
    ).solve(_source)
    assert _relative(operator.solve(_source), expected) < 1.0e-10

    operator.set_reaction(2.0)
    assert operator.solver_setups == 1
    assert operator.solver_updates == 2
    assert operator.solver is original_solver
    expected = CellOperator(
        mesh,
        diffusion=_diffusion,
        **({**options, "reaction": 2.0, "backend": "lu"}),
    ).solve(_source)
    assert _relative(operator.solve(_source), expected) < 1.0e-10

    operator.set_conditions(faces={"x_lower": Dirichlet(0.25)})
    assert operator.condition_updates == 1
    assert operator.solver_setups == 1 and operator.solver_updates == 2
    assert operator.solver is original_solver
    changed = {
        **options,
        "faces": {**faces, "x_lower": Dirichlet(0.25)},
        "reaction": 2.0,
        "backend": "lu",
    }
    expected = CellOperator(mesh, diffusion=_diffusion, **changed).solve(_source)
    assert _relative(operator.solve(_source), expected) < 1.0e-10


def test_cell_operator_reuses_a_moved_body_and_zero_diffusion_parts() -> None:
    mesh = _nested(16)
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.6) ** 2 < 0.01, value=1.0
    )
    options = {
        "embedded": [body],
        "faces": {face: Dirichlet(0.0) for face in FACES},
        "reaction": 1.0,
        "coarse_fine": "symmetric",
        "backend": "multigrid",
        "rtol": 1.0e-12,
    }
    operator = CellOperator(mesh, diffusion=1.0, **options)
    updates = operator.solver_updates
    for _ in range(4):
        operator.set_diffusion(_diffusion)
        assert operator.solver_updates == updates + 1
        updates = operator.solver_updates
        # diffusion zero in a rectangle: the pattern stays, the values change
        operator.set_diffusion(lambda x, y: np.where(x < 0.5, 1.0, 0.0))
        updates = operator.solver_updates
    assert operator.solver_setups == 1
    expected = CellOperator(
        mesh,
        diffusion=lambda x, y: np.where(x < 0.5, 1.0, 0.0),
        **(options | {"backend": "lu"}),
    ).solve(_source)
    assert _relative(operator.solve(_source), expected) < 1.0e-9


@pytest.mark.parametrize("backend", ["lu", "multigrid"])
def test_nodal_poisson_reuses_numbering_sparsity_and_multigrid(backend: str) -> None:
    mesh = _nested(24)
    faces = {face: Dirichlet(0.0) for face in FACES}
    options = {
        "faces": faces,
        "coefficient": 1.0,
        "backend": (
            "lu"
            if backend == "lu"
            else MultigridBackend(rtol=1.0e-12, matrix_free=False)
        ),
    }
    solver = NodalPoisson(mesh, **options)
    original_solver = solver.solver
    original_nodes = solver.nodes
    original_matrix = solver.matrix
    interpolations = getattr(original_solver, "interpolations", None)
    assert solver.solver_setups == 1 and solver.solver_updates == 0
    cx, cy = original_nodes.cell_centers.T
    coefficient = 1.0 + 0.5 * np.sin(2.0 * np.pi * cx) * np.sin(2.0 * np.pi * cy)
    x, y = original_nodes.coordinates.T
    source = np.cos(3.0 * x) * np.sin(2.0 * np.pi * y)
    solver.solve(source)

    solver.set_coefficient(coefficient)
    assert solver.solver_setups == 1 and solver.solver_updates == 1
    assert solver.solver is original_solver
    assert solver.nodes is original_nodes
    if interpolations is not None:
        assert solver.solver.interpolations is interpolations
    expected = NodalPoisson(
        mesh, **({**options, "backend": "lu", "coefficient": coefficient})
    )
    assert _relative(solver.solve(source), expected.solve(source)) < 1.0e-10

    solver.set_reaction(np.full(solver.nodes.num_nodes, 1.5))
    assert solver.solver_setups == 1 and solver.solver_updates == 2
    assert solver.solver is original_solver
    expected = NodalPoisson(
        mesh,
        **(options | {"backend": "lu", "coefficient": coefficient, "reaction": 1.5}),
    )
    assert _relative(solver.solve(source), expected.solve(source)) < 1.0e-10
    assert solver.matrix is not original_matrix

    solver.set_conditions(faces={"x_lower": Dirichlet(0.25)})
    assert solver.condition_updates == 1
    assert solver.solver is original_solver
    assert solver.solver_setups == 1 and solver.solver_updates == 2
    expected = NodalPoisson(
        mesh,
        **(
            options
            | {
                "backend": "lu",
                "coefficient": coefficient,
                "reaction": 1.5,
                "faces": {**faces, "x_lower": Dirichlet(0.25)},
            }
        ),
    )
    assert _relative(solver.solve(source), expected.solve(source)) < 1.0e-10

    # a coefficient shape change invalidates the cached coefficient maps
    count = solver.nodes.cell_size.shape[0]
    solver.set_coefficient(np.full(count, 2.0))
    assert solver.cache_invalidations == 1
    assert solver.solver is original_solver


def test_layout_changes_invalidate_the_cached_solver() -> None:
    mesh = _nested(16)
    operator = CellOperator(
        mesh, reaction=1.0, faces={f: Dirichlet(0.0) for f in FACES}
    )
    nodal = NodalPoisson(mesh, faces={f: Dirichlet(0.0) for f in FACES})
    operator.solve(1.0)
    nodal.solve(np.ones(nodal.nodes.num_nodes))
    mesh.add_patch(level=1, box=((0, 8), (0, 8)))
    with pytest.raises(ValueError, match="hierarchy changed"):
        operator.solve(1.0)
    with pytest.raises(ValueError, match="hierarchy changed"):
        operator.set_diffusion(1.0)
    with pytest.raises(ValueError, match="hierarchy changed"):
        nodal.solve(np.ones(operator.cells.num_cells))
    with pytest.raises(ValueError, match="hierarchy changed"):
        nodal.set_coefficient(1.0)

    removed_mesh = _nested(16)
    removed = CellOperator(removed_mesh, reaction=1.0)
    removed_mesh._patches.pop()
    with pytest.raises(ValueError, match="hierarchy changed"):
        removed.solve(1.0)

    periodic_mesh = AMRHierarchy(base_shape=(8, 8))
    periodic = NodalPoisson(periodic_mesh, faces={f: Dirichlet(0.0) for f in FACES})
    periodic_mesh.periodic = (True, False)
    with pytest.raises(ValueError, match="hierarchy changed"):
        periodic.solve(1.0)

    cylindrical = AMRHierarchy(
        base_shape=(8, 8),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        geometry="cylindrical",
    )
    ring = CellOperator(cylindrical, reaction=1.0)
    cylindrical.geometry = "cartesian"
    with pytest.raises(ValueError, match="hierarchy changed"):
        ring.solve(1.0)

    other = CellOperator(AMRHierarchy(base_shape=(8, 8)), reaction=1.0)
    before = other.solver_setups
    other.solve(1.0)
    other.set_conditions(faces={"x_lower": Neumann(0.0)})
    assert other.condition_updates == 1 and other.solver_setups > before
    expected = CellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        reaction=1.0,
        faces={"x_lower": Neumann(0.0)},
    ).solve(1.0)
    assert _relative(other.solve(1.0), expected) < 1.0e-10

    level_mesh = _nested(16)
    level = NodalPoisson(level_mesh, faces={f: Dirichlet(0.0) for f in FACES})
    level_mesh._patches[1].level = 2
    with pytest.raises(ValueError, match="hierarchy changed"):
        level.solve(np.ones(level.nodes.num_nodes))

    mapped = AMRHierarchy(
        (4, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    mapped_solver = CellOperator(
        mapped,
        reaction=1.0,
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)},
    )
    mapped.map = AnnulusMap(2)
    with pytest.raises(ValueError, match="hierarchy changed"):
        mapped_solver.solve(1.0)

    from patchwork.maps.mapping import ColellaMap

    skew = AMRHierarchy(
        (8, 8),
        ((1.0, 2.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map="annulus",
    )
    skew_solver = CellOperator(
        skew,
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        backend="lu",
    )
    skew_solver.solve(1.0)
    skew.map = ColellaMap(2, 0.05)
    with pytest.raises(ValueError, match="hierarchy changed"):
        skew_solver.solve(1.0)

    graded = AMRHierarchy(
        base_shape=(8, 8),
        axis_nodes=(
            np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0, 36.0]),
            None,
        ),
    )
    graded_solver = CellOperator(graded, reaction=1.0)
    graded.bounds = ((0.0, 1.0), (0.0, 1.0))
    with pytest.raises(ValueError, match="hierarchy changed"):
        graded_solver.solve(1.0)


def test_reaction_and_embedded_body_changes_reuse_or_invalidate() -> None:
    mesh = _nested(16)
    faces = {f: Dirichlet(0.0) for f in FACES}
    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.6) ** 2 < 0.01, value=1.0
    )
    operator = CellOperator(
        mesh,
        reaction=0.0,
        faces=faces,
        embedded=[body],
        backend="multigrid",
        rtol=1.0e-11,
    )
    solver = operator.solver
    source = lambda x, y: np.exp(-((x - 0.3) ** 2 + (y - 0.6) ** 2) / 0.02)  # noqa: E731
    operator.solve(source)
    for reaction in (1.0, -1.0):
        operator.set_reaction(reaction)
        assert operator.solver is solver
        expected = CellOperator(
            mesh,
            reaction=reaction,
            faces=faces,
            embedded=[body],
            backend="lu",
        ).solve(source)
        assert _relative(operator.solve(source), expected) < 1.0e-9
    # embedded body value change changes only the values
    operator.set_conditions(body_values=[2.0])
    assert operator.condition_updates == 1 and operator.solver is solver
    expected = CellOperator(
        mesh,
        reaction=-1.0,
        faces=faces,
        embedded=[
            EmbeddedDirichlet(
                lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.6) ** 2 < 0.01, value=2.0
            )
        ],
        backend="lu",
    ).solve(source)
    assert _relative(operator.solve(source), expected) < 1.0e-9

    # a complex reaction invalidates the real iterative solver and takes the LU
    updates = operator.solver_updates
    operator.set_reaction(1.0 + 2.0j)
    assert operator._chosen_backend.name == "lu"
    assert operator.solver is None and operator._factorization is not None
    assert operator.solver_setups == 2
    complex_solution = operator.solve(source)
    assert np.iscomplexobj(complex_solution)
    # and back to a real reaction takes the multigrid up again
    operator.set_reaction(1.0)
    assert operator._chosen_backend.name == "multigrid"
    assert operator.solver is not None and operator.solver_setups == 3
    expected = CellOperator(
        mesh,
        reaction=1.0,
        faces=faces,
        embedded=[
            EmbeddedDirichlet(
                lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.6) ** 2 < 0.01, value=2.0
            )
        ],
        backend="lu",
    ).solve(source)
    assert _relative(operator.solve(source), expected) < 1.0e-9
    assert operator.solver_updates == updates + 0


def test_close_evicts_the_solver_and_later_solve_rebuilds_it() -> None:
    mesh = _nested(16)
    faces = {f: Dirichlet(0.0) for f in FACES}
    operator = CellOperator(mesh, reaction=1.0, faces=faces, backend="multigrid")
    operator.solve(1.0)
    assert operator.solver is not None
    operator.close()
    assert operator.solver is None and operator._factorization is None
    expected = CellOperator(mesh, reaction=1.0, faces=faces, backend="lu").solve(1.0)
    assert _relative(operator.solve(1.0), expected) < 1.0e-10
    assert operator.solver_setups == 2

    nodal = NodalPoisson(mesh, faces=faces, backend="multigrid")
    nodal.solve(np.ones(nodal.nodes.num_nodes))
    nodal.close()
    assert nodal.solver is None
    expected = NodalPoisson(mesh, faces=faces, backend="lu").solve(
        np.ones(nodal.nodes.num_nodes)
    )
    assert _relative(nodal.solve(np.ones(nodal.nodes.num_nodes)), expected) < 1.0e-10
    assert nodal.solver_setups == 2


def test_repeated_set_calls_do_not_accumulate_solvers() -> None:
    mesh = _nested(16)
    faces = {f: Dirichlet(0.0) for f in FACES}
    operator = CellOperator(mesh, reaction=1.0, faces=faces, backend="multigrid")
    solver = operator.solver
    for value in (1.1, 1.2, 1.3, 0.9, 1.0):
        operator.set_diffusion(value)
        operator.set_reaction(value)
        operator.set_conditions(faces={})
    assert operator.solver is solver
    assert operator.solver_setups == 1
    assert operator.solver_updates == 10
    assert operator.condition_updates == 5

    nodal = NodalPoisson(mesh, faces=faces, coefficient=1.0, backend="multigrid")
    node_solver = nodal.solver
    for value in (1.1, 1.2, 1.3, 0.9, 1.0):
        nodal.set_coefficient(value)
        nodal.set_reaction(value)
        nodal.set_conditions(faces={})
    assert nodal.solver is node_solver
    assert nodal.solver_setups == 1
    assert nodal.solver_updates == 10
    assert nodal.condition_updates == 5


def test_a_singular_update_raises_as_a_fresh_solve_would() -> None:
    mesh = _nested(16)
    faces = {f: Dirichlet(0.0) for f in FACES}
    operator = CellOperator(mesh, reaction=1.0, faces=faces, backend="multigrid")
    operator.solve(1.0)
    operator.set_reaction(0.0)
    with pytest.raises(ValueError, match="singular"):
        operator.set_diffusion(0.0)
    with pytest.raises(ValueError, match="singular"):
        CellOperator(mesh, diffusion=0.0, faces=faces, reaction=0.0, backend="lu")


def _quadtree_mesh(tags_extra: bool = False) -> AMRHierarchy:
    base = AMRHierarchy(base_shape=(16, 16))
    tags = {0: np.zeros((16, 16), dtype=bool)}
    tags[0][4:12, 4:12] = True
    if tags_extra:
        tags[0][12:15, 4:8] = True
    return base.regrid(tags, method="quadtree", block_size=4)


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_regrid_rebuild_reuses_setup_for_unchanged_layout(kind: str) -> None:
    mesh = _quadtree_mesh()
    tags = {0: np.zeros((16, 16), dtype=bool)}
    tags[0][4:12, 4:12] = True
    new = mesh.regrid(tags, method="quadtree", block_size=4)
    assert hierarchy_layout(new) == hierarchy_layout(mesh)
    faces = {f: Dirichlet(0.0) for f in FACES}

    if kind == "nodal":
        solver = NodalPoisson(mesh, faces=faces, backend="multigrid")
        fresh_start = time.perf_counter()
        fresh = NodalPoisson(new, faces=faces, backend="multigrid")
        fresh_time = time.perf_counter() - fresh_start
        reuse_start = time.perf_counter()
        rebuilt = solver.rebuild(new)
        reuse_time = time.perf_counter() - reuse_start
        source = np.random.default_rng(0).standard_normal(fresh.nodes.num_nodes)
        expected = fresh.solve(source)
        found = rebuilt.solve(source)
    else:
        solver = CellOperator(mesh, faces=faces, reaction=1.0, backend="multigrid")
        fresh_start = time.perf_counter()
        fresh = CellOperator(new, faces=faces, reaction=1.0, backend="multigrid")
        fresh_time = time.perf_counter() - fresh_start
        reuse_start = time.perf_counter()
        rebuilt = solver.rebuild(new)
        reuse_time = time.perf_counter() - reuse_start
        source = np.random.default_rng(0).standard_normal(fresh.cells.num_cells)
        expected = fresh.solve(source)
        found = rebuilt.solve(source)
    assert reuse_time <= fresh_time / 3.0, (reuse_time, fresh_time)
    assert _relative(found, expected) < 1.0e-10


def test_regrid_rebuild_of_a_changed_layout_gives_a_fresh_answer() -> None:
    mesh = _quadtree_mesh()
    moved = _quadtree_mesh(tags_extra=True)
    assert hierarchy_layout(moved) != hierarchy_layout(mesh)
    faces = {f: Dirichlet(0.0) for f in FACES}
    solver = NodalPoisson(mesh, faces=faces, backend="multigrid")
    fresh = NodalPoisson(moved, faces=faces, backend="multigrid")
    rebuilt = solver.rebuild(moved)
    source = np.random.default_rng(1).standard_normal(fresh.nodes.num_nodes)
    assert _relative(rebuilt.solve(source), fresh.solve(source)) < 1.0e-10


def test_cell_operator_high_contrast_diffusion_update_matches_fresh() -> None:
    mesh = AMRHierarchy(base_shape=(24, 24))
    mesh.add_patch(level=1, box=((12, 36), (12, 36)))
    faces = {f: Dirichlet(0.0) for f in FACES}

    def contrast(x, y):
        return np.where((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.05, 300.0, 1.0)

    reused = CellOperator(
        mesh, diffusion=1.0, reaction=1.0, faces=faces, backend="multigrid", rtol=1e-11
    )
    reused.solve(_source)
    reused.set_diffusion(contrast)
    fresh = CellOperator(
        mesh,
        diffusion=contrast,
        reaction=1.0,
        faces=faces,
        backend="multigrid",
        rtol=1e-11,
    )
    found = reused.solve(_source)
    expected = fresh.solve(_source)
    assert _relative(found, expected) < 1.0e-9
    assert reused.iterations <= fresh.iterations + 2


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_rebuild_on_a_changed_layout_keeps_the_configuration(kind: str) -> None:
    mesh = _quadtree_mesh()
    moved = _quadtree_mesh(tags_extra=True)
    faces = {f: Dirichlet(0.0) for f in FACES}
    if kind == "nodal":
        solver = NodalPoisson(
            mesh,
            faces=faces,
            coefficient=2.0,
            reaction=3.0,
            min_fraction=0.05,
            backend="lu",
        )
        rebuilt = solver.rebuild(moved)
        fresh = NodalPoisson(
            moved,
            faces=faces,
            coefficient=2.0,
            reaction=3.0,
            min_fraction=0.05,
            backend="lu",
        )
        assert rebuilt._min_fraction == fresh._min_fraction
        source = np.random.default_rng(2).standard_normal(fresh.nodes.num_nodes)
        assert _relative(rebuilt.solve(source), fresh.solve(source)) < 1.0e-10
    else:
        diffusion = lambda x, y: 2.0 + 0.5 * np.sin(2.0 * np.pi * x)  # noqa: E731
        solver = CellOperator(
            mesh, faces=faces, diffusion=diffusion, reaction=2.0, backend="lu"
        )
        rebuilt = solver.rebuild(moved)
        fresh = CellOperator(
            moved, faces=faces, diffusion=diffusion, reaction=2.0, backend="lu"
        )
        source = np.random.default_rng(2).standard_normal(fresh.cells.num_cells)
        assert _relative(rebuilt.solve(source), fresh.solve(source)) < 1.0e-10
        np.testing.assert_array_equal(rebuilt.diffusion, fresh.diffusion)


def test_condition_kind_and_body_changes_invalidate_and_rebuild() -> None:
    mesh = _nested(8)
    faces = {f: Dirichlet(0.0) for f in FACES}
    first = EmbeddedDirichlet(
        lambda p: (p[0] - 0.3) ** 2 + (p[1] - 0.3) ** 2 < 0.02, 1.0
    )
    second = EmbeddedDirichlet(
        lambda p: (p[0] - 0.6) ** 2 + (p[1] - 0.6) ** 2 < 0.02, 2.0
    )
    changed_faces = {**faces, "x_lower": Neumann(0.0)}

    nodal = NodalPoisson(mesh, faces=faces, embedded=[first], backend="multigrid")
    source = np.ones(nodal.nodes.num_nodes)
    nodal.solve(source)
    setups = nodal.solver_setups
    nodal.set_conditions(faces={"x_lower": Neumann(0.0)})
    assert nodal.solver_setups > setups
    expected = NodalPoisson(
        mesh, faces=changed_faces, embedded=[first], backend="lu"
    ).solve(source)
    assert _relative(nodal.solve(source), expected) < 1.0e-9
    invalidations = nodal.cache_invalidations
    nodal.set_conditions(embedded=[second])
    assert nodal.cache_invalidations > invalidations
    expected = NodalPoisson(
        mesh, faces=changed_faces, embedded=[second], backend="lu"
    ).solve(source)
    assert _relative(nodal.solve(source), expected) < 1.0e-9

    operator = CellOperator(
        mesh, faces=faces, reaction=1.0, embedded=[first], backend="multigrid"
    )
    source_cells = lambda x, y: np.ones_like(x)  # noqa: E731
    operator.solve(source_cells)
    setups = operator.solver_setups
    operator.set_conditions(faces={"x_lower": Neumann(0.0)})
    assert operator.solver_setups > setups
    expected = CellOperator(
        mesh, faces=changed_faces, reaction=1.0, embedded=[first], backend="lu"
    ).solve(source_cells)
    assert _relative(operator.solve(source_cells), expected) < 1.0e-10
    setups = operator.solver_setups
    operator.set_conditions(embedded=[second])
    assert operator.solver_setups > setups
    expected = CellOperator(
        mesh, faces=changed_faces, reaction=1.0, embedded=[second], backend="lu"
    ).solve(source_cells)
    assert _relative(operator.solve(source_cells), expected) < 1.0e-10


def test_rebuilt_solvers_do_not_share_mutable_conditions_or_cycles() -> None:
    faces = {f: Dirichlet(0.0) for f in FACES}
    source = lambda x, y: np.exp(-((x - 0.45) ** 2 + (y - 0.55) ** 2) / 0.02)  # noqa: E731

    nodal = NodalPoisson(_nested(8), faces=faces, reaction=1.0, backend="multigrid")
    nodal_copy = nodal.rebuild(_nested(8))
    assert nodal_copy._faces is not nodal._faces
    assert nodal_copy.solver is not nodal.solver
    assert nodal_copy.solver.levels is not nodal.solver.levels
    nodal_copy.set_conditions(faces={"x_lower": Dirichlet(0.25)})
    nodal_source = np.ones(nodal.nodes.num_nodes)
    expected = NodalPoisson(
        _nested(8),
        faces={**faces, "x_lower": Dirichlet(0.25)},
        reaction=1.0,
        backend="lu",
    ).solve(nodal_source)
    assert _relative(nodal_copy.solve(nodal_source), expected) < 1.0e-10
    nodal.set_reaction(2.0)
    expected = NodalPoisson(_nested(8), faces=faces, reaction=2.0, backend="lu").solve(
        nodal_source
    )
    assert _relative(nodal.solve(nodal_source), expected) < 1.0e-10

    operator = CellOperator(_nested(8), faces=faces, reaction=1.0, backend="multigrid")
    copy = operator.rebuild(_nested(8))
    assert copy._faces is not operator._faces
    assert copy.solver.vcycle is not operator.solver.vcycle
    copy.set_conditions(faces={"x_lower": Dirichlet(0.25)})
    expected = CellOperator(
        _nested(8),
        faces={**faces, "x_lower": Dirichlet(0.25)},
        reaction=1.0,
        backend="lu",
    ).solve(source)
    assert _relative(copy.solve(source), expected) < 1.0e-10
    operator.set_conditions(faces={"x_upper": Neumann(0.0)})
    expected = CellOperator(
        _nested(8),
        faces={**faces, "x_upper": Neumann(0.0)},
        reaction=1.0,
        backend="lu",
    ).solve(source)
    assert _relative(operator.solve(source), expected) < 1.0e-10


def test_nodal_tensor_coefficient_changes_pattern_and_rebuilds() -> None:
    mesh = _nested(8)
    faces = {f: Dirichlet(0.0) for f in FACES}
    solver = NodalPoisson(mesh, faces=faces, coefficient=1.0, backend="multigrid")
    x, y = solver.nodes.coordinates.T
    source = np.sin(np.pi * x) * np.sin(np.pi * y)
    solver.solve(source)
    before = solver.matrix.nnz
    count = solver.nodes.cell_size.shape[0]
    tensor = np.zeros((count, 2, 2))
    tensor[:, 0, 0] = 2.0
    tensor[:, 1, 1] = 1.0
    tensor[:, 0, 1] = tensor[:, 1, 0] = 0.3
    solver.set_coefficient(tensor)
    assert solver.matrix.nnz > before
    assert solver.cache_invalidations == 1
    expected = NodalPoisson(mesh, faces=faces, coefficient=tensor, backend="lu").solve(
        source
    )
    assert _relative(solver.solve(source), expected) < 1.0e-10


def test_repeated_lu_set_calls_keep_one_factorization_object() -> None:
    mesh = _nested(8)
    faces = {f: Dirichlet(0.0) for f in FACES}
    operator = CellOperator(
        mesh,
        reaction=1.0,
        faces=faces,
        backend="lu",
        reuse_factorization=True,
    )
    operator.solve(1.0)
    factors: set[int] = set()
    for value in (1.1, 0.9, 1.2, 0.8, 1.0):
        for setter in (operator.set_diffusion, operator.set_reaction):
            setter(value)
            factor = (
                operator._factorization
                if operator._factorization is not None
                else operator._preconditioner
            )
            assert factor is not None
            assert (operator._factorization is None) != (
                operator._preconditioner is None
            )
            factors.add(id(factor))
            operator.solve(1.0)
    assert len(factors) <= 2


# Regrids that move some patches ------------------------------------------------#
def _blocks(
    shape: tuple[int, ...],
    levels: int,
    rng: np.random.Generator,
    before: list[np.ndarray] | None = None,
    share: float = 0.02,
    **options,
) -> tuple[AMRHierarchy, list[np.ndarray]]:
    """A hierarchy of aligned patch blocks and its blocks per level.

    From ``before`` (the blocks of another one) a ``share`` of the blocks come or go,
    at least one.
    """
    under = np.ones(tuple(n // 2 for n in shape), dtype=bool)
    masks = []
    mesh = AMRHierarchy(base_shape=shape, **options)
    for level in range(1, levels + 1):
        if before is None:
            mask = rng.random(under.shape) < 0.4
        else:
            mask = before[level - 1] ^ (rng.random(under.shape) < share)
            if level == 1:
                spot = tuple(rng.integers(0, n) for n in under.shape)
                mask[spot] = not before[level - 1][spot]
        mask &= under
        masks.append(mask)
        # the next level stays away from the edges of this one
        inner = mask.copy()
        for axis in range(len(shape)):
            for step in (1, -1):
                inner &= np.roll(mask, step, axis)
        under = inner
        for axis, factor in enumerate(mesh.level_ratio(level)):
            under = np.repeat(under, factor, axis=axis)
    for level, mask in enumerate(masks, start=1):
        ratio = mesh.level_ratio(level)
        for block in np.argwhere(mask):
            mesh.add_patch(
                level,
                tuple(
                    (2 * r * int(b), 2 * r * (int(b) + 1))
                    for b, r in zip(block, ratio, strict=True)
                ),
            )
    return mesh, masks


def _assert_same_matrix(found, expected, what: str) -> None:
    found, expected = found.copy(), expected.copy()
    found.sort_indices()
    expected.sort_indices()
    np.testing.assert_array_equal(found.indptr, expected.indptr, err_msg=what)
    np.testing.assert_array_equal(found.indices, expected.indices, err_msg=what)
    scale = max(float(np.abs(expected.data).max(initial=0.0)), 1.0)
    np.testing.assert_allclose(
        found.data, expected.data, rtol=0.0, atol=1.0e-12 * scale, err_msg=what
    )


def _assert_same_levels(found, expected, what: str) -> None:
    """The interpolations and coarse operators: a wrong one only costs iterations."""
    cycles = [getattr(solver, "vcycle", solver) for solver in (found, expected)]
    first, second = (
        [
            *cycle.interpolations,
            *(level.matrix for level in cycle.levels),
            cycle._coarsest_operator,
        ]
        for cycle in cycles
    )
    for one, other in zip(first, second, strict=True):
        assert one.shape == other.shape, what
        # by value: a product leaves out an entry that happens to cancel exactly
        assert abs(one - other).max() <= 1.0e-12 * abs(other).max(), what


def _varying(*x):
    return 1.0 + np.sin(5.0 * x[0]) ** 2 + x[-1]


def _disc(p):
    return (p[0] - 0.5) ** 2 + (p[1] - 0.45) ** 2 < 0.03


SQUARE, CUBE = (32, 32), (12, 12, 12)
GRADED = {"axis_nodes": (np.linspace(0.0, 1.0, 33) ** 1.3, None)}
RZ = {"geometry": "cylindrical"}
ANNULUS = {
    "bounds": ((1.0, 2.0), (0.0, 2.0 * np.pi)),
    "periodic": (False, True),
    "map": AnnulusMap(2),  # the same map object, as `AMRHierarchy.regrid` keeps it
}
MIXED = {
    "x_lower": Dirichlet(1.0),
    "x_upper": Neumann(0.3),
    "y_lower": Neumann(0.0),
    "y_upper": Dirichlet(0.0),
}
FLOATING = [EmbeddedFloating(_disc, 1.0)]
#: Every case: the base shape, the refined levels, the mesh's and the solver's options.
NODAL_MOVES = {
    "plain": (SQUARE, 1, {}, {}),
    "three levels": ((48, 48), 2, {}, {}),
    "mixed faces": (SQUARE, 2, {}, {"faces": MIXED}),
    "periodic": (SQUARE, 2, {"periodic": (True, False)}, {}),
    "singular": (SQUARE, 1, {"periodic": (True, True)}, {}),
    "coefficient": (SQUARE, 2, {}, {"coefficient": _varying, "reaction": 2.0}),
    "consistent": (SQUARE, 2, {}, {"mass": "consistent"}),
    "body": (SQUARE, 2, {}, {"embedded": [EmbeddedDirichlet(_disc, 1.0)]}),
    "surface": (SQUARE, 2, {}, {"embedded": [EmbeddedNeumann(_disc, 1.0)]}),
    "r-z": (SQUARE, 2, RZ, {"metric": "cylindrical"}),
    "graded": (SQUARE, 2, GRADED, {}),
    "mapped": (SQUARE, 1, ANNULUS, {}),
    "3D": (CUBE, 1, {}, {}),
    "1D": ((128,), 2, {}, {}),
    "ratio 3": (SQUARE, 1, {"refinement_ratio": 3}, {}),
    "ratio (2,3)": (SQUARE, 1, {"refinement_ratio": (2, 3)}, {}),
    "ratios [2,3]": (SQUARE, 2, {"refinement_ratio": [2, 3]}, {}),
    "ratios [(2,1),3]": (SQUARE, 2, {"refinement_ratio": [(2, 1), 3]}, {}),
    "graded ratio 3": (SQUARE, 1, {"refinement_ratio": 3, **GRADED}, {}),
    "1D ratios [2,3]": ((128,), 2, {"refinement_ratio": [2, 3]}, {}),
}
CELL_MOVES = {
    "plain": (SQUARE, 1, {}, {}),
    "three levels": ((48, 48), 2, {}, {}),
    "mixed faces": (SQUARE, 2, {}, {"faces": MIXED}),
    "symmetric": (SQUARE, 2, {}, {"faces": MIXED, "coarse_fine": "symmetric"}),
    "periodic": (SQUARE, 2, {"periodic": (True, False)}, {}),
    "coefficient": (SQUARE, 2, {}, {"diffusion": _varying, "reaction": _varying}),
    "body": (SQUARE, 2, {}, {"embedded": [EmbeddedDirichlet(_disc, 1.0)]}),
    "floating": (SQUARE, 2, {}, {"embedded": FLOATING}),
    "floating symmetric": (
        SQUARE,
        2,
        {},
        {"embedded": FLOATING, "coarse_fine": "symmetric"},
    ),
    "r-z": (SQUARE, 2, RZ, {}),
    "azimuthal": (SQUARE, 2, RZ, {"component": "azimuthal"}),
    "graded": (SQUARE, 2, GRADED, {}),
    "graded symmetric": (SQUARE, 2, GRADED, {"coarse_fine": "symmetric"}),
    "mapped": (SQUARE, 1, ANNULUS, {}),
    "3D": (CUBE, 1, {}, {}),
    "3D symmetric": (CUBE, 1, {}, {"coarse_fine": "symmetric"}),
    "1D": ((128,), 2, {}, {}),
    "ratio 3": (SQUARE, 1, {"refinement_ratio": 3}, {}),
    "ratio (2,3)": (SQUARE, 1, {"refinement_ratio": (2, 3)}, {}),
    "ratios [2,3]": (SQUARE, 2, {"refinement_ratio": [2, 3]}, {}),
    "ratios [(2,1),3]": (SQUARE, 2, {"refinement_ratio": [(2, 1), 3]}, {}),
    "graded ratio 3": (SQUARE, 1, {"refinement_ratio": 3, **GRADED}, {}),
    "1D ratios [2,3]": ((128,), 2, {"refinement_ratio": [2, 3]}, {}),
}


def _solver_of(kind: str, mesh: AMRHierarchy, options: dict, backend: str):
    """A solver on ``mesh`` and the arguments a rebuild must be given again."""
    if kind == "cells":
        tight = {"rtol": 1.0e-12}
        return CellOperator(mesh, backend=backend, **tight, **options), {}
    given = {}
    # with the matrices, whose rows a move keeps (`test_stencil_multigrid` has the others)
    chosen = (
        MultigridBackend(rtol=1.0e-12, matrix_free=False)
        if backend == "multigrid"
        else backend
    )
    if callable(options.get("coefficient")):
        centers = CompositeNodes(mesh).cell_centers
        given = {"coefficient": options["coefficient"](*centers.T)}
    return NodalPoisson(mesh, backend=chosen, **{**options, **given}), given


@pytest.mark.parametrize("backend", ["multigrid", "lu"])
@pytest.mark.parametrize(
    ("kind", "case"),
    [("nodal", case) for case in NODAL_MOVES]
    + [("cells", case) for case in CELL_MOVES],
)
def test_moved_patches_give_the_operator_of_a_fresh_solver(
    kind: str, case: str, backend: str
) -> None:
    """Regrid after regrid the rebuilt operator is the fresh one, most rows kept."""
    shape, levels, mesh_options, options = (
        NODAL_MOVES if kind == "nodal" else CELL_MOVES
    )[case]
    if case == "mapped" and backend == "multigrid" and kind == "cells":
        pytest.skip("the cell multigrid takes no mapped mesh yet")
    if case == "singular" and backend == "lu":
        pytest.skip("the LU takes no singular operator")
    rng = np.random.default_rng(len(case))
    mesh, blocks = _blocks(shape, levels, rng, **mesh_options)
    solver, _ = _solver_of(kind, mesh, options, backend)
    kept = 0
    for _ in range(5):
        mesh, blocks = _blocks(shape, levels, rng, blocks, **mesh_options)
        fresh, given = _solver_of(kind, mesh, options, backend)
        solver = solver.rebuild(mesh, **given)
        kept += solver.assembled_rows < fresh.assembled_rows
        _assert_same_matrix(solver.matrix, fresh.matrix, case)
        np.testing.assert_allclose(solver._constant, fresh._constant, atol=1.0e-11)
        if kind == "nodal":
            source = rng.standard_normal(fresh.nodes.num_nodes)
            _assert_same_matrix(solver.nodes.reduction, fresh.nodes.reduction, case)
        else:
            source = rng.standard_normal(fresh.cells.num_cells)
            np.testing.assert_array_equal(solver._one_sided, fresh._one_sided)
            for name in ("patch", "index", "owner", "centers", "volumes"):
                found, expected = (getattr(s.cells, name) for s in (solver, fresh))
                np.testing.assert_array_equal(found, expected, err_msg=name)
        assert _relative(solver.solve(source), fresh.solve(source)) < 1.0e-10
        if backend == "multigrid":
            _assert_same_levels(solver.solver, fresh.solver, case)
            rows = solver.solver.coarse_rows
            assert bool(rows) == (solver.assembled_rows < fresh.assembled_rows)
            # in 1D the count jumps by several with round-off in the operator
            slack = 1 if len(shape) > 1 else 20
            assert solver.solver.iterations <= fresh.solver.iterations + slack
    assert kept >= 3, "the moves were not reused"


@pytest.mark.parametrize("implementation", ["numpy", None])
@pytest.mark.parametrize("ratio", [3, (2, 3), [2, 3], [(2, 1), 3]])
def test_moves_take_ratios_per_axis_and_per_level(
    ratio, implementation: str | None
) -> None:
    """Both kernel versions splice meshes whose ratio differs by axis or level."""
    rng = np.random.default_rng(7)
    with xp.kernels.use_host_kernel_implementation(implementation):
        mesh, blocks = _blocks((16, 16), 2, rng, refinement_ratio=ratio)
        solver = NodalPoisson(mesh, backend="lu")
        for _ in range(3):
            mesh, blocks = _blocks((16, 16), 2, rng, blocks, refinement_ratio=ratio)
            fresh = NodalPoisson(mesh, backend="lu")
            solver = solver.rebuild(mesh)
            _assert_same_matrix(solver.matrix, fresh.matrix, str(ratio))
            source = rng.standard_normal(fresh.nodes.num_nodes)
            assert _relative(solver.solve(source), fresh.solve(source)) < 1.0e-10
            count = solver.nodes.cell_lower.shape[0]
            assert solver.nodes.cell_span.shape == (
                (count,) if mesh.isotropic else (count, 2)
            )
            cells = CellOperator(mesh, backend="lu").cells
            assert cells.span.shape == (
                (cells.num_cells,) if mesh.isotropic else (cells.num_cells, 2)
            )


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_a_rebuild_starts_from_the_solvers_present_operator(kind: str) -> None:
    """What was set since the setup (coefficient, reaction, a closed solver) is kept or redone."""
    rng = np.random.default_rng(5)
    mesh, blocks = _blocks(SQUARE, 2, rng)
    solver, _ = _solver_of(kind, mesh, {"reaction": 1.0}, "multigrid")
    changes = [
        lambda one: one.set_reaction(3.0),
        lambda one: one.set_conditions(faces={"x_lower": Dirichlet(0.25)}),
        lambda one: one.set_conditions(faces={"x_upper": Neumann(0.0)}),
        lambda one: one.close(),
        lambda one: (one.set_coefficient if kind == "nodal" else one.set_diffusion)(
            2.0
        ),
    ]
    options = [
        {"reaction": 3.0, "faces": {}},
        {"reaction": 3.0, "faces": {"x_lower": Dirichlet(0.25)}},
    ]
    last = {"x_lower": Dirichlet(0.25), "x_upper": Neumann(0.0)}
    options += [{"reaction": 3.0, "faces": last}] * 2
    name = "coefficient" if kind == "nodal" else "diffusion"
    options.append({"reaction": 3.0, "faces": last, name: 2.0})
    for change, expected in zip(changes, options, strict=True):
        change(solver)
        mesh, blocks = _blocks(SQUARE, 2, rng, blocks)
        solver = solver.rebuild(mesh)
        fresh, _ = _solver_of(kind, mesh, expected, "multigrid")
        assert solver.assembled_rows < fresh.assembled_rows
        _assert_same_matrix(solver.matrix, fresh.matrix, str(expected))
        _assert_same_levels(solver.solver, fresh.solver, str(expected))
        source = np.ones(np.size(fresh._values))
        assert _relative(solver.solve(source), fresh.solve(source)) < 1.0e-10


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_coefficients_that_change_away_from_a_move_are_taken(kind: str) -> None:
    """Fields that follow a front, on cells and nodes that stay as well."""
    rng = np.random.default_rng(9)
    mesh, blocks = _blocks(SQUARE, 2, rng)

    def fields(mesh: AMRHierarchy, front: float) -> dict:
        def coefficient(x, y):
            return np.where((x - front) ** 2 + (y - 0.5) ** 2 < 0.01, 3.0, 1.0)

        def reaction(x, y):
            return np.where((x - 0.5) ** 2 + (y - front) ** 2 < 0.01, 50.0, 1.0)

        if kind == "cells":
            return {"diffusion": coefficient, "reaction": reaction}
        nodes = CompositeNodes(mesh)
        return {
            "coefficient": coefficient(*nodes.cell_centers.T),
            "reaction": reaction(*nodes.coordinates.T),
        }

    solver, _ = _solver_of(kind, mesh, fields(mesh, 0.3), "multigrid")
    for front in (0.4, 0.6, 0.7):
        mesh, blocks = _blocks(SQUARE, 2, rng, blocks)
        given = fields(mesh, front)
        solver = solver.rebuild(mesh, **given)
        fresh, _ = _solver_of(kind, mesh, given, "multigrid")
        assert solver.assembled_rows < fresh.assembled_rows
        _assert_same_matrix(solver.matrix, fresh.matrix, kind)
        _assert_same_levels(solver.solver, fresh.solver, kind)
        source = np.ones(np.size(fresh._values))
        assert _relative(solver.solve(source), fresh.solve(source)) < 1.0e-10


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_other_conditions_and_bodies_at_a_move_give_a_fresh_answer(kind: str) -> None:
    rng = np.random.default_rng(6)
    mesh, blocks = _blocks(SQUARE, 2, rng)
    body = EmbeddedDirichlet(_disc, 1.0)
    options = {"reaction": 1.0, "embedded": [body]}
    solver, _ = _solver_of(kind, mesh, options, "multigrid")
    moved, _ = _blocks(SQUARE, 2, rng, blocks)
    other = EmbeddedDirichlet(lambda p: (p[0] - 0.7) ** 2 + p[1] ** 2 < 0.05, 2.0)
    for given in (
        {"faces": {"x_lower": Dirichlet(3.0)}},
        {"faces": {"y_lower": Neumann(0.0)}},
        {"faces": {"y_lower": Neumann(1.0)}},
        {"embedded": [other]},
        {"embedded": []},
        {"backend": "lu"},
        {"reaction": 4.0},
    ):
        rebuilt = solver.rebuild(moved, **given)
        changed = {key: value for key, value in given.items() if key != "backend"}
        fresh, _ = _solver_of(kind, moved, options | changed, "lu")
        source = np.ones(np.size(fresh._values))
        assert _relative(rebuilt.solve(source), fresh.solve(source)) < 1.0e-9


def _with_patches(*boxes, base: int = 32, ratio: int = 2) -> AMRHierarchy:
    """A square of ``base`` cells per axis with patches over the base cells ``boxes``."""
    mesh = AMRHierarchy(base_shape=(base, base), refinement_ratio=ratio)
    for box in boxes:
        mesh.add_patch(1, tuple((ratio * a, ratio * b) for a, b in box))
    return mesh


def _assert_like_fresh(rebuilt, fresh, what: str) -> None:
    """The operator, the multigrid levels if there are some, and a solution."""
    _assert_same_matrix(rebuilt.matrix, fresh.matrix, what)
    if hasattr(getattr(fresh.solver, "vcycle", fresh.solver), "interpolations"):
        _assert_same_levels(rebuilt.solver, fresh.solver, what)
    source = np.ones(np.size(fresh._values))
    assert _relative(rebuilt.solve(source), fresh.solve(source)) < 1.0e-9, what


def _corner(p):
    """The centre of the coarse cell at 4.5 / 32 is inside, that of the fine one next to it not."""
    return (p[0] < 4.6 / 32) & (p[1] < 4.6 / 32)


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_a_regrid_that_only_removes_unknowns(kind: str) -> None:
    gone, stays = ((4, 5), (4, 5)), ((12, 16), (12, 16))
    options: dict = {"reaction": 1.0}
    if kind == "cells":  # a cell of the coarse level comes back, unless it is in a body
        options["embedded"] = [EmbeddedDirichlet(_corner, 1.0)]
    solver, _ = _solver_of(kind, _with_patches(gone, stays), options, "multigrid")
    mesh = _with_patches(stays)
    fresh, _ = _solver_of(kind, mesh, options, "multigrid")
    assert fresh.free.size < solver.free.size
    rebuilt = solver.rebuild(mesh)
    assert rebuilt.assembled_rows < rebuilt.free.size
    _assert_like_fresh(rebuilt, fresh, kind)


@pytest.mark.parametrize("kind", [EmbeddedDirichlet, EmbeddedNeumann])
def test_coarse_nodes_in_a_body_after_a_move(kind) -> None:
    """Their larger diagonal is added once: to the rows built again, not to those kept."""
    discs = ((0.34, 0.33, 0.13), (0.72, 0.7, 0.09))
    options = {
        "reaction": 1.0,
        "embedded": [
            kind(
                lambda p, x=x, y=y, r=r: (p[0] - x) ** 2 + (p[1] - y) ** 2 < r * r, 1.0
            )
            for x, y, r in discs
        ],
    }
    stays = ((6, 10), (6, 10))
    before = _with_patches(stays, ((20, 24), (18, 22)))
    solver, _ = _solver_of("nodal", before, options, "multigrid")
    after = _with_patches(stays, ((20, 24), (20, 24)))
    fresh, _ = _solver_of("nodal", after, options, "multigrid")
    rebuilt = solver.rebuild(after)
    assert rebuilt.assembled_rows < rebuilt.free.size
    orphans = _orphans(fresh.solver.interpolations[0])
    built = rebuilt.solver.coarse_rows[0]
    assert orphans.any() and built < orphans.size
    _assert_like_fresh(rebuilt, fresh, kind.__name__)


def _raises(*x):
    raise ArithmeticError


@pytest.mark.parametrize("solved", [True, False])
@pytest.mark.parametrize("body", [EmbeddedDirichlet, EmbeddedFloating, None])
@pytest.mark.parametrize("backend", ["multigrid", "lu"])
def test_a_refused_change_before_and_after_a_move(backend, body, solved) -> None:
    """A rebuild starts from the operator as it was, and what it gives can be refused too."""
    faces = {"x_lower": Dirichlet(1.0), "y_upper": Neumann(0.5)}
    options = {
        "diffusion": _varying,
        "reaction": lambda x, y: 1.0 + x,  # varies: not for the compiled solver
        "faces": faces,
        "embedded": [] if body is None else [body(_disc, 1.0)],
    }

    def refuse(operator: CellOperator) -> None:
        with pytest.raises(ArithmeticError):
            operator.set_conditions(
                {"x_lower": Neumann(3.0)}, embedded=[EmbeddedDirichlet(_raises, 1.0)]
            )
        with pytest.raises(ArithmeticError):
            operator.set_conditions({"x_lower": Dirichlet(_raises)})
        if solved:  # the solver is set up again, and the next rebuild starts from it
            operator.solve(np.ones(operator.cells.num_cells))

    stays = ((12, 16), (12, 16))
    meshes = [_with_patches(((a, a + 4), (4, 8)), stays) for a in (4, 8, 12)]
    operator, _ = _solver_of("cells", meshes[0], options, backend)
    for mesh in meshes[1:]:
        refuse(operator)
        operator = operator.rebuild(mesh)
        assert operator.assembled_rows < operator.free.size
        fresh, _ = _solver_of("cells", mesh, options, backend)
        _assert_like_fresh(operator, fresh, "rebuilt")
        refuse(operator)
        _assert_same_matrix(operator.matrix, fresh.matrix, "refused")
        for name, value in (("diffusion", lambda x, y: 2.0 + x * y), ("reaction", 3.0)):
            for one in (operator, fresh):
                getattr(one, f"set_{name}")(value)
            _assert_like_fresh(operator, fresh, name)
            refuse(operator)
        for name in ("diffusion", "reaction"):
            getattr(operator, f"set_{name}")(options[name])


@pytest.mark.parametrize("before", [Neumann(0.0), Dirichlet(0.0)])
@pytest.mark.parametrize(
    ("ratio", "mass", "backend"),
    [
        (2, "lumped", "multigrid"),
        (2, "consistent", "lu"),
        (4, "lumped", "lu"),
        (4, "lumped", "multigrid"),
    ],
)
def test_a_wall_changes_its_condition_next_to_a_patch_that_stays(
    ratio: int, mass: str, backend: str, before
) -> None:
    # nodes hang from the nodes of the wall
    after = Dirichlet(0.0) if isinstance(before, Neumann) else Neumann(0.0)
    chosen = MultigridBackend(matrix_free=False) if backend == "multigrid" else backend
    options = {"reaction": 1.0, "mass": mass, "backend": chosen}
    wall = ((4, 6), (0, 2))
    old = _with_patches(wall, ((10, 12), (4, 6)), base=16, ratio=ratio)
    new = _with_patches(wall, ((12, 14), (12, 14)), base=16, ratio=ratio)
    solver = NodalPoisson(old, faces={"y_lower": before}, **options)
    rebuilt = solver.rebuild(new, faces={"y_lower": after})
    fresh = NodalPoisson(new, faces={"y_lower": after}, **options)
    assert rebuilt.assembled_rows < fresh.assembled_rows
    _assert_like_fresh(rebuilt, fresh, f"{ratio} {mass} {backend}")


def test_a_pinned_node_changes_next_to_a_patch_that_stays() -> None:
    stays = ((4, 6), (4, 6))
    old = _with_patches(stays, ((10, 12), (4, 6)), base=16, ratio=4)
    new = _with_patches(stays, ((12, 14), (12, 14)), base=16, ratio=4)
    corner = np.array([16, 16])  # of the patch: nodes hang from it
    numbers = [
        int(np.flatnonzero((CompositeNodes(mesh).lattice == corner).all(axis=1))[0])
        for mesh in (old, new)
    ]
    solver = NodalPoisson(old, pinned=[numbers[0]], reaction=1.0)
    for pinned in ([], [numbers[1]]):
        rebuilt = solver.rebuild(new, pinned=pinned)
        fresh = NodalPoisson(new, pinned=pinned, reaction=1.0)
        assert rebuilt.assembled_rows < fresh.assembled_rows
        _assert_like_fresh(rebuilt, fresh, str(pinned))


class _MovingDisc:
    """A body of the user's that is changed in place."""

    def __init__(self, centre: float) -> None:
        self.centre = centre

    def __call__(self, p):
        return (p[0] - self.centre) ** 2 + (p[1] - 0.5) ** 2 < 0.02


class _Disc:
    """A disc that is moved in place."""

    def __init__(self, centre: tuple[float, float], radius: float) -> None:
        self.centre, self.radius = centre, radius

    def __call__(self, p):
        x, y = self.centre
        return (p[0] - x) ** 2 + (p[1] - y) ** 2 < self.radius**2


@pytest.mark.parametrize("backend", ["multigrid", "lu"])
@pytest.mark.parametrize("kind", ["nodal", "cells"])
@pytest.mark.parametrize(
    ("before", "after"),
    [
        ((0.4,), (0.6,)),
        ((0.4,), (0.401,)),  # the surface moves within the cells
        ((0.25, 0.75), (0.75, 0.25)),  # the same cells, other bodies
        ((0.4,), (0.4,)),
    ],
)
def test_a_body_changed_in_place_moves_with_its_patches(
    kind: str, backend: str, before: tuple, after: tuple
) -> None:
    discs = [_MovingDisc(centre) for centre in before]
    options = {
        "reaction": 1.0,
        "embedded": [
            EmbeddedDirichlet(disc, value)
            for disc, value in zip(discs, (1.0, -1.0), strict=False)
        ],
    }
    old = _with_patches(((2, 4), (4, 6)), ((26, 28), (4, 6)))
    new = _with_patches(((2, 4), (4, 6)), ((26, 28), (8, 10)))
    solver, _ = _solver_of(kind, old, options, backend)
    for disc, centre in zip(discs, after, strict=True):
        disc.centre = centre
    rebuilt = solver.rebuild(new)
    fresh, _ = _solver_of(kind, new, options, backend)
    assert rebuilt.assembled_rows < fresh.assembled_rows
    _assert_like_fresh(rebuilt, fresh, f"{kind} {before} {after}")


@pytest.mark.parametrize("backend", ["multigrid", "lu"])
@pytest.mark.parametrize("kind", ["nodal", "cells"])
@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("after", [0.6, 0.4, 0.4045])
def test_a_body_changed_in_place_between_two_levels_of_patches(
    kind: str, backend: str, fixed: bool, after: float
) -> None:
    """The coarse space without the finest patches has patches that move as well.

    With the last shift only cells in a patch that stays go into or out of the body.
    """
    disc = _MovingDisc(0.4)
    if fixed:
        body = EmbeddedDirichlet(disc, 1.0)
    else:
        other = EmbeddedNeumann if kind == "nodal" else EmbeddedFloating
        body = other(disc, 1.0)
    options = {"reaction": 1.0, "embedded": [body]}
    meshes = []
    for place in (4, 20):
        mesh = _with_patches(((16, 20), (14, 18)), ((24, 28), (place, place + 4)))
        mesh.add_patch(2, ((66, 78), (58, 70)))  # over the body's surface
        mesh.add_patch(2, ((100, 108), (4 * place + 4, 4 * place + 12)))
        meshes.append(mesh)
    solver, _ = _solver_of(kind, meshes[0], options, backend)
    disc.centre = after
    rebuilt = solver.rebuild(meshes[1])
    fresh, _ = _solver_of(kind, meshes[1], options, backend)
    _assert_like_fresh(rebuilt, fresh, f"{kind} {fixed} {after}")


@pytest.mark.parametrize("backend", ["multigrid", "lu"])
@pytest.mark.parametrize("kind", ["nodal", "neumann", "cells"])
@pytest.mark.parametrize("ratio", [2, 4])
def test_a_body_leaves_or_enters_a_hanging_node(
    kind: str, ratio: int, backend: str
) -> None:
    """A body over a single hanging node: away from the surface it has afterwards."""
    away, edge = (0.9, 0.1), (6 / 16, 5.5 / 16)
    disc = _Disc(edge, 0.6 / 16 / ratio)
    body = (EmbeddedNeumann if kind == "neumann" else EmbeddedDirichlet)(disc, 1.0)
    kind = "cells" if kind == "cells" else "nodal"
    options = {"reaction": 1.0, "embedded": [body]}
    stays = ((2, 6), (4, 8))
    old = _with_patches(stays, ((12, 14), (4, 6)), base=16, ratio=ratio)
    new = _with_patches(stays, ((12, 14), (10, 12)), base=16, ratio=ratio)
    for before, after in ((edge, away), (away, edge)):
        disc.centre = before
        solver, _ = _solver_of(kind, old, options, backend)
        disc.centre = after
        rebuilt = solver.rebuild(new)
        fresh, _ = _solver_of(kind, new, options, backend)
        assert rebuilt.assembled_rows < fresh.assembled_rows
        _assert_like_fresh(rebuilt, fresh, f"{kind} {before} {after}")


@pytest.mark.parametrize("implementation", ["numpy", None])
def test_a_kept_row_with_a_column_that_is_gone_is_an_error(
    implementation: str | None,
) -> None:
    old = sparse.csr_matrix(np.array([[1.0, 2.0], [0.0, 3.0]]))
    none = sparse.csr_matrix((0, 1))
    with xp.kernels.use_host_kernel_implementation(implementation):
        with pytest.raises(RuntimeError, match="a column that is gone"):
            spliced(old, none, np.array([0, 1]), np.array([-1, 0]))
        kept = spliced(old, none, np.array([1]), np.array([-1, 0]))
    assert kept.toarray().tolist() == [[3.0]]


def test_an_array_of_the_old_layout_must_be_given_again() -> None:
    """Also when the new layout has as many cells: the values would sit in the wrong places."""
    meshes = []
    for column in (2, 3):
        mesh = AMRHierarchy(base_shape=(16, 16))
        mesh.add_patch(1, ((4 * column, 4 * column + 4), (8, 12)))
        meshes.append(mesh)
    old, new = meshes
    count = CompositeCells(old).num_cells
    assert count == CompositeCells(new).num_cells
    values = 1.0 + np.arange(count) / count
    cells = CellOperator(old, diffusion=values, reaction=values)
    with pytest.raises(ValueError, match="diffusion array belongs to the old layout"):
        cells.rebuild(new, reaction=1.0)
    with pytest.raises(ValueError, match="reaction array belongs to the old layout"):
        cells.rebuild(new, diffusion=1.0)
    rebuilt = cells.rebuild(new, diffusion=values[::-1], reaction=2.0)
    fresh = CellOperator(new, diffusion=values[::-1], reaction=2.0)
    assert _relative(rebuilt.solve(1.0), fresh.solve(1.0)) < 1.0e-10
    nodal = NodalPoisson(old, coefficient=values)
    with pytest.raises(ValueError, match="coefficient array belongs to the old layout"):
        nodal.rebuild(new)
    # a function is evaluated on the new cells, also after `set_diffusion`
    cells = CellOperator(old, diffusion=1.0, reaction=_varying)
    cells.set_diffusion(_varying)
    fresh = CellOperator(new, diffusion=_varying, reaction=_varying)
    assert _relative(cells.rebuild(new).solve(1.0), fresh.solve(1.0)) < 1.0e-10


@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_a_move_without_compiled_kernels_gives_the_same_operator(kind: str) -> None:
    rng = np.random.default_rng(7)
    mesh, blocks = _blocks(SQUARE, 2, rng)
    moved, _ = _blocks(SQUARE, 2, rng, blocks)
    found = []
    for implementation in ("numpy", None):
        with xp.kernels.use_host_kernel_implementation(implementation):
            solver, _ = _solver_of(kind, mesh, {"reaction": 1.0}, "multigrid")
            found.append(solver.rebuild(moved))
    first, second = found
    assert first.assembled_rows == second.assembled_rows < first.free.size
    assert first.solver.coarse_rows == second.solver.coarse_rows
    _assert_same_matrix(first.matrix, second.matrix, kind)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("moved", [False, True])
def test_a_node_that_hangs_from_hanging_ones_takes_a_linear_function(
    ndim: int, moved: bool
) -> None:
    # the level 2 patch reaches the edge of the level 1 patch: a chain of constraints
    def mesh(first: int) -> AMRHierarchy:
        hierarchy = AMRHierarchy(base_shape=(16,) * ndim)
        hierarchy.add_patch(1, ((4, 12),) * ndim)
        hierarchy.add_patch(2, ((8, 14),) + ((10, 16),) * (ndim - 1))
        hierarchy.add_patch(1, ((first, first + 4),) + ((24, 28),) * (ndim - 1))
        return hierarchy

    solver = NodalPoisson(
        mesh(4 if moved else 20), backend=MultigridBackend(matrix_free=False)
    )
    if moved:
        solver = solver.rebuild(mesh(20))
        assert solver.assembled_rows < solver.free.size
    nodes = solver.nodes
    slave, master, _ = nodes._constraints
    assert nodes.hanging[master].any(axis=1).any()  # there is a chain
    assert not nodes.reduction[:, np.flatnonzero(nodes.hanging)].nnz
    values = 1.0 + nodes.lattice @ np.arange(2.0, 2.0 + ndim)
    np.testing.assert_allclose(nodes.reduction @ values, values, rtol=1e-13)


#: Rebuilds both solvers after a move, for a process that finds no compiler.
NO_COMPILER_CHECK = """
import numpy as np
from patchwork import AMRHierarchy, CellOperator, NodalPoisson
from patchwork.kernels import cells_touching, splice_cells, splice_rows, transpose_rows
from patchwork.solvers.multigrid import MultigridBackend

def mesh(last):
    h = AMRHierarchy(base_shape=(32, 32))
    for i in (4, 12, last):
        h.add_patch(1, ((i, i + 4), (8, 12)))
    return h

for make in (
    lambda h: NodalPoisson(h, backend=MultigridBackend(matrix_free=False)),
    lambda h: CellOperator(h, reaction=1.0, backend="multigrid"),
):
    old, new = mesh(20), mesh(24)
    moved, fresh = make(old).rebuild(new), make(new)
    assert moved.assembled_rows < fresh.assembled_rows
    assert abs(moved.matrix - fresh.matrix).max() < 1e-12
for module in (cells_touching, splice_cells, splice_rows, transpose_rows):
    assert module.kernel.selected() == "numpy", module.__name__
"""


@pytest.mark.slow
def test_a_move_where_there_is_no_compiler(tmp_path: Path) -> None:
    # as in Pyodide: the kernels choose their version themselves, none is set
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("CC", "CXX", "CUNUMPY_HOST_KERNEL_IMPLEMENTATION")
    }
    environment |= {"PATH": str(tmp_path), "PATCHWORK_KERNEL_CACHE": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", NO_COMPILER_CHECK],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("implementation", ["numpy", None])
def test_the_kernels_of_a_move_on_random_matrices(implementation: str | None) -> None:
    """Against SciPy and a loop; empty rows, no kept and no fresh rows included."""
    rng = np.random.default_rng(8)

    def random(rows: int, columns: int) -> sparse.csr_matrix:
        dense = rng.random((rows, columns)) * (rng.random((rows, columns)) < 0.3)
        return sparse.csr_matrix(dense)

    with xp.kernels.use_host_kernel_implementation(implementation):
        for kept_share in (0.0, 0.6, 1.0):
            old = random(20, 15)
            stay = np.flatnonzero(rng.random(20) < kept_share)
            # 25 new rows and 18 new columns, all old columns kept
            source = np.full(25, -1, dtype=np.int64)
            source[np.sort(rng.permutation(25)[: stay.size])] = stay
            columns = np.sort(rng.permutation(18)[:15]).astype(np.int64)
            fresh = random(25 - stay.size, 18)
            expected = np.zeros((25, 18))
            expected[np.flatnonzero(source < 0)] = fresh.toarray()
            for row in np.flatnonzero(source >= 0):
                expected[row, columns] = old.toarray()[source[row]]
            found = spliced(old, fresh, source, columns)
            np.testing.assert_array_equal(found.toarray(), expected)
            assert found.nnz == np.count_nonzero(expected)

            chosen = rng.random(15) < kept_share
            np.testing.assert_array_equal(
                transposed_rows(old, chosen).toarray(), old.toarray()[:, chosen].T
            )
            for corners in (2, 4, 8):
                cells = rng.integers(0, 30, (40, corners)).astype(np.int32)
                marked = rng.random(30) < 0.1 + 0.1 * kept_share
                np.testing.assert_array_equal(
                    any_corner(marked, cells), marked[cells].any(axis=1)
                )


@pytest.mark.parametrize("nodal", [True, False])
def test_the_coarse_product_after_a_move_is_the_full_one(nodal: bool) -> None:
    """On random operators and interpolations, unsymmetric, unknowns coming and going."""
    rng = np.random.default_rng(10)

    def random(rows: int, columns: int, entries: int) -> np.ndarray:
        return rng.random((rows, columns)) * (
            rng.random((rows, columns)) < entries / 80
        )

    def renumbered(old: int, gone: int, came: int) -> tuple[np.ndarray, np.ndarray]:
        """Old to new and new to old numbers, both increasing, -1 for none."""
        stay = np.sort(rng.permutation(old)[gone:])
        at = np.sort(rng.permutation(stay.size + came)[came:])
        to_new = np.full(old, -1, dtype=np.int64)
        source = np.full(stay.size + came, -1, dtype=np.int64)
        to_new[stay], source[at] = at, stay
        return to_new, source

    def carried(old, rows, columns, changed):
        """``old`` in the new numbers, the ``changed`` rows (and what came) at random."""
        new = random(rows[1].size, columns[1].size, 2)
        kept = np.flatnonzero((rows[1] >= 0) & ~changed)
        there = columns[1] >= 0
        new[kept] = 0.0
        new[np.ix_(kept, there)] = old[np.ix_(rows[1][kept], columns[1][there])]
        # a kept row has no entry in a column that is gone
        gone = columns[0] < 0
        old[np.ix_(rows[1][kept], gone)] = 0.0
        return new

    reused = 0
    for _ in range(20):
        fine, coarse = renumbered(80, 3, 4), renumbered(30, 1, 2)
        operator = random(80, 80, 2) + np.eye(80)
        interpolation = random(80, 30, 2)
        interpolation[interpolation > 0.6] = 1.0  # a fine unknown of its own
        points = (fine[1] < 0) | (rng.random(fine[1].size) < 0.02)
        rows = (fine[1] < 0) | (rng.random(fine[1].size) < 0.02)
        new_interpolation = carried(interpolation, fine, coarse, points)
        new_operator = carried(operator, fine, fine, rows)
        before = sparse.csr_matrix(interpolation)
        found, built = _moved_galerkin(
            (before, _galerkin(before, sparse.csr_matrix(operator), nodal)),
            sparse.csr_matrix(new_interpolation),
            points,
            sparse.csr_matrix(new_operator),
            LevelChange(*fine, rows),
            LevelChange(*coarse, np.zeros(0, dtype=bool)),
            nodal,
        )
        expected = new_interpolation.T @ new_operator @ new_interpolation
        empty = np.diag(expected) == 0.0
        expected[empty, empty] = 1.0
        if nodal:
            orphans = new_interpolation.max(axis=0) < 1.0
            assert 0 < orphans.sum() < orphans.size
            expected[orphans, orphans] *= 1.0 + ORPHAN_DIAGONAL
        np.testing.assert_allclose(found.toarray(), expected, rtol=0.0, atol=1.0e-13)
        reused += not built.all()
    assert reused > 5


def _moving_disc(n: int, step: int) -> AMRHierarchy:
    """A disc refined in blocks of four cells, ``step`` blocks to the right."""
    blocks = n // 4
    x = (np.arange(blocks) + 0.5) / blocks
    inside = (x[:, None] - 0.5 - step / blocks) ** 2 + (x - 0.5) ** 2 < 0.09
    tags = np.repeat(np.repeat(inside, 4, axis=0), 4, axis=1)
    return AMRHierarchy(base_shape=(n, n)).regrid(
        {0: tags}, method="quadtree", block_size=4
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_a_small_move_costs_a_third_of_a_fresh_setup(kind: str) -> None:
    before, after = _moving_disc(512, 0), _moving_disc(512, 1)
    boxes = [{patch.box for patch in mesh.patches} for mesh in (before, after)]
    assert 0.0 < len(boxes[1] - boxes[0]) / len(boxes[1]) <= 0.1
    solver, _ = _solver_of(kind, before, {"reaction": 1.0}, "multigrid")
    times: dict[str, list[float]] = {"fresh": [], "moved": []}
    for _ in range(3):  # one after the other, so that a slow spell hits both
        start = time.perf_counter()
        fresh, _ = _solver_of(kind, after, {"reaction": 1.0}, "multigrid")
        middle = time.perf_counter()
        moved = solver.rebuild(after)
        times["fresh"].append(middle - start)
        times["moved"].append(time.perf_counter() - middle)
    assert moved.assembled_rows < 0.1 * fresh.free.size
    source = np.random.default_rng(0).standard_normal(np.size(fresh._values))
    assert _relative(moved.solve(source), fresh.solve(source)) < 1.0e-10
    assert min(times["moved"]) <= min(times["fresh"]) / 3.0, times


@pytest.mark.skipif(not Path("/proc/self/statm").exists(), reason="reads /proc")
@pytest.mark.parametrize("kind", ["nodal", "cells"])
def test_the_memory_stays_flat_over_ten_moves(kind: str) -> None:
    """The process grows by less than one more solver would take."""

    def resident() -> float:
        gc.collect()
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**20

    meshes = [_moving_disc(64, step) for step in (0, 1)]
    solver, _ = _solver_of(kind, meshes[0], {"reaction": 1.0}, "multigrid")
    for step in range(1, 5):  # the caches and the allocator settle
        solver = solver.rebuild(meshes[step % 2])
    before = resident()
    for step in range(5, 15):
        solver = solver.rebuild(meshes[step % 2])
        assert solver.assembled_rows < solver.free.size
    assert resident() - before < 5.0  # MB; ten solvers of 8000 unknowns take over 50


def test_ten_regrid_rebuilds_release_the_old_solver_state() -> None:
    faces = {f: Dirichlet(0.0) for f in FACES}
    for kind in ("nodal", "cells"):
        if kind == "nodal":
            solver = NodalPoisson(_quadtree_mesh(), faces=faces, backend="multigrid")
        else:
            solver = CellOperator(
                _quadtree_mesh(), faces=faces, reaction=1.0, backend="multigrid"
            )
        previous = []
        for step in range(10):
            previous.append(weakref.ref(solver))
            solver = solver.rebuild(_quadtree_mesh(step % 2 == 1))
        gc.collect()
        assert all(ref() is None for ref in previous), kind


DEVICE_CLOSE_CHECK = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import AMRHierarchy, Dirichlet, NodalPoisson

with kernel_testing.fake_cupy_session():
    mesh = AMRHierarchy(base_shape=(8, 8))
    faces = {
        f: Dirichlet(0.0)
        for f in ("x_lower", "x_upper", "y_lower", "y_upper")
    }
    solver = NodalPoisson(mesh, faces=faces, backend="lu")
    source = np.ones(solver.nodes.num_nodes)
    host = solver.solve(source)
    solver.close()
    assert solver.solver is None
    device = solver.solve(xp.asarray(source))
    assert solver.solver is not None
    assert np.allclose(xp.to_numpy(device), host, rtol=0, atol=1.0e-12)
"""


def test_a_device_solve_rebuilds_a_closed_solver() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(DEVICE_CLOSE_CHECK)


MPIRUN = shutil.which("mpirun")
REUSE_JOB = Path(__file__).with_name("_mpi_reuse_job.py")


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize(
    "ranks",
    [pytest.param(2, marks=pytest.mark.slow), 3],
)
def test_rebuild_on_placed_hierarchies_under_mpi(ranks: int) -> None:
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(REUSE_JOB)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]
