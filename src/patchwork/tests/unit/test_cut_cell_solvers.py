"""Cut-cell solvers, conductors, backends and markers (step 6.3)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from simgeometry import Circle, Cylinder, Sphere

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CutCellGeometry,
    CutCellOperator,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    EmbeddedNeumann,
    Neumann,
    NodalPoisson,
)
from patchwork.solvers import cut_cell_operator as cut_module

FACES2 = ("x_lower", "x_upper", "y_lower", "y_upper")
FACES3 = FACES2 + ("z_lower", "z_upper")
MPIRUN = shutil.which("mpirun")


def _smooth(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y) + 0.3 * (x + 0.2 * y)


def _source2(x, y):
    return 2.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y)


def _smooth3(x, y, z):
    return np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z) + 0.3 * (
        x + 0.2 * y + 0.1 * z
    )


def _source3(x, y, z):
    return 3.0 * np.pi**2 * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)


def _order(previous: float, current: float, ratio: float) -> float:
    return float(np.log(previous / current) / np.log(ratio))


def _cut_disk(n: int, radius: float = 0.25) -> CutCellGeometry:
    return CutCellGeometry(AMRHierarchy(base_shape=(n, n)), Circle((0.5, 0.5), radius))


def test_cell_operator_cut_cell_poisson_analytic_and_conservation() -> None:
    previous = None
    for n in (8, 16, 32):
        geometry = _cut_disk(n)
        operator = CellOperator(
            AMRHierarchy(base_shape=(n, n)),
            cut_cells=geometry,
            cut_boundary=Dirichlet(_smooth),
            faces={face: Dirichlet(_smooth) for face in FACES2},
        )
        solution = operator.solve(_source2)
        fluid = operator.cut_cell.fluid
        error = np.abs(
            solution[fluid] - _smooth(*operator.cut_cell.geometry.centroids[fluid].T)
        )
        l2 = float(
            np.sqrt(np.sum(error**2 * operator.cut_cell.geometry.fluid_volume[fluid]))
        )
        maximum = float(error.max())
        if previous is not None:
            assert _order(previous[0], l2, 2.0) > 1.8
            assert _order(previous[1], maximum, 2.0) > 1.4
        previous = (l2, maximum)
        balance = operator.cut_cell.energy_balance(solution, _source2)
        assert abs(balance["residual"]) < 1e-11
        assert (
            abs(
                balance["source"]
                + balance["boundary_flux"]
                - balance["reaction"]
                + balance["residual"]
            )
            < 1e-11
        )
        assert np.max(np.abs(operator.cut_cell.residual(solution, _source2))) < 1e-11

    # 3D cut sphere and cylinder solve checks.
    sphere_geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8, 8)), Sphere((0.5, 0.5, 0.5), 0.25)
    )
    sphere = CellOperator(
        AMRHierarchy(base_shape=(8, 8, 8)),
        cut_cells=sphere_geometry,
        cut_boundary=Dirichlet(_smooth3),
        faces={face: Dirichlet(_smooth3) for face in FACES3},
    )
    solution = sphere.solve(_source3)
    fluid = sphere.cut_cell.fluid
    error = solution[fluid] - _smooth3(*sphere.cut_cell.geometry.centroids[fluid].T)
    assert (
        float(np.sqrt(np.sum(error**2 * sphere.cut_cell.geometry.fluid_volume[fluid])))
        < 2e-3
    )
    balance = sphere.cut_cell.energy_balance(solution, _source3)
    assert abs(balance["residual"]) < 1e-10

    cylinder_geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8, 8)),
        Cylinder((0.5, 0.5, 0.0), (0.5, 0.5, 1.0), 0.25),
    )
    cylinder = CellOperator(
        AMRHierarchy(base_shape=(8, 8, 8)),
        cut_cells=cylinder_geometry,
        cut_boundary=Dirichlet(_smooth3),
        faces={face: Dirichlet(_smooth3) for face in FACES3},
    )
    solution = cylinder.solve(_source3)
    fluid = cylinder.cut_cell.fluid
    error = solution[fluid] - _smooth3(*cylinder.cut_cell.geometry.centroids[fluid].T)
    assert np.max(np.abs(error)) < 1.1e-2
    assert np.max(np.abs(cylinder.cut_cell.residual(solution, _source3))) < 1e-10


def test_cell_operator_cut_cell_wrapper_updates_and_scope() -> None:
    mesh = AMRHierarchy(base_shape=(12, 12))
    geometry = CutCellGeometry(mesh, Circle((0.5, 0.5), 0.25))
    operator = CellOperator(
        mesh,
        cut_cells=geometry,
        cut_boundary=Dirichlet(_smooth),
        faces={face: Dirichlet(_smooth) for face in FACES2},
        backend="gmres",
    )
    solution = operator.solve(_source2)
    assert solution.dtype == np.float64
    assert operator.backend_used == "gmres"
    assert operator.matrix.shape == (operator.cut_cell.num_groups,) * 2
    assert operator.solver_info["iterations"] >= 0
    assert operator.apply(solution).shape == (operator.cut_cell.num_groups,)
    assert operator.gradient(solution).shape == (geometry.cells.num_cells, 2)
    assert operator.curl(solution).shape == (geometry.cells.num_cells, 2)

    # set_conditions, set_diffusion and set_reaction delegate and keep solving.
    operator.set_conditions(
        faces={face: Dirichlet(0.0) for face in FACES2},
        boundary=Dirichlet(0.0),
    )
    zero = operator.solve(lambda x, y: 0.0 * x)
    assert np.max(np.abs(zero)) < 1e-12
    operator.set_diffusion(2.0)
    operator.set_reaction(1.0)
    changed = operator.solve(_source2)
    assert changed.shape == (geometry.cells.num_cells,)
    assert np.max(np.abs(operator.cut_cell.residual(changed, _source2))) < 1e-7
    # potential= writes a patch field on the hierarchy.
    operator.solve(_source2, potential="u_cut")
    assert "u_cut" in mesh.field_names

    # Floating sources can be changed through the wrapper's body_values too.
    def inside(points):
        return (points[0] - 0.5) ** 2 + (points[1] - 0.5) ** 2 < 0.25**2

    log_u0 = 0.3
    log_a = -1.0 / (2.0 * np.pi)

    def log_exact(x, y):
        radius = np.hypot(x - 0.5, y - 0.5)
        return log_u0 + log_a * np.log(radius / 0.25)

    floating = CellOperator(
        mesh,
        cut_cells=geometry,
        cut_boundary=EmbeddedFloating(inside, 0.0),
        faces={face: Dirichlet(log_exact) for face in FACES2},
    )
    # The exact log field has body value U0 and body flux -2*pi*A = 1.
    floating.set_conditions(body_values=[1.0])
    floating_solution = floating.solve(lambda x, y: 0.0 * x)
    assert floating.floating_values(floating_solution)[0] == pytest.approx(
        log_u0, abs=5e-3
    )
    fluid = floating.cut_cell.fluid
    error = floating_solution[fluid] - log_exact(
        *floating.cut_cell.geometry.centroids[fluid].T
    )
    assert float(np.sqrt(np.mean(error**2))) < 1e-3

    # Cut-cell scope is scalar; azimuthal and embedded bodies are refused.
    with pytest.raises(ValueError, match="scalar"):
        CellOperator(
            AMRHierarchy(base_shape=(4, 4), geometry="cylindrical"),
            cut_cells=_cut_disk(4, 0.1),
            component="azimuthal",
        )
    with pytest.raises(ValueError, match="not both"):
        CellOperator(
            AMRHierarchy(base_shape=(4, 4)),
            cut_cells=geometry,
            embedded=(EmbeddedDirichlet(lambda p: p[0] > 0.5, 0.0),),
        )


def test_nodal_poisson_cut_cells_converge_2d_and_3d() -> None:
    radius = 0.25

    def exact(x, y):
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
        return r2 * r2 - radius**4

    def source(x, y):
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
        # The exact solution is only meant to solve outside the body: make the
        # source inside the body different, so ignoring the cut body fails.
        return np.where(r2 < radius**2, 1000.0, -16.0 * r2)

    previous = None
    for n in (8, 16, 32):
        geometry = _cut_disk(n, radius)
        solver = NodalPoisson(
            AMRHierarchy(base_shape=(n, n)),
            cut_cells=geometry,
            cut_boundary=Dirichlet(0.0),
            faces={face: Dirichlet(exact) for face in FACES2},
        )
        x, y = solver.nodes.coordinates.T
        solution = solver.solve(source(x, y))
        outside = ~geometry.body.contains_points(np.stack([x, y]))
        error = np.abs(solution - exact(x, y))[outside]
        l2 = float(np.sqrt(np.sum(error**2 * solver.volumes[outside])))
        if previous is not None:
            assert _order(previous, l2, 2.0) > 1.8
        previous = l2
        residual = solver.matrix @ solution[solver.unknowns] - (
            solver.load @ source(x, y) + solver.constant
        )
        assert np.max(np.abs(residual)) < 1e-10

    geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8, 8)), Sphere((0.5, 0.5, 0.5), radius)
    )

    def exact3(x, y, z):
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
        return r2 * r2 - radius**4

    def source3(x, y, z):
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
        return -20.0 * r2

    solver = NodalPoisson(
        AMRHierarchy(base_shape=(8, 8, 8)),
        cut_cells=geometry,
        cut_boundary=Dirichlet(0.0),
        faces={face: Dirichlet(exact3) for face in FACES3},
    )
    x, y, z = solver.nodes.coordinates.T
    solution = solver.solve(source3(x, y, z))
    outside = ~geometry.body.contains_points(np.stack([x, y, z]))
    assert np.max(np.abs(solution - exact3(x, y, z))[outside]) < 5e-3


def test_nodal_poisson_cut_neumann_and_embedded_wrappers() -> None:
    radius = 0.25

    def exact(x, y):
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
        return (r2 - radius**2) ** 2

    def source(x, y):
        r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
        return np.where(r2 < radius**2, 1000.0, -16.0 * r2 + 8.0 * radius**2)

    errors = []
    for n in (8, 16, 32):
        geometry = _cut_disk(n, radius)
        solver = NodalPoisson(
            AMRHierarchy(base_shape=(n, n)),
            cut_cells=geometry,
            cut_boundary=Neumann(0.0),
            faces={face: Dirichlet(exact) for face in FACES2},
        )
        x, y = solver.nodes.coordinates.T
        solution = solver.solve(source(x, y))
        outside = ~geometry.body.contains_points(np.stack([x, y]))
        error = np.abs(solution - exact(x, y))[outside]
        errors.append(float(np.sqrt(np.sum(error**2 * solver.volumes[outside]))))
    assert _order(errors[0], errors[1], 2.0) > 1.5
    assert _order(errors[1], errors[2], 2.0) > 1.8

    geometry = _cut_disk(8, radius)
    embedded = NodalPoisson(
        AMRHierarchy(base_shape=(8, 8)),
        cut_cells=geometry,
        cut_boundary=EmbeddedNeumann(geometry.body.contains_points, 0.0),
        faces={face: Dirichlet(exact) for face in FACES2},
    )
    plain = NodalPoisson(
        AMRHierarchy(base_shape=(8, 8)),
        cut_cells=geometry,
        cut_boundary=Neumann(0.0),
        faces={face: Dirichlet(exact) for face in FACES2},
    )
    x, y = embedded.nodes.coordinates.T
    solution = embedded.solve(source(x, y))
    other = plain.solve(source(x, y))
    assert np.max(np.abs(solution - other)) < 1e-12


def test_cut_cell_backends_and_small_cell_preconditioning(monkeypatch) -> None:
    geometry = _cut_disk(12)
    reference = CutCellOperator(
        AMRHierarchy(base_shape=(12, 12)),
        geometry=geometry,
        boundary=Dirichlet(_smooth),
        faces={face: Dirichlet(_smooth) for face in FACES2},
    )
    expected = reference.solve(_source2)
    scale = max(float(np.abs(expected).max()), 1.0)
    for backend in ("lu", "gmres", "iterative", "auto", "distributed"):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(12, 12)),
            geometry=geometry,
            boundary=Dirichlet(_smooth),
            faces={face: Dirichlet(_smooth) for face in FACES2},
            backend=backend,
        )
        solution = operator.solve(_source2)
        assert np.max(np.abs(solution - expected)) < 1e-7 * scale, backend
        assert operator.backend_used in ("lu", "gmres", "distributed-gmres")
        assert np.max(np.abs(operator.residual(solution, _source2))) < 1e-8

    if cut_module._HAS_PETSC:
        for backend in ("petsc", "amg", "multigrid"):
            operator = CutCellOperator(
                AMRHierarchy(base_shape=(12, 12)),
                geometry=geometry,
                boundary=Dirichlet(_smooth),
                faces={face: Dirichlet(_smooth) for face in FACES2},
                backend=backend,
            )
            solution = operator.solve(_source2)
            assert np.max(np.abs(solution - expected)) < 1e-6 * scale
            assert operator.backend_used == backend
            assert operator.solver_info["iterations"] >= 0
            assert np.max(np.abs(operator.residual(solution, _source2))) < 1e-6

    # Missing PETSc/pyamg falls back to the available GMRES path.
    monkeypatch.setattr(cut_module, "_HAS_PETSC", False)
    for backend in ("petsc", "amg", "multigrid"):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(12, 12)),
            geometry=geometry,
            boundary=Dirichlet(_smooth),
            faces={face: Dirichlet(_smooth) for face in FACES2},
            backend=backend,
        )
        solution = operator.solve(_source2)
        assert operator.backend_used == "gmres-fallback"
        assert np.max(np.abs(solution - expected)) < 1e-7 * scale

    # A 1e-12 sliver with iterative backends: bounded condition, small residual.
    n = 32
    theta = 1e-12
    xb = (n - 1 + theta) / n
    from patchwork import implicit_body

    body = implicit_body(
        lambda points: xb - points[0], (0.0,), (1.0,), ndim=1, exact=True
    )
    for backend in ("gmres", "petsc", "amg"):
        if backend != "gmres" and not cut_module._HAS_PETSC:
            continue
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n,)),
            body=body,
            boundary=Dirichlet(0.0),
            faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
            backend=backend,
        )
        solution = operator.solve(lambda x: np.ones_like(x))
        assert (
            np.max(np.abs(operator.residual(solution, lambda x: np.ones_like(x))))
            < 1e-8
        )
        assert operator.solver_info["iterations"] < 200

    complex_operator = CutCellOperator(
        AMRHierarchy(base_shape=(12, 12)),
        geometry=_cut_disk(12),
        boundary=Dirichlet(_smooth),
        faces={face: Dirichlet(_smooth) for face in FACES2},
        reaction=0.5j,
        backend="petsc",
    )
    complex_solution = complex_operator.solve(_source2)
    assert complex_solution.dtype == complex
    assert complex_operator.backend_used == "gmres-fallback"
    assert np.max(np.abs(complex_operator.residual(complex_solution, _source2))) < 1e-7

    with pytest.raises(ValueError, match="backend"):
        CutCellOperator(
            AMRHierarchy(base_shape=(8, 8)),
            geometry=_cut_disk(8),
            backend="unknown",
        )


def test_cut_cell_markers_deposit_gather_and_edge_rules() -> None:
    geometry = _cut_disk(16)
    cells = geometry.cells
    # fluid, body, exactly on the cut surface (closed -> body), either side
    points = np.array(
        [
            [0.5, 0.5, 0.75, 0.75 + 1e-9, 0.75 - 1e-9, 0.25],
            [0.1, 0.5, 0.5, 0.5, 0.5, 0.25],
        ]
    )
    charges = np.array([1.5, 2.5, -3.0, 0.75, 0.4, 1.25])
    field = geometry.deposit(points, charges)
    assert field.dtype == np.float64
    fluid_charge = 1.5 + 0.75 + 1.25  # off-body cells, including the just-fluid side
    assert field.sum() == pytest.approx(fluid_charge, abs=1e-14)
    assert np.count_nonzero(field) == 3
    # Each fluid marker's full weight is on one fluid cell; gather reads it back.
    for index in (0, 3, 5):
        one = geometry.deposit(points[:, index : index + 1], charges[index : index + 1])
        assert one.sum() == pytest.approx(charges[index], abs=1e-14)
        cell = cells.locate(points[:, index : index + 1])[0]
        assert one[cell] == pytest.approx(charges[index], abs=1e-14)
        assert geometry.gather(points[:, index : index + 1], one)[0] == pytest.approx(
            charges[index], abs=1e-14
        )
    # Body, surface and inside markers deposit nothing and gather zero.
    for index in (1, 2, 4):
        one = geometry.deposit(points[:, index : index + 1], charges[index : index + 1])
        assert np.all(one == 0.0)
        assert geometry.gather(points[:, index : index + 1], field)[0] == 0.0

    # A marker on a shared patch boundary is counted once in one leaf cell.
    mesh = AMRHierarchy(base_shape=(8, 8))
    mesh.add_patch(level=1, box=((8, 16), (8, 16)))
    seam_geometry = CutCellGeometry(mesh, Circle((0.5, 0.5), 0.25))
    # (0.5, 0.85) lies on the shared coarse-fine seam, outside the body.
    seam = np.array(
        [
            [0.5, 0.5 - 1e-9, 0.5 + 1e-9, 0.2],
            [0.85, 0.85, 0.85, 0.85],
        ]
    )
    seam_charges = np.array([2.0, 0.5, -0.5, -1.0])
    seam_field = seam_geometry.deposit(seam, seam_charges)
    assert seam_field.sum() == pytest.approx(seam_charges.sum(), abs=1e-14)
    assert np.count_nonzero(seam_field) == 3
    # the two sides of the seam lie in different leaf cells and both conserve
    left = seam_geometry.deposit(seam[:, 1:2], seam_charges[1:2])
    right = seam_geometry.deposit(seam[:, 2:3], seam_charges[2:3])
    assert left.sum() == pytest.approx(0.5, abs=1e-14)
    assert right.sum() == pytest.approx(-0.5, abs=1e-14)
    assert np.count_nonzero(left) == 1 and np.count_nonzero(right) == 1
    left_cell = seam_geometry.cells.locate(seam[:, 1:2])
    right_cell = seam_geometry.cells.locate(seam[:, 2:3])
    seam_cell = seam_geometry.cells.locate(seam[:, 0:1])
    assert left_cell[0] != right_cell[0]
    assert seam_cell[0] == right_cell[0]  # seam goes to the cell on its upper side
    assert seam_field[left_cell[0]] == pytest.approx(0.5, abs=1e-14)
    assert seam_field[right_cell[0]] == pytest.approx(2.0 - 0.5, abs=1e-14)
    # markers outside the domain deposit nothing and patches reports -1
    patches = np.zeros(2, dtype=np.int64)
    outside = seam_geometry.deposit(
        np.array([[-0.5, 1.5], [-0.5, 1.5]]),
        np.array([5.0, 6.0]),
        patches=patches,
    )
    assert np.all(outside == 0.0)
    assert patches.tolist() == [-1, -1]

    # Empty marker arrays are a no-op; non-finite points deposit nothing.
    empty = geometry.deposit(points[:, :0], charges[:0])
    assert empty.shape == (cells.num_cells,) and np.all(empty == 0.0)
    assert geometry.gather(points[:, :0], field).shape == (0,)
    nonfinite = np.array([[np.nan, np.inf, 0.1], [0.5, 0.5, 0.1]])
    nonfinite_field = geometry.deposit(nonfinite, np.ones(3))
    assert np.count_nonzero(nonfinite_field) == 1
    assert np.array_equal(geometry.gather(nonfinite, nonfinite_field), [0.0, 0.0, 1.0])

    # float32 marker arrays are accumulated in double precision.
    points32 = points[:, [0, 1, 5]].astype(np.float32)
    charges32 = charges[[0, 1, 5]].astype(np.float32)
    field32 = geometry.deposit(points32, charges32)
    assert field32.dtype == np.float64
    assert field32.sum() == pytest.approx(
        float(charges32[[0, 2]].astype(np.float64).sum()), abs=1e-6
    )

    # The ordinary cell/node deposit is unchanged: Q0 deposit is its cut-cell partner.
    ordinary = cells.deposit(points[:, :2], charges[:2])
    assert ordinary.sum() == pytest.approx(charges[:2].sum(), abs=1e-14)
    assert cells.gather(points[:, :2], ordinary).sum() == pytest.approx(
        charges[:2].sum(), abs=1e-14
    )


def test_cut_cell_floating_and_embedded_conductors() -> None:
    def outer(x, y):
        return x + 0.2 * y

    def inside(points):
        return (points[0] - 0.5) ** 2 + (points[1] - 0.5) ** 2 < 0.25**2

    body = Circle((0.5, 0.5), 0.25)
    for source in (0.0, 1.25):
        floating = CutCellOperator(
            AMRHierarchy(base_shape=(16, 16)),
            body=body,
            boundary=EmbeddedFloating(inside, source),
            faces={face: Dirichlet(outer) for face in FACES2},
        )
        solution = floating.solve(lambda x, y: 0.0 * x)
        augmented = np.concatenate(
            [floating.group_values(solution), floating.floating_values(solution)]
        )
        body_row = (floating.matrix @ augmented)[-1]
        assert body_row == pytest.approx(source, abs=1e-11)
        value = floating.floating_values(solution)[0]
        solid = floating.solid
        assert np.allclose(solution[solid], value, atol=1e-12)
        assert np.max(np.abs(floating.residual(solution, lambda x, y: 0.0 * x))) < 1e-10
        # The isolated body carries zero net source; the Wrapper sees the same.
        wrapped = CellOperator(
            AMRHierarchy(base_shape=(16, 16)),
            cut_cells=CutCellGeometry(AMRHierarchy(base_shape=(16, 16)), body),
            cut_boundary=EmbeddedFloating(inside, source),
            faces={face: Dirichlet(outer) for face in FACES2},
        )
        wrapped_solution = wrapped.solve(lambda x, y: 0.0 * x)
        assert np.max(np.abs(wrapped_solution - solution)) < 1e-12
        assert wrapped.floating_values(wrapped_solution)[0] == pytest.approx(
            value, abs=1e-12
        )

    # Independent analytic conductor check: u = U0 + A log(r/R) solves Laplace
    # outside the body, has constant body value U0 and body flux 1 = -2*pi*A.
    log_u0 = 0.3
    log_a = -1.0 / (2.0 * np.pi)

    def log_exact(x, y):
        radius = np.hypot(x - 0.5, y - 0.5)
        return log_u0 + log_a * np.log(radius / 0.25)

    log_errors = []
    for n in (16, 32):
        log_floating = CutCellOperator(
            AMRHierarchy(base_shape=(n, n)),
            body=body,
            boundary=EmbeddedFloating(inside, 1.0),
            faces={face: Dirichlet(log_exact) for face in FACES2},
        )
        log_solution = log_floating.solve(lambda x, y: 0.0 * x)
        assert log_floating.floating_values(log_solution)[0] == pytest.approx(
            log_u0, abs=1e-3
        )
        log_fluid = log_floating.fluid
        log_error = log_solution[log_fluid] - log_exact(
            *log_floating.geometry.centroids[log_fluid].T
        )
        log_l2 = float(
            np.sqrt(
                np.sum(log_error**2 * log_floating.geometry.fluid_volume[log_fluid])
                / log_floating.geometry.fluid_volume[log_fluid].sum()
            )
        )
        assert log_l2 < 5e-4
        log_errors.append(log_l2)
    assert _order(log_errors[0], log_errors[1], 2.0) > 1.7

    # EmbeddedDirichlet and EmbeddedNeumann behave as their plain cut conditions.
    embedded_d = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=body,
        boundary=EmbeddedDirichlet(inside, 0.4),
        faces={face: Dirichlet(outer) for face in FACES2},
    )
    plain_d = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=body,
        boundary=Dirichlet(0.4),
        faces={face: Dirichlet(outer) for face in FACES2},
    )
    assert (
        np.max(
            np.abs(
                embedded_d.solve(lambda x, y: 0.0 * x)
                - plain_d.solve(lambda x, y: 0.0 * x)
            )
        )
        < 1e-12
    )

    embedded_n = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=body,
        boundary=EmbeddedNeumann(inside, 0.5),
        faces={face: Dirichlet(outer) for face in FACES2},
    )
    plain_n = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=body,
        boundary=Neumann(0.5),
        faces={face: Dirichlet(outer) for face in FACES2},
    )
    solution_n = embedded_n.solve(lambda x, y: 0.0 * x)
    solution_plain = plain_n.solve(lambda x, y: 0.0 * x)
    # Both are unaffected by the body condition wrapper; the field matches.
    assert np.max(np.abs(solution_n - solution_plain)) < 1e-12

    # A floating conductor spanning a coarse-fine patch seam: the analytic
    # log solution fixes its potential independently of the assembled row.
    mesh = AMRHierarchy(base_shape=(16, 16))
    mesh.add_patch(level=1, box=((16, 32), (16, 32)))
    seam_floating = CutCellOperator(
        mesh,
        body=body,
        boundary=EmbeddedFloating(inside, 1.0),
        faces={face: Dirichlet(log_exact) for face in FACES2},
    )
    solution = seam_floating.solve(lambda x, y: 0.0 * x)
    assert seam_floating.floating_values(solution)[0] == pytest.approx(log_u0, abs=2e-3)
    augmented = np.concatenate(
        [
            seam_floating.group_values(solution),
            seam_floating.floating_values(solution),
        ]
    )
    assert (seam_floating.matrix @ augmented)[-1] == pytest.approx(1.0, abs=1e-10)


def test_cut_cell_solver_edges_and_refusals(monkeypatch) -> None:
    # Empty fluid (body filling the domain) gives a clear error in all solvers.
    with pytest.raises(ValueError, match="no fluid cells"):
        CutCellOperator(
            AMRHierarchy(base_shape=(4, 4)),
            body=Circle((0.5, 0.5), 1.0),
        )
    full = CutCellGeometry(AMRHierarchy(base_shape=(4, 4)), Circle((0.5, 0.5), 1.0))
    with pytest.raises(ValueError, match="no fluid cells"):
        CellOperator(AMRHierarchy(base_shape=(4, 4)), cut_cells=full)
    no_nodes = NodalPoisson(AMRHierarchy(base_shape=(4, 4)), cut_cells=full)
    assert no_nodes.free.size == 0

    # Every cell is cut by the body, with fluid in each cell's corner.
    all_cut_mesh = AMRHierarchy(base_shape=(2, 2))
    all_cut = CutCellGeometry(all_cut_mesh, Circle((0.5, 0.5), 0.6))
    assert np.all((all_cut.volume_fraction > 0.0) & (all_cut.volume_fraction < 1.0))
    for redistribution in ("merge", "none"):
        all_cut_operator = CellOperator(
            all_cut_mesh,
            cut_cells=all_cut,
            cut_boundary=Dirichlet(0.0),
            faces={face: Dirichlet(0.0) for face in FACES2},
            reaction=1.0,
            redistribution=redistribution,
        )
        all_cut_solution = all_cut_operator.solve(lambda x, y: 1.0 + 0.0 * x)
        assert np.all(np.isfinite(all_cut_solution))
        assert (
            np.max(
                np.abs(
                    all_cut_operator.cut_cell.residual(
                        all_cut_solution, lambda x, y: 1.0 + 0.0 * x
                    )
                )
            )
            < 1e-12
        )

    # One sliver, periodic body, mapped/cylindrical and vector scopes.
    n = 16
    theta = 1e-12
    xb = (n - 1 + theta) / n
    from patchwork import implicit_body

    sliver = implicit_body(
        lambda points: xb - points[0], (0.0,), (1.0,), ndim=1, exact=True
    )
    sliver_operator = CellOperator(
        AMRHierarchy(base_shape=(n,)),
        cut_cells=CutCellGeometry(AMRHierarchy(base_shape=(n,)), sliver),
        cut_boundary=Dirichlet(0.0),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        backend="gmres",
    )
    solution = sliver_operator.solve(lambda x: np.ones_like(x))
    assert np.all(np.isfinite(solution))
    assert (
        np.max(
            np.abs(
                sliver_operator.cut_cell.residual(solution, lambda x: np.ones_like(x))
            )
        )
        < 1e-8
    )

    periodic = CellOperator(
        AMRHierarchy(base_shape=(8, 8), periodic=(True, True)),
        cut_cells=CutCellGeometry(
            AMRHierarchy(base_shape=(8, 8), periodic=(True, True)),
            Circle((0.0, 0.5), 0.2),
        ),
        cut_boundary=Dirichlet(0.0),
        reaction=1.0,
        backend="amg" if cut_module._HAS_PETSC else "gmres",
    )
    periodic_solution = periodic.solve(lambda x, y: 1.0 + 0.0 * x)
    assert np.all(np.isfinite(periodic_solution))
    balance = periodic.cut_cell.energy_balance(
        periodic_solution, lambda x, y: 1.0 + 0.0 * x
    )
    assert (
        abs(balance["source"] + balance["boundary_flux"] - balance["reaction"]) < 1e-8
    )

    cylindrical = AMRHierarchy(base_shape=(4, 4), geometry="cylindrical")
    mapped = AMRHierarchy(
        base_shape=(4, 8),
        bounds=((0.5, 1.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map=__import__("patchwork").AnnulusMap(2),
    )
    geometry = _cut_disk(4, 0.2)
    for mesh in (cylindrical, mapped):
        with pytest.raises(ValueError, match="Cartesian"):
            NodalPoisson(mesh, cut_cells=geometry)
    cylindrical_operator = CutCellOperator(
        cylindrical, body=Circle((0.5, 0.5), 0.2), boundary=Dirichlet(0.0)
    )
    assert cylindrical_operator.geometry.total_body_volume > 0.0
    mapped_operator = CutCellOperator(
        mapped, body=Circle((0.75, 0.0), 0.2), boundary=Dirichlet(0.0)
    )
    assert mapped_operator.geometry.total_body_volume == pytest.approx(
        np.pi * 0.2**2, rel=2e-2
    )
    mapped_cell = CellOperator(
        mapped,
        cut_cells=CutCellGeometry(mapped, Circle((0.75, 0.0), 0.2)),
        cut_boundary=Dirichlet(0.0),
    )
    assert mapped_cell.cut_cell.geometry.total_body_volume > 0.0
    with pytest.raises(ValueError, match="scalar"):
        CellOperator(
            AMRHierarchy(base_shape=(4, 4), geometry="cylindrical"),
            cut_cells=geometry,
            component="azimuthal",
        )

    # Missing PETSc fallback is also covered in the backends test above; here
    # verify NodalPoisson refuses floating cut bodies and callable cut values.
    with pytest.raises(NotImplementedError, match="floating"):
        NodalPoisson(
            AMRHierarchy(base_shape=(4, 4)),
            cut_cells=geometry,
            cut_boundary=EmbeddedFloating(
                lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2 < 0.04
            ),
        )
    with pytest.raises(NotImplementedError, match="scalar"):
        NodalPoisson(
            AMRHierarchy(base_shape=(4, 4)),
            cut_cells=geometry,
            cut_boundary=Dirichlet(lambda x, y: x + y),
        )


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize(
    "ranks",
    [
        pytest.param(1, marks=pytest.mark.slow),
        pytest.param(2, marks=pytest.mark.slow),
        3,
        pytest.param(4, marks=pytest.mark.slow),
    ],
)
def test_cut_cell_distributed_solve_and_markers(ranks: int) -> None:
    job = Path(__file__).with_name("_mpi_cut_cell_job.py")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(job)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-3000:] + result.stderr[-2000:]
