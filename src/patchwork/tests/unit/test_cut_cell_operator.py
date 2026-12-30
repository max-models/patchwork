"""Tests of the cut-cell diffusion operator and small-cell redistribution."""

from __future__ import annotations

import numpy as np
import pytest
from simgeometry import Circle, Rectangle, Sphere

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CutCellGeometry,
    CutCellOperator,
    Dirichlet,
    Neumann,
    implicit_body,
)
from patchwork.maps.mapping import AnnulusMap, ColellaMap

FACES2 = ("x_lower", "x_upper", "y_lower", "y_upper")
FACES3 = FACES2 + ("z_lower", "z_upper")


def _constant(value: complex):
    def values(*coordinates):
        return value + 0.0 * coordinates[0]

    return values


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


def _linear(x, y):
    return x + 0.2 * y + 0.3


def _repo_order(previous: float, current: float, ratio: float) -> float:
    return float(np.log(previous / current) / np.log(ratio))


def _volume_l2(error: np.ndarray, volume: np.ndarray) -> float:
    return float(np.sqrt(np.sum(error**2 * volume)))


def test_interface_measures_and_quadrature_are_consistent() -> None:
    geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(16, 16)), Circle((0.5, 0.5), 0.25)
    )
    area = geometry.interface_area.sum()
    assert area == pytest.approx(2.0 * np.pi * 0.25, rel=1e-3)
    assert np.linalg.norm(geometry.interface_vector.sum(axis=0)) < 1e-7
    samples = geometry.interface_sample_cell
    weights = geometry.interface_sample_weight
    points = geometry.interface_sample_point
    normals = geometry.interface_sample_normal
    assert samples.size == weights.size == normals.shape[0]
    assert np.all(weights > 0.0)
    cell_area = np.bincount(
        samples, weights=weights, minlength=geometry.cells.num_cells
    )
    np.testing.assert_allclose(cell_area, geometry.interface_area, atol=1e-13)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-10)
    notion = np.column_stack(
        [
            np.bincount(
                samples,
                weights=weights * points[:, axis],
                minlength=geometry.cells.num_cells,
            )
            for axis in range(2)
        ]
    )
    np.testing.assert_allclose(
        notion,
        geometry.interface_area[:, None] * geometry.interface_centroid,
        atol=1e-13,
    )
    # Independent per-cell arc: circle R=0.25 in [0.3125, 0.375]^2.
    radius = 0.25
    low_x, low_y = 0.3125, 0.3125
    cross = 0.5 - np.sqrt(radius**2 - (0.5 - low_x) ** 2)
    angle_left = np.arctan2(cross - 0.5, low_x - 0.5)
    angle_bottom = np.arctan2(low_y - 0.5, cross - 0.5)
    if angle_bottom < angle_left:
        angle_bottom += 2.0 * np.pi
    arc = radius * (angle_bottom - angle_left)
    vector = radius * np.array(
        [
            np.sin(angle_bottom) - np.sin(angle_left),
            -np.cos(angle_bottom) + np.cos(angle_left),
        ]
    )
    cell = 85
    assert geometry.interface_area[cell] == pytest.approx(arc, rel=1e-3)
    mask = geometry.interface_sample_cell == cell
    quad_vector = np.sum(
        geometry.interface_sample_weight[mask, None]
        * geometry.interface_sample_normal[mask],
        axis=0,
    )
    np.testing.assert_allclose(quad_vector, vector, rtol=1e-3, atol=1e-12)
    np.testing.assert_allclose(
        geometry.interface_vector[cell], vector, rtol=1e-3, atol=1e-12
    )
    aligned = CutCellGeometry(
        AMRHierarchy(base_shape=(4, 4)), Rectangle((0.5, 0.5), (0.5, 0.5))
    )
    assert aligned.interface_area.sum() == pytest.approx(2.0, abs=1e-12)
    np.testing.assert_allclose(
        aligned.interface_vector.sum(axis=0), np.zeros(2), atol=1e-12
    )


def test_2d_disk_manufactured_converges_and_conserves() -> None:
    previous = None
    l2_orders, max_orders = [], []
    for n in (8, 16, 32):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n, n)),
            body=Circle((0.5, 0.5), 0.25),
            boundary=Dirichlet(_smooth),
            faces={face: Dirichlet(_smooth) for face in FACES2},
        )
        solution = operator.solve(_source2)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - _smooth(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        maximum = float(error.max())
        if previous is not None:
            l2_orders.append(_repo_order(previous[0], l2, 2.0))
            max_orders.append(_repo_order(previous[1], maximum, 2.0))
        previous = (l2, maximum)
        balance = operator.energy_balance(solution, _source2)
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
        residual = operator.residual(solution, _source2)
        assert np.max(np.abs(residual)) < 1e-11
    assert min(l2_orders) > 1.8
    assert min(max_orders) > 1.4


@pytest.mark.slow
def test_3d_sphere_manufactured_converges_and_conserves() -> None:
    previous = None
    previous_n = None
    l2_orders, max_orders = [], []
    for n in (8, 12, 16):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n, n, n)),
            body=Sphere((0.5, 0.5, 0.5), 0.25),
            boundary=Dirichlet(_smooth3),
            faces={face: Dirichlet(_smooth3) for face in FACES3},
        )
        solution = operator.solve(_source3)
        fluid = operator.fluid
        error = np.abs(
            solution[fluid] - _smooth3(*operator.geometry.centroids[fluid].T)
        )
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        maximum = float(error.max())
        if previous is not None and previous_n is not None:
            ratio = n / previous_n
            l2_orders.append(_repo_order(previous[0], l2, ratio))
            max_orders.append(_repo_order(previous[1], maximum, ratio))
        previous = (l2, maximum)
        previous_n = n
    assert min(l2_orders) > 1.8  # observed ~1.81–1.87
    assert min(max_orders) > 1.4
    balance = operator.energy_balance(solution, _source3)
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


def test_1d_dirichlet_neumann_and_coefficient_jump() -> None:
    # Dirichlet cut interval at theta = 0.37: max-norm second order.
    previous = None
    for n in (16, 32, 64):
        xb = (n - 1 + 0.37) / n
        body = implicit_body(
            lambda points, xb=xb: xb - points[0],
            (0.0,),
            (1.0,),
            ndim=1,
            exact=True,
        )
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n,)),
            body=body,
            boundary=Dirichlet(0.0),
            faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        )
        solution = operator.solve(lambda x: np.ones_like(x))
        x = operator.geometry.centroids[operator.fluid, 0]
        error = float(np.max(np.abs(solution[operator.fluid] - x * (xb - x) / 2.0)))
        if previous is not None:
            assert _repo_order(previous, error, 2.0) > 1.9
        previous = error

    # Neumann cut face with u = x^2: n_body = -x, d_n u = -2 xb.
    xb = 0.6
    body = implicit_body(
        lambda points: xb - points[0], (0.0,), (1.0,), ndim=1, exact=True
    )
    mesh = AMRHierarchy(base_shape=(32,))
    operator = CutCellOperator(
        mesh,
        body=body,
        boundary=Neumann(-2.0 * xb),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Neumann(0.0)},
    )
    solution = operator.solve(lambda x: -2.0 * np.ones_like(x))
    x = operator.geometry.centroids[operator.fluid, 0]
    assert np.max(np.abs(solution[operator.fluid] - x**2)) < 3e-4
    balance = operator.energy_balance(solution, lambda x: -2.0 * np.ones_like(x))
    assert (
        abs(balance["source"] + balance["boundary_flux"] - balance["reaction"]) < 1e-12
    )

    # Discontinuous coefficient across the face between a full and a cut cell.
    n = 4
    xb = 0.7
    body = implicit_body(
        lambda points: xb - points[0], (0.0,), (1.0,), ndim=1, exact=True
    )
    a_left, a_right = 1.0, 4.0
    length_left, length_right = 0.5, 0.2
    flux = 1.0 / (length_left / a_left + length_right / a_right)
    value_at_face = flux * length_left / a_left

    def exact(x):
        return np.where(
            x <= 0.5,
            flux * x / a_left,
            value_at_face + flux * (x - 0.5) / a_right,
        )

    operator = CutCellOperator(
        AMRHierarchy(base_shape=(n,)),
        body=body,
        boundary=Dirichlet(1.0),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(1.0)},
        diffusion=np.array([a_left, a_left, a_right, a_right]),
    )
    solution = operator.solve(lambda x: 0.0 * x)
    x = operator.geometry.centroids[operator.fluid, 0]
    assert np.max(np.abs(solution[operator.fluid] - exact(x))) < 1e-12
    balance = operator.energy_balance(solution, lambda x: 0.0 * x)
    assert abs(balance["residual"]) < 1e-12


def test_2d_cut_face_neumann_and_touching_body_boundary() -> None:
    # Radial analytic Neumann solution u = (x-1/2)^2 + (y-1/2)^2 on the disc.
    def radial(x, y):
        return (x - 0.5) ** 2 + (y - 0.5) ** 2

    previous = None
    for n in (8, 16, 32, 64):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n, n)),
            body=Circle((0.5, 0.5), 0.25),
            boundary=Neumann(0.5),
            faces={face: Dirichlet(radial) for face in FACES2},
        )
        solution = operator.solve(lambda x, y: -4.0 + 0.0 * x)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - radial(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        if previous is not None:
            assert _repo_order(previous, l2, 2.0) > 1.8
        previous = l2
        balance = operator.energy_balance(solution, lambda x, y: -4.0 + 0.0 * x)
        assert abs(balance["source"] + balance["boundary_flux"]) < 1e-12

    # Linear manufactured solution with a variable normal derivative on the
    # curved body: the interface quadrature must converge, not stall.
    def body_normal_derivative(x, y):
        return (x - 0.3) / 0.12 + 0.2 * (y - 0.5) / 0.12

    errors = []
    for n in (8, 16, 32):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n, n)),
            body=Circle((0.3, 0.5), 0.12),
            boundary=Neumann(body_normal_derivative),
            faces={face: Dirichlet(_linear) for face in FACES2},
        )
        solution = operator.solve(lambda x, y: 0.0 * x)
        fluid = operator.fluid
        errors.append(
            float(
                np.max(
                    np.abs(
                        solution[fluid] - _linear(*operator.geometry.centroids[fluid].T)
                    )
                )
            )
        )
    assert errors[1] < errors[0]
    assert errors[2] < errors[1]
    assert errors[2] < 1e-5

    # A body touching the lower domain boundary still converges second order.
    previous = None
    for n in (8, 16, 32):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n, n)),
            body=Circle((0.5, 0.25), 0.25),
            boundary=Dirichlet(_smooth),
            faces={face: Dirichlet(_smooth) for face in FACES2},
        )
        solution = operator.solve(_source2)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - _smooth(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        maximum = float(error.max())
        if previous is not None:
            assert _repo_order(previous[0], l2, 2.0) > 1.8
            assert _repo_order(previous[1], maximum, 2.0) > 1.4
        previous = (l2, maximum)
        balance = operator.energy_balance(solution, _source2)
        assert abs(balance["residual"]) < 1e-11


def test_multiple_bodies_precedence_and_disconnected_fluid() -> None:
    bodies = [Circle((0.3, 0.5), 0.12), Circle((0.7, 0.5), 0.12)]
    operator = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=bodies,
        boundary=Dirichlet(_linear),
        faces={face: Dirichlet(_linear) for face in FACES2},
    )
    solution = operator.solve(lambda x, y: 0.0 * x)
    fluid = operator.fluid
    assert (
        np.max(np.abs(solution[fluid] - _linear(*operator.geometry.centroids[fluid].T)))
        < 1e-7
    )

    # Different kinds on disjoint bodies: the Neumann derivative is along the
    # body normal; a linear manufactured solution is matched to second order.
    def body_normal_derivative(x, y):
        return (x - 0.7) / 0.12 + 0.2 * (y - 0.5) / 0.12

    mixed = CutCellOperator(
        AMRHierarchy(base_shape=(12, 12)),
        body=bodies,
        boundary=[Dirichlet(_linear), Neumann(body_normal_derivative)],
        faces={face: Dirichlet(_linear) for face in FACES2},
    )
    mixed_solution = mixed.solve(lambda x, y: 0.0 * x)
    mixed_fluid = mixed.fluid
    assert (
        np.max(
            np.abs(
                mixed_solution[mixed_fluid]
                - _linear(*mixed.geometry.centroids[mixed_fluid].T)
            )
        )
        < 5e-3
    )
    assert np.max(np.abs(mixed.residual(mixed_solution, lambda x, y: 0.0 * x))) < 1e-11
    balance = mixed.energy_balance(mixed_solution, lambda x, y: 0.0 * x)
    assert (
        abs(balance["source"] + balance["boundary_flux"] - balance["reaction"]) < 1e-11
    )

    # Overlapping identical bodies: the last listed condition wins.
    last_dirichlet = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=[Circle((0.5, 0.5), 0.2), Circle((0.5, 0.5), 0.2)],
        boundary=[Neumann(0.0), Dirichlet(_linear)],
        faces={face: Dirichlet(_linear) for face in FACES2},
    )
    solution = last_dirichlet.solve(lambda x, y: 0.0 * x)
    fluid = last_dirichlet.fluid
    assert (
        np.max(
            np.abs(
                solution[fluid] - _linear(*last_dirichlet.geometry.centroids[fluid].T)
            )
        )
        < 1e-7
    )
    last_neumann = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=[Circle((0.5, 0.5), 0.2), Circle((0.5, 0.5), 0.2)],
        boundary=[Dirichlet(_linear), Neumann(0.0)],
        faces={face: Dirichlet(_linear) for face in FACES2},
    )
    solution = last_neumann.solve(lambda x, y: 0.0 * x)
    fluid = last_neumann.fluid
    assert (
        np.max(
            np.abs(solution[fluid] - _linear(*last_neumann.geometry.centroids[fluid].T))
        )
        > 0.05
    )
    assert np.max(np.abs(last_neumann.residual(solution, lambda x, y: 0.0 * x))) < 1e-11

    # A body spanning the domain disconnects the fluid into two components.
    bar = Rectangle((0.5, 0.5), (0.2, 1.0))
    disconnected = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=bar,
        boundary=Dirichlet(_linear),
        faces={face: Dirichlet(_linear) for face in FACES2},
    )
    solution = disconnected.solve(lambda x, y: 0.0 * x)
    fluid = disconnected.fluid
    assert (
        np.max(
            np.abs(solution[fluid] - _linear(*disconnected.geometry.centroids[fluid].T))
        )
        < 1e-12
    )
    assert np.max(np.abs(disconnected.residual(solution, lambda x, y: 0.0 * x))) < 1e-12


def _one_d_sliver(n: int, theta: float):
    xb = (n - 1 + theta) / n
    body = implicit_body(
        lambda points, xb=xb: xb - points[0], (0.0,), (1.0,), ndim=1, exact=True
    )
    return body, xb


def _two_d_sliver(n: int, theta: float):
    k = n // 2 - 1
    xb = (k + 1 - theta) / n
    body = Rectangle((xb / 2, 0.5), (xb, 1.0))
    return body, xb


def test_sliver_redistribution_and_condition_numbers() -> None:
    n = 32
    merged_solutions: dict[float, np.ndarray] = {}
    volumes: dict[float, np.ndarray] = {}
    for theta in (1e-6, 1e-9, 1e-12):
        body, _xb = _one_d_sliver(n, theta)
        mesh = AMRHierarchy(base_shape=(n,))
        geometry = CutCellGeometry(mesh, body)
        assert geometry.volume_fraction[-1] > 0.0  # a real sliver, not snapped
        assert np.sum(geometry.volume_fraction > 0.0) == n
        operator = CutCellOperator(
            mesh,
            body=body,
            boundary=Dirichlet(0.0),
            faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
            min_fraction=1e-3,
        )
        assert operator.num_groups == n - 1
        solution = operator.solve(lambda x: np.ones_like(x))
        assert (
            np.max(np.abs(operator.residual(solution, lambda x: np.ones_like(x))))
            < 1e-12
        )
        assert np.linalg.cond(operator.matrix.toarray()) < 1e4
        fluid = operator.fluid
        assert solution[fluid].size == n
        merged_solutions[theta] = solution[fluid].copy()
        volumes[theta] = geometry.fluid_volume[fluid]
    difference = merged_solutions[1e-9] - merged_solutions[1e-12]
    weighted = np.sqrt(np.sum(difference**2 * volumes[1e-12]) / np.sum(volumes[1e-12]))
    assert weighted < 1e-8

    # The merged solution equals the unmerged sliver reference for a 1e-6 cell.
    body, _xb = _one_d_sliver(n, 1e-6)
    merged = CutCellOperator(
        AMRHierarchy(base_shape=(n,)),
        body=body,
        boundary=Dirichlet(0.0),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        redistribution="merge",
    )
    unmerged = CutCellOperator(
        AMRHierarchy(base_shape=(n,)),
        body=body,
        boundary=Dirichlet(0.0),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        redistribution="none",
    )
    merged_solution = merged.solve(lambda x: np.ones_like(x))
    unmerged_solution = unmerged.solve(lambda x: np.ones_like(x))
    difference = merged_solution - unmerged_solution
    volume = merged.geometry.fluid_volume
    fluid = merged.fluid
    weighted = np.sqrt(
        np.sum(difference[fluid] ** 2 * volume[fluid]) / np.sum(volume[fluid])
    )
    assert weighted < 1e-6
    bulk = fluid & (merged.geometry.volume_fraction > 0.5)
    assert np.max(np.abs(difference[bulk])) < 1e-9
    assert np.linalg.cond(merged.matrix.toarray()) < 1e4
    assert np.linalg.cond(unmerged.matrix.toarray()) > 1e6

    # At 1e-12 the merge folds one more real fluid cell than the raw operator.
    body, _xb = _one_d_sliver(n, 1e-12)
    unmerged_12 = CutCellOperator(
        AMRHierarchy(base_shape=(n,)),
        body=body,
        boundary=Dirichlet(0.0),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        redistribution="none",
    )
    merged_12 = CutCellOperator(
        AMRHierarchy(base_shape=(n,)),
        body=body,
        boundary=Dirichlet(0.0),
        faces={"x_lower": Dirichlet(0.0), "x_upper": Dirichlet(0.0)},
        redistribution="merge",
    )
    assert unmerged_12.num_groups == n
    assert merged_12.num_groups == n - 1
    assert unmerged_12.geometry.volume_fraction[-1] > 0.0
    assert np.linalg.cond(merged_12.matrix.toarray()) < 1e4
    assert np.linalg.cond(unmerged_12.matrix.toarray()) > 1e4

    # A 2D sliver column: linear exactness, round-off residual and bounded
    # condition number after merging.
    for theta in (1e-6, 1e-9, 1e-12):
        body, _xb = _two_d_sliver(16, theta)
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(16, 16)),
            body=body,
            boundary=Dirichlet(_linear),
            faces={face: Dirichlet(_linear) for face in FACES2},
        )
        solution = operator.solve(lambda x, y: 0.0 * x)
        fluid = operator.fluid
        assert (
            np.max(
                np.abs(solution[fluid] - _linear(*operator.geometry.centroids[fluid].T))
            )
            < 1e-12
        )
        assert np.max(np.abs(operator.residual(solution, lambda x, y: 0.0 * x))) < 1e-11
        assert np.linalg.cond(operator.matrix.toarray()) < 1e3


def test_conservation_is_independent_and_perturbed_residual_is_known() -> None:
    # Zero flux on every boundary, constant reaction and source: integration
    # over the fluid must balance independently of the operator's own summary.
    body = Rectangle((0.5, 0.5), (0.3, 0.3))  # fluid area 1 - 0.09 = 0.91
    operator = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=body,
        boundary=Neumann(0.0),
        faces={face: Neumann(0.0) for face in FACES2},
        reaction=1.0,
        min_fraction=0.0,
    )
    fluid = operator.fluid
    volume = operator.geometry.fluid_volume[fluid]
    solution = operator.solve(lambda x, y: 1.0 + 0.0 * x)
    reaction_integral = float(np.sum(solution[fluid] * volume))
    source_integral = float(np.sum(volume))
    assert source_integral == pytest.approx(1.0 - 0.09, rel=1e-12)
    assert abs(reaction_integral - source_integral) < 1e-12
    assert np.max(np.abs(operator.constant)) == 0.0

    # A known perturbation has a known integrated nonzero residual: c*delta*V.
    delta = 0.25
    perturbed = solution.copy()
    perturbed[fluid] += delta
    groups = operator.group_values(perturbed)
    source_vector = volume  # f = 1 on each unmerged fluid cell
    integrated = operator.matrix @ groups - operator.constant - source_vector
    np.testing.assert_allclose(integrated, delta * volume, rtol=0.0, atol=1e-11)


def test_variable_coefficients_complex_reaction_and_updates() -> None:
    def diffusion(x, y):
        return 1.0 + 0.5 * np.sin(2.0 * x + y)

    def reaction(x, y):
        return 2.0 + x

    def source(x, y):
        ux = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y) + 0.3
        uy = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y) + 0.06
        laplacian = -(np.pi**2) * np.sin(np.pi * x) * np.sin(np.pi * y)
        ax = np.cos(2.0 * x + y)
        ay = 0.5 * np.cos(2.0 * x + y)
        return -(diffusion(x, y) * 2.0 * laplacian + ax * ux + ay * uy) + reaction(
            x, y
        ) * _smooth(x, y)

    previous = None
    for n in (16, 32):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(n, n)),
            body=Circle((0.5, 0.5), 0.25),
            boundary=Dirichlet(_smooth),
            faces={face: Dirichlet(_smooth) for face in FACES2},
            diffusion=diffusion,
            reaction=reaction,
        )
        solution = operator.solve(source)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - _smooth(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        maximum = float(error.max())
        if previous is not None:
            assert _repo_order(previous[0], l2, 2.0) > 1.8
            assert _repo_order(previous[1], maximum, 2.0) > 1.4
        previous = (l2, maximum)
        balance = operator.energy_balance(solution, source)
        assert abs(balance["residual"]) < 1e-11
        assert (
            abs(balance["source"] + balance["boundary_flux"] - balance["reaction"])
            < 1e-11
        )

    # Complex reaction falls back to a complex LU; negative and zero are allowed.
    for value in (0.0, -1.0, 1j, -2.0 + 0.5j):
        operator = CutCellOperator(
            AMRHierarchy(base_shape=(4, 4)),
            body=Circle((0.5, 0.5), 0.25),
            boundary=Dirichlet(_linear),
            faces={face: Dirichlet(_linear) for face in FACES2},
            reaction=value,
        )
        solution = operator.solve(lambda x, y, value=value: value * _linear(x, y))
        fluid = operator.fluid
        assert (
            np.max(
                np.abs(solution[fluid] - _linear(*operator.geometry.centroids[fluid].T))
            )
            < 1e-7
        )
        if isinstance(value, complex) and np.imag(value) != 0.0:
            assert np.iscomplexobj(solution)

    # Reusing an operator with set_reaction/set_diffusion/set_conditions.
    mesh = AMRHierarchy(base_shape=(8, 8))
    reused = CutCellOperator(
        mesh,
        body=Circle((0.5, 0.5), 0.25),
        boundary=Dirichlet(0.0),
        faces={face: Dirichlet(0.0) for face in FACES2},
        reaction=1.0,
    )
    reused.set_reaction(2.0)
    fresh = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=Circle((0.5, 0.5), 0.25),
        boundary=Dirichlet(0.0),
        faces={face: Dirichlet(0.0) for face in FACES2},
        reaction=2.0,
    )
    source_value = _constant(1.0)
    np.testing.assert_allclose(
        reused.solve(source_value), fresh.solve(source_value), atol=1e-12
    )
    reused.set_diffusion(2.0)
    fresh = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=Circle((0.5, 0.5), 0.25),
        boundary=Dirichlet(0.0),
        faces={face: Dirichlet(0.0) for face in FACES2},
        diffusion=2.0,
        reaction=2.0,
    )
    np.testing.assert_allclose(
        reused.solve(source_value), fresh.solve(source_value), atol=1e-12
    )
    reused.set_conditions(boundary=Dirichlet(1.0))
    fresh = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=Circle((0.5, 0.5), 0.25),
        boundary=Dirichlet(1.0),
        faces={face: Dirichlet(0.0) for face in FACES2},
        diffusion=2.0,
        reaction=2.0,
    )
    np.testing.assert_allclose(
        reused.solve(source_value), fresh.solve(source_value), atol=1e-12
    )


def test_coarse_fine_cut_edge_conservation_and_symmetric_mode() -> None:
    def refined(n):
        mesh = AMRHierarchy(base_shape=(n, n))
        mesh.add_patch(level=1, box=((n // 2, n), (n // 2, n)))
        return mesh

    matrices = {}
    for coarse_fine in ("conservative", "symmetric"):
        operator = CutCellOperator(
            refined(8),
            body=Circle((0.5, 0.5), 0.25),
            boundary=Dirichlet(_linear),
            faces={face: Dirichlet(_linear) for face in FACES2},
            coarse_fine=coarse_fine,
        )
        solution = operator.solve(lambda x, y: 0.0 * x)
        fluid = operator.fluid
        linear_error = np.max(
            np.abs(solution[fluid] - _linear(*operator.geometry.centroids[fluid].T))
        )
        if coarse_fine == "conservative":
            assert linear_error < 1e-7
        else:
            assert np.all(np.isfinite(solution))
        assert np.max(np.abs(operator.residual(solution, lambda x, y: 0.0 * x))) < 1e-12
        balance = operator.energy_balance(solution, lambda x, y: 0.0 * x)
        assert (
            abs(balance["source"] + balance["boundary_flux"] - balance["reaction"])
            < 1e-11
        )
        matrices[coarse_fine] = operator.matrix.toarray()
    asymmetry = matrices["conservative"] - matrices["conservative"].T
    assert np.max(np.abs(asymmetry)) > 1e-3
    np.testing.assert_allclose(
        matrices["symmetric"], matrices["symmetric"].T, atol=1e-12
    )
    assert np.max(np.abs(matrices["conservative"] - matrices["symmetric"])) > 1e-3


def test_aligned_coincident_faces_corner_touch_and_precedence() -> None:
    # A body whose faces coincide with grid faces: all {0,1} cells.
    aligned = CutCellGeometry(
        AMRHierarchy(base_shape=(4, 4)), Rectangle((0.5, 0.5), (0.5, 0.5))
    )
    assert np.all(np.isin(aligned.volume_fraction, (0.0, 1.0)))
    assert np.all(np.isin(aligned.faces(0)["aperture"], (0.0, 1.0)))
    operator = CutCellOperator(
        AMRHierarchy(base_shape=(4, 4)),
        geometry=aligned,
        boundary=Dirichlet(_linear),
        faces={face: Dirichlet(_linear) for face in FACES2},
    )
    solution = operator.solve(lambda x, y: 0.0 * x)
    fluid = operator.fluid
    assert (
        np.max(np.abs(solution[fluid] - _linear(*operator.geometry.centroids[fluid].T)))
        < 1e-12
    )

    # Body touching the lower-left corner; domain Neumann and body Neumann
    # conditions apply on their own surfaces without overriding one another.
    def diagonal(x, y):
        return x + y + 0.3

    corner = Rectangle((0.2, 0.2), (0.4, 0.4))  # spans [0, 0.4]^2
    operator = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=corner,
        boundary=Neumann(1.0),
        faces={
            "x_lower": Neumann(-1.0),
            "y_lower": Neumann(-1.0),
            "x_upper": Dirichlet(diagonal),
            "y_upper": Dirichlet(diagonal),
        },
    )
    solution = operator.solve(lambda x, y: 0.0 * x)
    fluid = operator.fluid
    assert (
        np.max(
            np.abs(solution[fluid] - diagonal(*operator.geometry.centroids[fluid].T))
        )
        < 1e-12
    )
    assert np.max(np.abs(operator.residual(solution, lambda x, y: 0.0 * x))) < 1e-12
    balance = operator.energy_balance(solution, lambda x, y: 0.0 * x)
    assert abs(balance["source"] + balance["boundary_flux"]) < 1e-11


def test_tiny_3d_body_periodic_seam_and_clear_refusals() -> None:
    # A tiny body wholly inside one 3D cell still contributes an interface and
    # leaves a nonsingular matrix with a round-off residual.
    tiny = CutCellOperator(
        AMRHierarchy(base_shape=(4, 4, 4)),
        body=Sphere((0.4375, 0.4375, 0.4375), 0.05),
        boundary=Dirichlet(0.0),
        faces={face: Dirichlet(1.0) for face in FACES3},
        reaction=0.5,
    )
    solution = tiny.solve(lambda x, y, z: 1.0 + 0.0 * x)
    assert tiny.geometry.interface_area.sum() > 0.0
    assert tiny.geometry.interface_sample_weight.size > 0
    assert (
        np.max(np.abs(tiny.residual(solution, lambda x, y, z: 1.0 + 0.0 * x))) < 1e-12
    )
    assert np.isfinite(np.linalg.cond(tiny.matrix.toarray()))
    assert np.linalg.cond(tiny.matrix.toarray()) < 1e5

    # Periodic body crossing the seam: the repeated body is measured and solved,
    # conserving source = reaction + boundary flux.
    periodic = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8), periodic=(True, True)),
        body=Circle((0.0, 0.5), 0.2),
        boundary=Dirichlet(0.0),
        reaction=1.0,
    )
    assert periodic.geometry.total_body_volume == pytest.approx(
        np.pi * 0.2**2, rel=2e-3
    )
    source_value = _constant(1.0)
    solution = periodic.solve(source_value)
    assert np.max(np.abs(periodic.residual(solution, source_value))) < 1e-12
    balance = periodic.energy_balance(solution, source_value)
    assert (
        abs(balance["source"] + balance["boundary_flux"] - balance["reaction"]) < 1e-12
    )

    # Empty fluid / body filling the domain.
    with pytest.raises(ValueError, match="no fluid cells"):
        CutCellOperator(
            AMRHierarchy(base_shape=(4, 4)),
            body=Rectangle((0.5, 0.5), (2.0, 2.0)),
        )

    # Disconnected fluid pieces in one cut cell are refused clearly.
    with pytest.raises(NotImplementedError, match="disconnected fluid"):
        CutCellOperator(
            AMRHierarchy(base_shape=(8, 8)),
            body=Rectangle((0.4375, 0.5), (0.08, 1.0)),
            boundary=Dirichlet(_linear),
            faces={face: Dirichlet(_linear) for face in FACES2},
        )

    # Mapped hierarchies take cut cells.
    mapped = AMRHierarchy(
        base_shape=(4, 8),
        bounds=((0.5, 1.0), (0.0, 2.0 * np.pi)),
        periodic=(False, True),
        map=AnnulusMap(2),
    )
    mapped_operator = CutCellOperator(
        mapped, body=Circle((0.75, 0.0), 0.2), boundary=Dirichlet(0.0)
    )
    assert mapped_operator.geometry.total_body_volume > 0.0


def test_one_cell_non_cut_comparison_and_potential_field() -> None:
    # One cell with a tiny cut body inside it.
    operator = CutCellOperator(
        AMRHierarchy(base_shape=(1, 1)),
        body=Circle((0.5, 0.5), 0.1),
        boundary=Dirichlet(1.0),
        faces={face: Dirichlet(1.0) for face in FACES2},
        reaction=1.0,
    )
    solution = operator.solve(lambda x, y: 0.0 * x + 2.0)
    assert operator.fluid.sum() == 1
    assert (
        np.max(np.abs(operator.residual(solution, lambda x, y: 0.0 * x + 2.0))) < 1e-12
    )

    # Away from the body, CutCellOperator matches CellOperator exactly.
    mesh = AMRHierarchy(base_shape=(8, 8))
    source = _constant(1.0)
    cut = CutCellOperator(
        mesh,
        body=Circle((-1.0, -1.0), 0.1),
        boundary=Dirichlet(0.0),
        faces={face: Dirichlet(0.0) for face in FACES2},
        reaction=1.0,
        factorize=False,
    )
    reference = CellOperator(
        mesh,
        faces={face: Dirichlet(0.0) for face in FACES2},
        reaction=1.0,
    )
    np.testing.assert_allclose(
        cut.matrix.toarray(), reference.matrix.toarray(), atol=1e-13
    )
    solution = cut.solve(source)
    np.testing.assert_allclose(solution, reference.solve(source), atol=1e-13)
    cut.solve(source, potential="u")
    assert "u" in mesh.field_names
    np.testing.assert_allclose(cut.cells.from_patches("u"), solution, atol=1e-13)

    # Reusing a supplied CutCellGeometry matches constructing from the body.
    geometry = CutCellGeometry(
        AMRHierarchy(base_shape=(8, 8)), Circle((0.5, 0.5), 0.25)
    )
    supplied = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        geometry=geometry,
        boundary=Dirichlet(_linear),
    )
    built = CutCellOperator(
        AMRHierarchy(base_shape=(8, 8)),
        body=Circle((0.5, 0.5), 0.25),
        boundary=Dirichlet(_linear),
    )
    np.testing.assert_allclose(
        supplied.solve(lambda x, y: 0.0 * x),
        built.solve(lambda x, y: 0.0 * x),
        atol=1e-12,
    )


def test_least_squares_gradient_matches_linear_field_and_pseudoinverse_path() -> None:
    def linear(x, y):
        return 1.0 + 2.0 * x - 3.0 * y

    n = 12
    operator = CutCellOperator(
        AMRHierarchy(base_shape=(n, n)),
        body=Circle((0.5, 0.5), 0.25),
        boundary=Dirichlet(linear),
        faces={face: Dirichlet(linear) for face in FACES2},
    )
    values = linear(operator.group_centroids[:, 0], operator.group_centroids[:, 1])
    gradient = np.stack(
        [
            operator._G_components[comp] @ values + operator._gconst[:, comp]
            for comp in range(2)
        ],
        axis=1,
    )
    assert np.max(np.abs(gradient - np.array([2.0, -3.0]))) < 1.0e-11

    # A periodic column has only collinear neighbours: the least-squares normal
    # matrices are singular and take the expanded/pseudo-inverse path.
    mesh = AMRHierarchy(base_shape=(1, 3), periodic=(True, True))
    geometry = CutCellGeometry(mesh, Circle((0.5, 1.0 / 6.0), 0.1))
    slender = CutCellOperator(
        mesh,
        geometry=geometry,
        boundary=Dirichlet(0.0),
        reaction=1.0,
        check_connected=False,
    )

    def constant(x, y):
        return 1.0 + 0.0 * x

    solution = slender.solve(constant)
    assert np.all(np.isfinite(solution))
    assert np.max(np.abs(slender.residual(solution, constant))) < 1.0e-12


def test_cylindrical_cut_cells_measures_and_manufactured_solve() -> None:
    n = 32
    mesh = AMRHierarchy(
        base_shape=(n, n),
        geometry="cylindrical",
        bounds=((0.0, 1.0), (0.0, 1.0)),
    )
    centre, radius = 0.5, 0.25
    geometry = CutCellGeometry(mesh, Circle((centre, centre), radius))
    # Ring volume of a torus tube: 2 pi r0 * pi a^2; ring interface: 2 pi r0 * 2 pi a.
    assert geometry.total_body_volume == pytest.approx(
        2.0 * np.pi**2 * centre * radius**2, rel=2e-4
    )
    assert geometry.interface_area.sum() == pytest.approx(
        4.0 * np.pi**2 * centre * radius, rel=2e-4
    )
    assert geometry.total_fluid_volume + geometry.total_body_volume == pytest.approx(
        2.0 * np.pi * 0.5, rel=1e-12
    )

    # A circle centred on the axis revolves to a sphere.
    axis_mesh = AMRHierarchy(
        base_shape=(n, n),
        geometry="cylindrical",
        bounds=((0.0, 1.0), (0.0, 2.0)),
    )
    sphere = CutCellGeometry(axis_mesh, Circle((0.0, 1.0), 0.4))
    assert sphere.total_body_volume == pytest.approx(
        4.0 / 3.0 * np.pi * 0.4**3, rel=2e-3
    )
    assert sphere.interface_area.sum() == pytest.approx(4.0 * np.pi * 0.4**2, rel=2e-3)
    assert sphere.total_fluid_volume + sphere.total_body_volume == pytest.approx(
        2.0 * np.pi * 0.5 * 2.0, rel=1e-12
    )

    def exact(r, z):
        return r * r + 0.5 * z

    def source(r, z):
        return -4.0 + 0.0 * r + 0.0 * z

    previous = None
    for count in (16, 32, 64):
        mesh = AMRHierarchy(
            base_shape=(count, count),
            geometry="cylindrical",
            bounds=((0.0, 1.0), (0.0, 1.0)),
        )
        operator = CutCellOperator(
            mesh,
            body=Circle((0.5, 0.5), 0.25),
            boundary=Dirichlet(exact),
            faces={face: Dirichlet(exact) for face in FACES2},
        )
        solution = operator.solve(source)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - exact(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        assert np.all(np.isfinite(solution))
        balance = operator.energy_balance(solution, source)
        assert (
            abs(balance["source"] + balance["boundary_flux"] - balance["reaction"])
            < 1.0e-10
        )
        if previous is not None:
            assert _repo_order(previous, l2, 2.0) > 1.5
        previous = l2

    cell_operator = CellOperator(
        mesh,
        cut_cells=CutCellGeometry(mesh, Circle((0.5, 0.5), 0.25)),
        cut_boundary=Dirichlet(exact),
        faces={face: Dirichlet(exact) for face in FACES2},
    )
    cell_solution = cell_operator.solve(source)
    assert np.all(np.isfinite(cell_solution))
    cell_balance = cell_operator.cut_cell.energy_balance(cell_solution, source)
    assert (
        abs(
            cell_balance["source"]
            + cell_balance["boundary_flux"]
            - cell_balance["reaction"]
        )
        < 1.0e-8
    )


def test_mapped_cut_cells_manufactured_solves_and_wrapper() -> None:
    def exact(x, y):
        return x * x + y * y

    def source(x, y):
        return -4.0 + 0.0 * x

    # Annular map: Dirichlet body and domain faces (the outer and inner
    # boundaries carry different physical normals) converge at second order.
    previous = None
    for n in (16, 32):
        mesh = AMRHierarchy(
            base_shape=(n, 2 * n),
            bounds=((0.5, 1.0), (0.0, 2.0 * np.pi)),
            periodic=(False, True),
            map=AnnulusMap(2),
        )
        operator = CutCellOperator(
            mesh,
            body=Circle((0.75, 0.0), 0.2),
            boundary=Dirichlet(exact),
            faces={
                "x_lower": Dirichlet(exact),
                "x_upper": Dirichlet(exact),
            },
        )
        solution = operator.solve(source)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - exact(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        if previous is not None:
            assert _repo_order(previous, l2, 2.0) > 1.5
        previous = l2
        balance = operator.energy_balance(solution, source)
        assert (
            abs(balance["source"] + balance["boundary_flux"] - balance["reaction"])
            < 1e-10
        )

    # Mixed Neumann faces on the mapped annulus: outward derivatives of r^2
    # are -1 at r=0.5 and 2 at r=1.
    previous = None
    for n in (16, 32):
        mesh = AMRHierarchy(
            base_shape=(n, 2 * n),
            bounds=((0.5, 1.0), (0.0, 2.0 * np.pi)),
            periodic=(False, True),
            map=AnnulusMap(2),
        )
        operator = CutCellOperator(
            mesh,
            body=Circle((0.75, 0.0), 0.2),
            boundary=Dirichlet(exact),
            faces={
                "x_lower": Neumann(lambda x, y: -1.0 + 0.0 * x),
                "x_upper": Neumann(lambda x, y: 2.0 + 0.0 * x),
            },
        )
        solution = operator.solve(source)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - exact(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        if previous is not None:
            assert _repo_order(previous, l2, 2.0) > 1.2
        previous = l2
        balance = operator.energy_balance(solution, source)
        assert (
            abs(balance["source"] + balance["boundary_flux"] - balance["reaction"])
            < 1e-10
        )

    # The CellOperator cut-cell wrapper takes the mapped hierarchy too.
    wrapped = CellOperator(
        mesh,
        cut_cells=CutCellGeometry(mesh, Circle((0.75, 0.0), 0.2)),
        cut_boundary=Dirichlet(exact),
        faces={
            "x_lower": Neumann(lambda x, y: -1.0 + 0.0 * x),
            "x_upper": Neumann(lambda x, y: 2.0 + 0.0 * x),
        },
    )
    wrapped_solution = wrapped.solve(source)
    assert np.max(np.abs(wrapped_solution - solution)) < 1e-12
    assert wrapped.gradient(wrapped_solution).shape == (wrapped.cells.num_cells, 2)
    wrapped_balance = wrapped.cut_cell.energy_balance(wrapped_solution, source)
    assert (
        abs(
            wrapped_balance["source"]
            + wrapped_balance["boundary_flux"]
            - wrapped_balance["reaction"]
        )
        < 1e-10
    )

    # Non-orthogonal Colella map: full body cells carry no fluid fraction and
    # the face law uses the physical cofactor normal.
    previous = None
    for n in (16, 32):
        mesh = AMRHierarchy(
            base_shape=(n, n),
            bounds=((0.0, 1.0), (0.0, 1.0)),
            map=ColellaMap(2, amplitude=0.05),
        )
        geometry = CutCellGeometry(mesh, Circle((0.52, 0.48), 0.2))
        assert np.any(geometry.body_cells)
        assert np.all(geometry.volume_fraction[geometry.body_cells] == 0.0)
        operator = CutCellOperator(
            mesh,
            geometry=geometry,
            boundary=Dirichlet(exact),
            faces={face: Dirichlet(exact) for face in FACES2},
        )
        solution = operator.solve(source)
        fluid = operator.fluid
        error = np.abs(solution[fluid] - exact(*operator.geometry.centroids[fluid].T))
        l2 = _volume_l2(error, operator.geometry.fluid_volume[fluid])
        if previous is not None:
            assert _repo_order(previous, l2, 2.0) > 1.5
        previous = l2
        balance = operator.energy_balance(solution, source)
        assert (
            abs(balance["source"] + balance["boundary_flux"] - balance["reaction"])
            < 1e-10
        )

    # 3D extruded annulus: an embedded sphere with a linear-z exact solution.
    def exact3(x, y, z):
        return x * x + y * y + z

    def source3(x, y, z):
        return -4.0 + 0.0 * x + 0.0 * y + 0.0 * z

    spatial = AMRHierarchy(
        base_shape=(8, 16, 8),
        bounds=((0.5, 1.0), (0.0, 2.0 * np.pi), (0.0, 1.0)),
        periodic=(False, True, False),
        map=AnnulusMap(3),
    )
    operator = CutCellOperator(
        spatial,
        body=Sphere((0.75, 0.0, 0.5), 0.15),
        boundary=Dirichlet(exact3),
        faces={
            "x_lower": Dirichlet(exact3),
            "x_upper": Dirichlet(exact3),
            "z_lower": Dirichlet(exact3),
            "z_upper": Dirichlet(exact3),
        },
    )
    solution = operator.solve(source3)
    fluid = operator.fluid
    error = np.abs(solution[fluid] - exact3(*operator.geometry.centroids[fluid].T))
    assert float(np.max(error)) < 1e-2
    balance = operator.energy_balance(solution, source3)
    assert (
        abs(balance["source"] + balance["boundary_flux"] - balance["reaction"]) < 1e-10
    )
