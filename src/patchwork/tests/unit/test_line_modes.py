"""`LineModes`: a uniform box with coefficients that vary along one axis, by Fourier modes."""

import numpy as np
import pytest

import patchwork as pw

EPS = 1.0e-12


def box(shape, line=0, lengths=(0.7, 1.3, 0.4)):
    ndim = len(shape)
    return pw.AMRHierarchy(
        shape,
        tuple((0.0, length) for length in lengths[:ndim]),
        periodic=tuple(axis != line for axis in range(ndim)),
    )


def along(edges, line):
    """A coefficient of every edge that depends on the place along the line and the direction."""
    middle = edges.nodes.coordinates[edges.ends[:, 0], line].copy()
    own = edges.direction == line
    middle[own] += 0.5 * edges.length[own]
    return (1.0 + 0.5 * edges.direction) * np.exp(3.0 * middle)


def assembled(nodes, edges, coefficient, reaction, right):
    """The solution of `NodalPoisson` (an LU) with its matrix."""
    system = pw.NodalPoisson(
        nodes.hierarchy,
        nodes=nodes,
        edges=edges,
        edge_coefficient=coefficient,
        reaction=reaction,
        backend="lu",
    )
    return system, system.solver.solve(right)


@pytest.mark.parametrize(
    ("shape", "line"),
    [
        ((7, 6), 0),
        ((6, 9), 0),
        ((8, 5), 1),
        ((5, 6, 4), 0),
        ((4, 5, 7), 0),
        ((6, 5, 4), 1),
        ((4, 6, 5), 2),
        ((2, 5, 4), 0),  # one unknown along the line
        ((5, 2, 1), 0),  # both neighbours are one node, or the node itself
        ((5, 1), 0),
    ],
)
def test_operator_and_solve_are_those_of_the_assembled_matrix(shape, line):
    """The matrices of the modes, applied and inverted, against `NodalPoisson`."""
    nodes = pw.CompositeNodes(box(shape, line))
    edges = pw.CompositeEdges(nodes)
    modes = pw.LineModes(nodes, edges, line=line)
    c = along(edges, line)
    reaction = 5.0 + 40.0 * nodes.coordinates[:, line] ** 2
    right = np.random.default_rng(3).standard_normal(modes.unknowns.size)
    system, expected = assembled(nodes, edges, c, reaction, right)
    np.testing.assert_array_equal(modes.unknowns, system.free)
    matrices = modes.stiffness(c) + modes.diagonal(reaction * nodes.volumes)
    product = system.matrix @ right
    np.testing.assert_allclose(
        modes.apply(matrices, right), product, rtol=0, atol=EPS * np.abs(product).max()
    )
    np.testing.assert_allclose(
        modes.apply(np.linalg.inv(matrices), right),
        expected,
        rtol=0,
        atol=100 * EPS * np.abs(expected).max(),
    )


def test_manufactured_solution_with_a_varying_coefficient():
    """Second order for ``-div(c grad phi) = f`` with ``c = exp(x)``."""
    errors = []
    for n in (8, 16, 32):
        nodes = pw.CompositeNodes(box((n, n), lengths=(1.0, 1.0)))
        edges = pw.CompositeEdges(nodes)
        modes = pw.LineModes(nodes, edges)
        x, y = nodes.coordinates[modes.unknowns].T
        k = 2.0 * np.pi
        exact = np.sin(np.pi * x) * np.cos(k * y)
        source = np.exp(x) * (
            (np.pi**2 + k**2) * exact - np.pi * np.cos(np.pi * x) * np.cos(k * y)
        )
        start = nodes.coordinates[edges.ends[:, 0], 0]
        c = np.exp(start + np.where(edges.direction == 0, 0.5 * edges.length, 0.0))
        solution = modes.apply(
            np.linalg.inv(modes.stiffness(c)), source * nodes.volumes[modes.unknowns]
        )
        errors.append(np.abs(solution - exact).max())
    rates = np.log2(np.divide(errors[:-1], errors[1:]))
    assert rates == pytest.approx([2.0, 2.0], abs=0.1)


def test_coefficients_are_averaged_over_the_periodic_axes():
    """A coefficient with a wave along y has the matrices of its mean."""
    nodes = pw.CompositeNodes(box((6, 8, 4)))
    edges = pw.CompositeEdges(nodes)
    modes = pw.LineModes(nodes, edges)
    c = along(edges, 0)
    y = nodes.coordinates[edges.ends[:, 0], 1]
    waved = c * (1.0 + 0.9 * np.cos(2.0 * np.pi * y / 1.3))
    np.testing.assert_allclose(modes.stiffness(waved), modes.stiffness(c), atol=1e-12)
    s = np.exp(nodes.coordinates[:, 0])
    y = nodes.coordinates[:, 1]
    np.testing.assert_allclose(
        modes.diagonal(s * (1.0 + 0.9 * np.sin(2.0 * np.pi * y / 1.3))),
        modes.diagonal(s),
        atol=1e-12,
    )


def test_a_layer_without_a_coefficient():
    """A zero in one layer of edges leaves the operator regular: the others hold the nodes."""
    nodes = pw.CompositeNodes(box((5, 4)))
    edges = pw.CompositeEdges(nodes)
    modes = pw.LineModes(nodes, edges)
    c = np.where((edges.direction == 0) & (edges.lattice[:, 0] == 2), 0.0, 1.0)
    inverse = np.linalg.inv(modes.stiffness(c))
    right = np.arange(modes.unknowns.size, dtype=float)
    _, expected = assembled(nodes, edges, c, 0.0, right)
    np.testing.assert_allclose(modes.apply(inverse, right), expected, rtol=1e-11)


def test_other_meshes_are_refused():
    """What is not one uniform box between two walls says why."""
    ones = ((0.0, 1.0),) * 2
    line = pw.AMRHierarchy((4,), ((0.0, 1.0),), periodic=(False,))
    walls = pw.AMRHierarchy((4, 4), ones, periodic=(False, False))
    closed = pw.AMRHierarchy((4, 4), ones, periodic=(True, True))
    patched = pw.AMRHierarchy((8, 8), ones, periodic=(False, True))
    patched.add_patch(1, ((4, 8), (4, 8)))
    for hierarchy, message in (
        (line, "2D or 3D"),
        (walls, "must be periodic"),
        (closed, "must not be periodic"),
        (patched, "no patches"),
        (box((1, 4)), "two cells"),
    ):
        with pytest.raises(ValueError, match=message):
            pw.LineModes(pw.CompositeNodes(hierarchy))
    nodes = pw.CompositeNodes(box((4, 4)))
    with pytest.raises(ValueError, match="an axis from 0 to 1"):
        pw.LineModes(nodes, line=2)
    modes = pw.LineModes(nodes)
    with pytest.raises(ValueError, match="unknowns"):
        modes.apply(modes.stiffness(), np.zeros(3))
    with pytest.raises(TypeError, match="real"):
        modes.apply(modes.stiffness(), np.zeros(modes.unknowns.size, dtype=complex))
