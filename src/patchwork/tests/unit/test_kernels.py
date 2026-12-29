"""The compiled kernels against their NumPy versions, and the node maps CompositeNodes keeps."""

from __future__ import annotations

import contextlib
import functools
import importlib
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import cunumpy as xp
import numpy as np
import pytest
from cunumpy import kernel_testing
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.kernels.locate_points import kernel as locate_points
from patchwork.spaces.nodes import CompositeNodes, _deposit_kernel

if TYPE_CHECKING:
    from collections.abc import Callable

ELL = [((0, 8), (0, 16)), ((8, 16), (8, 16))]


def _pyccel_available() -> bool:
    try:
        with xp.kernels.use_host_kernel_implementation("pyccel"):
            AMRHierarchy(base_shape=(4, 4)).locate([0.5], [0.5])
    except Exception:  # noqa: BLE001 -- no Pyccel, or no compiler
        return False
    return True


IMPLEMENTATIONS = [
    "numpy",
    pytest.param(
        "pyccel",
        marks=pytest.mark.skipif(not _pyccel_available(), reason="needs Pyccel"),
    ),
    pytest.param(
        "cpp",
        marks=pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++"),
    ),
]


def _meshes() -> dict[str, AMRHierarchy]:
    nested = AMRHierarchy(base_shape=(16, 12), bounds=((0.0, 2.0), (-1.0, 0.5)))
    nested.add_patch(level=1, box=((4, 20), (2, 18)))
    nested.add_patch(level=1, box=((20, 28), (6, 14)))  # touches the one before
    nested.add_patch(level=2, box=((12, 40), (8, 28)))  # over both
    periodic = AMRHierarchy(base_shape=(16, 12), periodic=(True, True))
    periodic.add_patch(level=1, box=((4, 14), (0, 24)))  # the whole periodic axis
    periodic.add_patch(level=1, box=((26, 32), (18, 24)))  # at the periodic faces
    periodic.add_patch(level=2, box=((52, 64), (36, 48)))
    ell = AMRHierarchy(base_shape=(16, 16), base_boxes=ELL, refinement_ratio=4)
    ell.add_patch(level=1, box=((24, 40), (40, 56)))  # over both base boxes
    line = AMRHierarchy(base_shape=(20,), bounds=((1.0, 3.0),), periodic=(True,))
    line.add_patch(level=1, box=((0, 12),))
    line.add_patch(level=2, box=((4, 16),))
    bounded = AMRHierarchy(base_shape=(12,), bounds=((-1.0, 0.5),))
    bounded.add_patch(level=1, box=((0, 12),))  # at the lower face
    bounded.add_patch(level=2, box=((8, 20),))
    box = AMRHierarchy(
        base_shape=(6, 6, 4),
        base_boxes=[((0, 3), (0, 6), (0, 4)), ((3, 6), (3, 6), (0, 4))],
        bounds=((0.0, 1.5), (-1.0, 0.5), (0.0, 1.0)),
    )
    box.add_patch(level=1, box=((2, 8), (6, 12), (2, 6)))  # over both base boxes
    box_periodic = AMRHierarchy(base_shape=(4, 6, 4), periodic=(True, False, True))
    box_periodic.add_patch(level=1, box=((0, 8), (2, 8), (4, 8)))  # the periodic axis
    box_periodic.add_patch(level=2, box=((8, 12), (8, 16), (12, 16)))
    return {
        "nested": nested,
        "periodic": periodic,
        "ell": ell,
        "line": line,
        "bounded line": bounded,
        "box": box,
        "periodic box": box_periodic,
    }


def _points(mesh: AMRHierarchy) -> list[np.ndarray]:
    """Random points, some outside, on the finest lattice's lines, faces and NaN."""
    rng = np.random.default_rng(5)
    finest = mesh.level_shape(mesh.max_level)
    coordinates = []
    for axis, (low, high) in enumerate(mesh.bounds):
        length = high - low
        random = low + length * (1.6 * rng.random(600) - 0.3)
        lines = low + length * rng.integers(0, finest[axis] + 1, 200) / finest[axis]
        faces = np.array([low, high, low - length, high + length, np.nan, high])
        coordinates.append(np.concatenate([random, lines, faces]))
    if mesh.ndim >= 2:  # the lines along one axis only, the other one random
        coordinates[1][600:700] = coordinates[1][:100]
    if mesh.ndim == 3:  # on lines along two axes, on planes along one
        coordinates[2][650:750] = coordinates[2][50:150]
    return coordinates


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line"])
def test_the_compiled_locate_gives_what_the_numpy_one_gives(name: str) -> None:
    if not _pyccel_available():
        pytest.skip("needs Pyccel")
    mesh = _meshes()[name]
    points = _points(mesh)

    results = {}
    for implementation in ("numpy", "pyccel"):
        with xp.kernels.use_host_kernel_implementation(implementation):
            results[implementation] = mesh._cells(points)

    (found, cell, wrapped), (found_c, cell_c, wrapped_c) = results.values()
    assert np.array_equal(found, found_c)
    assert all(np.array_equal(a, b) for a, b in zip(cell, cell_c, strict=True))
    for a, b in zip(wrapped, wrapped_c, strict=True):
        assert np.allclose(a, b, rtol=0.0, atol=1e-14, equal_nan=True)
    assert (found >= 0).any() and (found < 0).any()


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line"])
def test_located_cells_are_the_leaf_cells_of_the_composite_mesh(
    name: str, implementation: str
) -> None:
    """The cell locate gives is the leaf cell that CompositeNodes puts the point in."""
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    points = _points(mesh)
    with xp.kernels.use_host_kernel_implementation(implementation):
        found, cell, wrapped = mesh._cells(points)

    inside = found >= 0
    patches = mesh.patches
    ratio = mesh.refinement_ratio
    span = np.array([ratio ** (mesh.max_level - patches[n].level) for n in found])
    finest = mesh.level_shape(mesh.max_level)
    fine = tuple(  # the point's cell on the finest lattice
        np.minimum(((w[inside] - low) / h).astype(np.int64), n - 1)
        for w, (low, _), h, n in zip(
            wrapped, mesh.bounds, mesh.spacing(mesh.max_level), finest, strict=True
        )
    )
    leaf = nodes._leaf_cells()[fine]
    assert np.all(leaf >= 0)
    assert np.array_equal(nodes.cell_span[leaf], span[inside])
    for axis in range(mesh.ndim):
        assert np.array_equal(
            nodes.cell_lower[leaf, axis], cell[axis][inside] * span[inside]
        )
        low, high = mesh.bounds[axis]
        assert np.all((wrapped[axis][inside] >= low) & (wrapped[axis][inside] <= high))
    for number in np.unique(found[inside]):
        box = patches[number].box
        for axis, (lo, hi) in enumerate(box):
            chosen = cell[axis][found == number]
            assert np.all((chosen >= lo) & (chosen < hi))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_locate_takes_no_points(implementation: str) -> None:
    mesh = _meshes()["nested"]
    with xp.kernels.use_host_kernel_implementation(implementation):
        assert mesh.locate(np.zeros(0), np.zeros(0)).shape == (0,)


def test_locate_uses_the_compiled_kernel_when_pyccel_is_installed() -> None:
    if not _pyccel_available():
        pytest.skip("needs Pyccel")
    _meshes()["nested"].locate([0.5], [0.0])
    assert locate_points.selected() in ("cpp", "pyccel")


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line"])
def test_the_cpp_locate_is_the_pyccel_one(name: str) -> None:
    """The C++ version of locate_points: the patches, cells and wrapped points bit for bit."""
    host = locate_points.host_kernel.kernel
    for implementation in ("cpp", "pyccel"):
        if not host.available(implementation):
            pytest.skip(
                f"no {implementation} version: {host.errors.get(implementation)}"
            )
    mesh = _meshes()[name]
    rng = np.random.default_rng(7)
    points = np.zeros((3, 2000))
    for axis, (lower, upper) in enumerate(mesh.bounds):
        # inside, outside on both sides (wrapped on a periodic axis) and on the faces
        length = upper - lower
        points[axis] = rng.uniform(lower - 1.5 * length, upper + 1.5 * length, 2000)
        points[axis, :100] = rng.uniform(lower, upper, 100)
        points[axis, 100:110] = upper
        points[axis, 110:120] = lower
    points[:, 120:130] = np.nan
    results = {}
    for implementation in ("cpp", "pyccel"):
        outputs = (
            np.empty(2000, dtype=np.int64),
            np.empty((3, 2000), dtype=np.int64),
            np.empty((3, 2000)),
        )
        host.get(implementation)(points.copy(), *mesh._locator(), *outputs)
        results[implementation] = outputs
    assert (results["cpp"][0] >= 0).any() and (results["cpp"][0] < 0).any()
    for cpp_version, pyccel_version in zip(
        results["cpp"], results["pyccel"], strict=True
    ):
        assert np.array_equal(cpp_version, pyccel_version, equal_nan=True)


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line"])
def test_from_patches_reads_the_finest_and_the_upper_seam_copy(name: str) -> None:
    """Different values in every copy of a node: the one read is the old rule's."""
    mesh = _meshes()[name]
    mesh.allocate_field("u", centering="node")
    nodes = CompositeNodes(mesh)
    rng = np.random.default_rng(2)
    expected = np.zeros(nodes.num_nodes)
    for patch in mesh.patches:  # coarse to fine, the last copy written wins
        values = rng.random(patch.node_shape)
        patch.field("u").local[...] = values
        expected[nodes.patch_nodes(patch)] = values

    assert np.array_equal(nodes.from_patches("u"), expected)
    # and a second time, from the maps found at the first call
    assert np.array_equal(nodes.from_patches("u"), expected)


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line"])
def test_patch_nodes_are_kept_and_read_only(name: str) -> None:
    mesh = _meshes()[name]
    mesh.allocate_field("u", centering="node")
    nodes = CompositeNodes(mesh)
    values = np.random.default_rng(4).random(nodes.num_nodes)

    for patch in mesh.patches:
        first = nodes.patch_nodes(patch)
        assert first.shape == patch.node_shape
        assert nodes.patch_nodes(patch) is first
        with pytest.raises(ValueError, match="read-only"):
            first[(0,) * mesh.ndim] = 0
    together = nodes.nodes_of_patches(mesh.patches)
    assert len(together) == len(mesh.patches)
    for patch, numbers in zip(mesh.patches, together, strict=True):
        assert numbers is nodes.patch_nodes(patch)
    assert nodes.nodes_of_patches([]) == []
    nodes.to_patches(values, "u")
    assert np.array_equal(nodes.from_patches("u"), values)


@pytest.mark.slow
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "name",
    ["nested", "periodic", "ell", "line", "bounded line", "box", "periodic box"],
)
def test_the_compiled_deposit_is_the_transposed_evaluation(
    name: str, implementation: str
) -> None:
    """CompositeNodes.deposit (a kernel in 1D, 2D, 3D) against the weights of cell_weights."""
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    points = np.stack(_points(mesh))
    charges = np.random.default_rng(8).normal(size=points.shape[1])
    valid = ~np.isnan(points).any(axis=0)
    corners, weights = nodes.cell_weights(points[:, valid])
    expected = np.bincount(
        corners.reshape(-1),
        weights=(weights * charges[valid, None]).reshape(-1),
        minlength=nodes.num_nodes,
    )

    with xp.kernels.use_host_kernel_implementation(implementation):
        charge = nodes.deposit(points, charges)  # NaN points deposit nothing
        assert np.array_equal(nodes.deposit(points[:, :0], charges[:0]), 0 * charge)

    assert np.allclose(charge, expected, rtol=0.0, atol=1e-12)
    if not all(mesh.periodic):  # some points are outside
        assert np.any(weights.sum(axis=1) == 0.0)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "name",
    ["nested", "periodic", "ell", "line", "bounded line", "box", "periodic box"],
)
def test_the_deposit_finds_the_patches_that_locate_finds(
    name: str, implementation: str
) -> None:
    """``deposit(patches=)`` gives every point the patch of `AMRHierarchy.locate`."""
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    points = np.stack(_points(mesh))
    patches = np.full(points.shape[1], -2, dtype=np.int64)
    ones = np.ones(points.shape[1])
    with xp.kernels.use_host_kernel_implementation(implementation):
        charge = nodes.deposit(points, ones, patches=patches)
        assert np.array_equal(charge, nodes.deposit(points, ones))
    assert np.array_equal(patches, mesh.locate(*points))
    with pytest.raises(ValueError, match="int64 array"):
        nodes.deposit(points, ones, patches=patches[:-1])


@pytest.mark.parametrize("name", ["nested", "periodic", "box", "periodic box"])
def test_the_threaded_deposit_equals_the_serial_one(name: str) -> None:
    """Enough points for the per-thread buffers: the charge and patches of NumPy's kernel."""
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    rng = np.random.default_rng(3)
    lower = np.array([low for low, _ in mesh.bounds])
    upper = np.array([high for _, high in mesh.bounds])
    points = lower[:, None] + (upper - lower)[:, None] * rng.uniform(
        -0.1, 1.1, size=(mesh.ndim, 60000)
    )
    charges = rng.normal(size=points.shape[1])
    patches = np.empty(points.shape[1], dtype=np.int64)
    expected_patches = np.empty(points.shape[1], dtype=np.int64)
    with xp.kernels.use_host_kernel_implementation("numpy"):
        expected = nodes.deposit(points, charges, patches=expected_patches)
    charge = nodes.deposit(points, charges, patches=patches)
    assert np.allclose(charge, expected, rtol=0.0, atol=1e-10)
    assert np.array_equal(patches, expected_patches)
    assert np.array_equal(patches, mesh.locate(*points))


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("name", ["nested", "line", "box"])
def test_the_deposit_takes_the_first_points_of_a_store(
    name: str, implementation: str
) -> None:
    """Points with more columns than charges: the first ones, as a copy of them."""
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    points = np.stack(_points(mesh))
    count = points.shape[1] // 2
    charges = np.random.default_rng(2).normal(size=count)
    patches = np.empty(count, dtype=np.int64)
    expected_patches = np.empty(count, dtype=np.int64)
    with xp.kernels.use_host_kernel_implementation(implementation):
        host = _deposit_kernel(mesh.ndim).host_kernel.kernel
        assert host.available(implementation), host.errors
        charge = nodes.deposit(points, charges, patches=patches)
        expected = nodes.deposit(
            np.array(points[:, :count]), charges, patches=expected_patches
        )
        # a store whose rows are not contiguous with the points: copied
        strided = np.asfortranarray(points)
        assert np.array_equal(nodes.deposit(strided, charges), expected)
    assert np.array_equal(charge, expected)
    assert np.array_equal(patches, expected_patches)
    with pytest.raises(ValueError, match="points but"):
        nodes.deposit(points[:, :count], np.ones(count + 1))


def test_the_deposit_takes_a_single_point_with_any_strides() -> None:
    """A fancy-indexed (2, 1) column of an F-ordered array deposits like a C copy."""
    mesh = _meshes()["nested"]
    nodes = CompositeNodes(mesh)
    points = np.stack(_points(mesh))
    points = points[:, ~np.isnan(points).any(axis=0)]
    column = np.asfortranarray(np.vstack([points, points]))[:2, [3]]
    assert column.strides != np.array(column, order="C").strides
    expected = nodes.deposit(np.array(column, order="C"), [2.0])
    assert np.array_equal(nodes.deposit(column, [2.0]), expected)
    assert expected.sum() == 2.0


@pytest.mark.parametrize("name", ["nested", "periodic", "ell"])
def test_the_cpp_deposit_is_the_pyccel_one(name: str) -> None:
    """The C++ version of the 2D deposit: the patches of the Pyccel one, the charge to round-off.

    Not bit for bit: a Pyccel build may fuse multiply-adds, the C++ version does not.
    """
    from patchwork.kernels.deposit_nodes import kernel

    host = kernel.host_kernel.kernel
    for implementation in ("cpp", "pyccel"):
        if not host.available(implementation):
            pytest.skip(
                f"no {implementation} version: {host.errors.get(implementation)}"
            )
    mesh = _meshes()[name]
    nodes = CompositeNodes(mesh)
    points = np.stack(_points(mesh))
    charges = np.random.default_rng(5).normal(size=points.shape[1])
    maps = nodes._deposit_maps(on_device=False)
    results = {}
    for implementation in ("cpp", "pyccel"):
        patches = np.full(points.shape[1], -2, dtype=np.int64)
        charge = np.zeros(nodes.num_nodes)
        logical = np.ascontiguousarray(nodes._logical(points))
        host.get(implementation)(logical, charges, *maps, patches, charge)
        results[implementation] = charge, patches
    assert np.allclose(results["cpp"][0], results["pyccel"][0], rtol=1e-13, atol=1e-13)
    assert np.array_equal(results["cpp"][1], results["pyccel"][1])


@pytest.mark.parametrize("implementation", [*IMPLEMENTATIONS, "cpp"])
def test_the_diagonal_solve_inverts_its_three_axes(implementation: str) -> None:
    """Every version: the solution of a sum of three 1D operators, from its right side."""
    from patchwork.kernels.diagonal_solve import kernel  # noqa: PLC0415
    from patchwork.solvers.backends import _dense_diagonalization  # noqa: PLC0415

    host = kernel.host_kernel.kernel
    if implementation == "cpp" and not host.available("cpp"):
        pytest.skip(f"no C++ version: {host.errors.get('cpp')}")

    shape = (5, 6, 7)
    kinds = ("dirichlet", "periodic", "neumann")
    spacing = (0.5, 0.25, 1.0)
    volumes = np.random.default_rng(3).uniform(0.5, 2.0, int(np.prod(shape)))
    arguments = _dense_diagonalization(shape, kinds, spacing, volumes)
    operators = []
    for kind, n, h in zip(kinds, shape, spacing, strict=True):
        stencil = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        if kind == "periodic":
            stencil[0, -1] = stencil[-1, 0] = -1.0
        if kind == "neumann":
            stencil[0, 1] = stencil[-1, -2] = -2.0
        operators.append(stencil / h**2)
    eye = [np.eye(n) for n in shape]
    laplacian = (
        np.kron(np.kron(operators[0], eye[1]), eye[2])
        + np.kron(np.kron(eye[0], operators[1]), eye[2])
        + np.kron(np.kron(eye[0], eye[1]), operators[2])
    )
    solution = np.random.default_rng(4).standard_normal(volumes.size)
    data = volumes * (laplacian @ solution)

    if implementation == "cpp":
        host.get("cpp")(data, *arguments)
    else:
        with xp.kernels.use_host_kernel_implementation(implementation):
            kernel(data, *arguments)

    assert np.abs(data - solution).max() < 1e-12 * np.abs(solution).max()


@pytest.mark.slow
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_solve_source_and_embed_solution_agree_with_numpy(
    implementation, dtype
) -> None:
    """The right-hand side and the potential of a plain-grid solve, every version."""
    from patchwork.kernels.embed_solution import kernel as embed  # noqa: PLC0415
    from patchwork.kernels.solve_source import kernel as source  # noqa: PLC0415

    rng = np.random.default_rng(6)
    charge = rng.standard_normal(1003).astype(dtype)
    weights, constant = rng.random(900), rng.random(900)
    data = np.empty(900)
    host = source.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    host.get(implementation)(data, charge, weights, constant, 50)
    np.testing.assert_allclose(data, charge[50:950] * weights + constant, rtol=1e-14)

    values = rng.random(1003)
    out = np.empty(1003, dtype=dtype)
    host = embed.host_kernel.kernel
    host.get(implementation)(out, data, values, 50)
    expected = values.astype(dtype)
    expected[50:950] = data
    np.testing.assert_array_equal(out, expected)


@pytest.mark.slow
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("dtype, rtol", [(np.float64, 1e-13), (np.float32, 1e-5)])
def test_the_line_kernels_agree_with_numpy(implementation, dtype, rtol) -> None:
    """The sweeps and the end corrections of `BlockFFT`'s lines, every version and
    float type."""
    from patchwork.kernels.line_correct import kernel as correct  # noqa: PLC0415
    from patchwork.kernels.line_sweep import kernel as sweep  # noqa: PLC0415
    from patchwork.solvers.block_fft import _factor, _sweep  # noqa: PLC0415

    rng = np.random.default_rng(8)
    rows, modes, off = 7, 6, -2.0
    upper, inverse = _factor(5.0 + rng.random(modes), rows, off)
    upper, inverse = upper.astype(dtype), inverse.astype(dtype)
    data = rng.standard_normal((rows, modes)).astype(dtype)
    expected = data.copy()
    _sweep(expected, upper, inverse, off)
    host = sweep.host_kernel.kernel
    if not host.available(implementation):
        pytest.skip(f"no {implementation} version: {host.errors.get(implementation)}")
    values = data.reshape(-1).copy()
    host.get(implementation)(values, upper.reshape(-1), inverse.reshape(-1), off, modes)
    np.testing.assert_allclose(values, expected.reshape(-1), rtol=rtol)

    left, right = rng.random((2, rows, modes)).astype(dtype)
    before, after = rng.random((2, modes)).astype(dtype)
    values = data.reshape(-1).copy()
    correct.host_kernel.kernel.get(implementation)(
        values, left.reshape(-1), right.reshape(-1), before, after
    )
    np.testing.assert_allclose(
        values, (data + before * left + after * right).reshape(-1), rtol=rtol
    )


def _cell_key_reference(mesh: AMRHierarchy, points: list[np.ndarray]) -> np.ndarray:
    """The patch-and-cell key from ``mesh.locate`` and the finest cell of each point."""
    found, _, wrapped = mesh._cells(tuple(points))
    finest = mesh.level_shape(mesh.max_level)
    spacing = mesh.spacing(mesh.max_level)
    cells = [int(finest[axis]) if axis < mesh.ndim else 1 for axis in range(3)]
    fine = [np.zeros(found.shape, dtype=np.int64) for _ in range(3)]
    inside = found >= 0
    for axis in range(mesh.ndim):
        values = wrapped[axis][inside]
        index = ((values - mesh.bounds[axis][0]) / spacing[axis]).astype(np.int64)
        fine[axis][inside] = np.minimum(index, cells[axis] - 1)
    key = np.full(found.shape, -1, dtype=np.int64)
    key[inside] = (
        (found[inside] * cells[0] + fine[0][inside]) * cells[1] + fine[1][inside]
    ) * cells[2] + fine[2][inside]
    return key


@pytest.mark.parametrize(
    "name",
    ["nested", "periodic", "ell", "line", "bounded line", "box", "periodic box"],
)
def test_the_compiled_cell_key_matches_locate(name: str) -> None:
    from patchwork.kernels.cell_keys import kernel as cell_keys

    mesh = _meshes()[name]
    points = _points(mesh)
    expected = _cell_key_reference(mesh, points)
    assert np.array_equal(mesh.cell_key(*points), expected)
    for implementation in ("numpy", "cpp", "pyccel"):
        if implementation == "pyccel" and not _pyccel_available():
            continue
        if not cell_keys.host_kernel.kernel.available(implementation):
            continue
        with xp.kernels.use_host_kernel_implementation(implementation):
            assert np.array_equal(mesh.cell_key(*points), expected)


def test_cell_key_of_a_periodic_line_handles_wrap_huge_and_nonfinite() -> None:
    from cunumpy import kernel_testing

    from patchwork.kernels.cell_keys import kernel as cell_keys

    mesh = AMRHierarchy((20,), bounds=((-1.0, 1.0),), periodic=(True,))
    mesh.add_patch(level=1, box=((0, 12),))
    points = np.array(
        [
            np.nextafter(0.0, 1.0),
            -1e-323,
            -1.0,
            1.0,
            3.0,
            -3.0,
            1e100,
            1e300,
            -1e300,
            np.nan,
            np.inf,
        ]
    )
    expected = _cell_key_reference(mesh, [points])
    assert np.array_equal(mesh.cell_key(points), expected)
    assert mesh.cell_key(points)[9] == -1 and mesh.cell_key(points)[10] == -1
    for implementation in ("numpy", "cpp", "pyccel"):
        if implementation == "pyccel" and not _pyccel_available():
            continue
        if not cell_keys.host_kernel.kernel.available(implementation):
            continue
        with xp.kernels.use_host_kernel_implementation(implementation):
            assert np.array_equal(mesh.cell_key(points), expected)
    if kernel_testing.emulation_compiler() is not None:
        logical = mesh.logical_points((np.asarray(points, dtype=float),))
        x = np.ascontiguousarray(logical[0], dtype=float)
        keys = np.empty(x.size, dtype=np.int64)
        kernel_testing.emulate_cuda_kernel(
            cell_keys.cuda_kernel,
            x,
            x,
            x,
            mesh.ndim,
            *mesh._key_tables(),
            keys,
            n_threads=x.size,
        )
        assert np.array_equal(keys, expected)


@pytest.mark.parametrize(
    "name",
    ["nested", "periodic", "ell", "line", "bounded line", "box", "periodic box"],
)
def test_cell_key_sort_order_matches_locate_and_key(name: str) -> None:
    mesh = _meshes()[name]
    points = _points(mesh)
    keys = mesh.cell_key(*points)
    expected = _cell_key_reference(mesh, points)
    assert np.array_equal(
        np.argsort(keys, kind="stable"), np.argsort(expected, kind="stable")
    )
    # sorting marker columns by the compiled cell key gives the old locate+key order
    columns = np.arange(keys.size, dtype=np.float64)
    _, new_order, new_columns = xp.algorithms.sort_by_key(
        xp.asarray(keys), xp.asarray(columns)
    )
    _, old_order, old_columns = xp.algorithms.sort_by_key(
        xp.asarray(expected), xp.asarray(columns)
    )
    assert np.array_equal(new_order, old_order)
    assert np.array_equal(new_columns, old_columns)


def test_cell_key_refuses_keys_beyond_int64_at_the_boundary(monkeypatch) -> None:
    from patchwork.mesh.hierarchy import _cell_key_capacity, _check_cell_key_range

    limit = np.iinfo(np.int64).max
    boundary = (2**31, 2**31, 2)
    assert _cell_key_capacity(boundary, 1) == limit + 1
    _check_cell_key_range(boundary, 1)  # largest key is int64 max
    with pytest.raises(OverflowError, match="beyond int64"):
        _check_cell_key_range(boundary, 2)
    with pytest.raises(OverflowError, match="beyond int64"):
        _check_cell_key_range((2**31, 2**31, 3), 1)
    # cell_key refuses before building the locator or block map, even when empty
    mesh = _meshes()["nested"]
    monkeypatch.setattr(mesh, "level_shape", lambda level: boundary)
    with pytest.raises(OverflowError, match="beyond int64"):
        mesh.cell_key(np.array([0.5]), np.array([0.5]))
    with pytest.raises(OverflowError, match="beyond int64"):
        mesh.cell_key(np.empty(0), np.empty(0))


def test_cell_key_uses_the_compiled_kernel_when_pyccel_is_installed() -> None:
    from patchwork.kernels.cell_keys import kernel as cell_keys

    if not _pyccel_available():
        pytest.skip("needs Pyccel")
    mesh = _meshes()["nested"]
    mesh.cell_key(np.array([0.5]), np.array([0.5]))
    assert cell_keys.selected() in ("cpp", "pyccel")


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line", "box"])
def test_the_cuda_cell_keys_give_what_the_host_one_gives(name: str) -> None:
    from cunumpy import kernel_testing

    from patchwork.kernels.cell_keys import kernel as cell_keys

    if kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    mesh = _meshes()[name]
    coordinates = _points(mesh)
    expected = mesh.cell_key(*coordinates)
    logical = mesh.logical_points(tuple(np.asarray(c) for c in coordinates))
    rows = [
        np.ascontiguousarray(np.asarray(c, dtype=float).reshape(-1)) for c in logical
    ]
    x = rows[0]
    y = rows[1] if mesh.ndim > 1 else x
    z = rows[2] if mesh.ndim > 2 else x
    keys = np.empty(x.size, dtype=np.int64)
    kernel_testing.emulate_cuda_kernel(
        cell_keys.cuda_kernel,
        x,
        y,
        z,
        mesh.ndim,
        *mesh._key_tables(),
        keys,
        n_threads=x.size,
    )
    assert np.array_equal(keys, expected)


@pytest.mark.slow
def test_cell_keys_openmp_threads_agree(tmp_path) -> None:
    import os
    import subprocess
    import sys

    script = tmp_path / "keys.py"
    script.write_text(
        "import sys\n"
        "import numpy as np\n"
        "from patchwork import AMRHierarchy\n"
        "mesh = AMRHierarchy((64, 32), periodic=(True, False))\n"
        "mesh.add_patch(level=1, box=((8, 56), (4, 28)))\n"
        "rng = np.random.default_rng(5)\n"
        "x = rng.uniform(-2.0, 3.0, 20000)\n"
        "y = rng.uniform(-0.5, 1.5, 20000)\n"
        "np.save(sys.argv[1], mesh.cell_key(x, y))\n"
    )
    outputs = []
    for threads in (1, 2, 4):
        target = tmp_path / f"keys{threads}.npy"
        env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
        subprocess.run([sys.executable, str(script), str(target)], check=True, env=env)
        outputs.append(np.load(target))
    for other in outputs[1:]:
        assert np.array_equal(other, outputs[0])


@pytest.mark.parametrize("ndim", [2, 3])
def test_cell_key_is_the_old_benchmark_locate_and_key(ndim: int) -> None:
    mesh = AMRHierarchy(base_shape=(32,) * ndim)
    mesh.add_patch(level=1, box=tuple((8, 24) for _ in range(ndim)))
    mesh.add_patch(level=2, box=tuple((16, 28) for _ in range(ndim)))
    rng = np.random.default_rng(3)
    points = np.clip(rng.normal(0.5, 0.15, (ndim, 100_000)), 1e-6, 1 - 1e-6)
    patch = mesh.locate(*points)
    spacing = np.asarray(mesh.spacing(mesh.max_level))
    cells = np.round(1 / spacing).astype(np.int64)
    index = np.minimum((points / spacing[:, None]).astype(np.int64), cells[:, None] - 1)
    key = patch.astype(np.int64)
    for axis in range(ndim):
        key = key * cells[axis] + index[axis]
    assert np.array_equal(mesh.cell_key(*points), key)


@pytest.mark.parametrize(
    "name",
    ["nested", "periodic", "ell", "line", "bounded line", "box", "periodic box"],
)
def test_the_compiled_owners_match_the_general_path(name: str) -> None:
    from patchwork.kernels.owner_points import kernel as owner_points

    mesh = _meshes()[name]
    mesh.allocate_field("u", centering="node")
    points = _points(mesh)
    found, cell, _ = mesh._cells(tuple(points))
    expected = mesh._owners(found, cell, "u")
    assert np.array_equal(mesh.owner(*points, name="u"), expected)
    rank = int(mesh.comm.Get_rank())
    mine = (expected >= 0) & (expected == rank)
    assert np.array_equal(mesh.owner_mask(*points, name="u"), mine)
    assert np.array_equal(mesh.owner_mask(*points, name="u", rank=rank), mine)
    assert not mesh.owner_mask(*points, name="u", rank=rank + 17).any()
    for implementation in ("numpy", "cpp", "pyccel"):
        if implementation == "pyccel" and not _pyccel_available():
            continue
        if not owner_points.host_kernel.kernel.available(implementation):
            continue
        with xp.kernels.use_host_kernel_implementation(implementation):
            assert np.array_equal(mesh.owner(*points, name="u"), expected)
            assert np.array_equal(mesh.owner_mask(*points, name="u"), mine)


def test_owners_refuse_and_fall_back_like_before() -> None:
    mesh = AMRHierarchy((8, 8))
    mesh.add_patch(level=1, box=((2, 6), (2, 6)))
    mesh.allocate_field("u", centering="node")
    x = np.array([0.0, 0.5, 1.0, np.nan, -0.1, 1.1])
    y = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert mesh.owner(x, y, "u").tolist() == [0, 0, 0, -1, -1, -1]
    assert mesh.owner_mask(x, y, "u").tolist() == [
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    graded = AMRHierarchy(
        (8, 8), axis_nodes=(np.linspace(0.0, 1.0, 9) ** 2, np.linspace(0.0, 1.0, 9))
    )
    graded.allocate_field("u", centering="node")
    assert graded.owner(np.array([0.5]), np.array([0.5]), "u").tolist() == [0]
    assert graded.owner_mask(np.array([0.5]), np.array([0.5]), "u").tolist() == [True]


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line", "box"])
def test_the_cuda_owners_give_what_the_host_one_gives(name: str) -> None:
    from cunumpy import kernel_testing

    from patchwork.kernels.owner_points import kernel as owner_points

    if kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    mesh = _meshes()[name]
    mesh.allocate_field("u", centering="node")
    coordinates = _points(mesh)
    expected = mesh.owner(*coordinates, name="u")
    logical = mesh.logical_points(tuple(np.asarray(c) for c in coordinates))
    rows = [
        np.ascontiguousarray(np.asarray(c, dtype=float).reshape(-1)) for c in logical
    ]
    x = rows[0]
    y = rows[1] if mesh.ndim > 1 else x
    z = rows[2] if mesh.ndim > 2 else x
    owners = np.empty(x.size, dtype=np.int32)
    kernel_testing.emulate_cuda_kernel(
        owner_points.cuda_kernel,
        x,
        y,
        z,
        mesh.ndim,
        *mesh._owner_tables("u"),
        owners,
        n_threads=x.size,
    )
    assert np.array_equal(owners, expected)


@pytest.mark.parametrize("name", ["nested", "periodic", "ell", "line", "box"])
def test_the_cuda_owner_masks_give_what_the_host_one_gives(name: str) -> None:
    from cunumpy import kernel_testing

    from patchwork.kernels.owner_masks import kernel as owner_masks

    if kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    mesh = _meshes()[name]
    mesh.allocate_field("u", centering="node")
    coordinates = _points(mesh)
    expected = mesh.owner_mask(*coordinates, name="u")
    logical = mesh.logical_points(tuple(np.asarray(c) for c in coordinates))
    rows = [
        np.ascontiguousarray(np.asarray(c, dtype=float).reshape(-1)) for c in logical
    ]
    x = rows[0]
    y = rows[1] if mesh.ndim > 1 else x
    z = rows[2] if mesh.ndim > 2 else x
    owned = np.empty(x.size, dtype=bool)
    kernel_testing.emulate_cuda_kernel(
        owner_masks.cuda_kernel,
        x,
        y,
        z,
        mesh.ndim,
        *mesh._owner_tables("u"),
        int(mesh.comm.Get_rank()),
        owned,
        n_threads=x.size,
    )
    assert np.array_equal(owned, expected)


def test_owner_kernels_use_the_compiled_version_when_pyccel_is_installed() -> None:
    from patchwork.kernels.owner_masks import kernel as owner_masks
    from patchwork.kernels.owner_points import kernel as owner_points

    if not _pyccel_available():
        pytest.skip("needs Pyccel")
    mesh = _meshes()["nested"]
    mesh.allocate_field("u", centering="node")
    points = _points(mesh)
    mesh.owner(*points, name="u")
    mesh.owner_mask(*points, name="u")
    assert owner_points.selected() in ("cpp", "pyccel")
    assert owner_masks.selected() in ("cpp", "pyccel")


@pytest.mark.parametrize("name", ["nested", "periodic", "box"])
def test_owners_accept_non_contiguous_coordinates(name: str) -> None:
    from patchwork.kernels.owner_masks import kernel as owner_masks
    from patchwork.kernels.owner_points import kernel as owner_points

    mesh = _meshes()[name]
    mesh.allocate_field("u", centering="node")
    points = _points(mesh)
    stacked = np.asfortranarray(np.stack(points, axis=0))
    noncontiguous = tuple(stacked[axis] for axis in range(mesh.ndim))
    assert not noncontiguous[0].flags.c_contiguous
    expected = mesh.owner(*points, name="u")
    expected_mask = (expected >= 0) & (expected == mesh.comm.Get_rank())
    assert np.array_equal(mesh.owner(*noncontiguous, name="u"), expected)
    assert np.array_equal(mesh.owner_mask(*noncontiguous, name="u"), expected_mask)
    for implementation in ("numpy", "cpp", "pyccel"):
        if implementation == "pyccel" and not _pyccel_available():
            continue
        if not owner_points.host_kernel.kernel.available(implementation):
            continue
        with xp.kernels.use_host_kernel_implementation(implementation):
            assert np.array_equal(mesh.owner(*noncontiguous, name="u"), expected)
            assert np.array_equal(
                mesh.owner_mask(*noncontiguous, name="u"), expected_mask
            )
    assert not mesh.owner_mask(*points, name="u", rank=-1).any()
    # the negative rank stays false in every implementation
    for implementation in ("numpy", "cpp", "pyccel"):
        if implementation == "pyccel" and not _pyccel_available():
            continue
        if not owner_masks.host_kernel.kernel.available(implementation):
            continue
        with xp.kernels.use_host_kernel_implementation(implementation):
            assert not mesh.owner_mask(*points, name="u", rank=-1).any()


@pytest.mark.parametrize("value", [float(np.nextafter(0.0, -1.0)), -1e-310])
@pytest.mark.parametrize("version", ["numpy", "pyccel", "cpp", "cuda"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_a_subnormal_position_below_a_periodic_seam_deposits_on_it(
    ndim: int, version: str, value: float
) -> None:
    """Its wrap underflows to nothing or rounds to the upper bound: the cell
    index is then -1 or one past the last, which used to read past the leaf map."""
    kernel = _deposit_kernel(ndim)
    if version == "cuda":
        if kernel_testing.emulation_compiler() is None:
            pytest.skip("needs a C++ compiler")
    elif version == "cpp":
        if ndim != 2:
            pytest.skip("only the 2D deposit has a C++ version")
        if not kernel.host_kernel.kernel.available("cpp"):
            pytest.skip("no C++ compiler")
    elif version == "pyccel" and not _pyccel_available():
        pytest.skip("needs Pyccel")
    # cells of width 1: in cells the position stays subnormal, and its quotient by the
    # number of cells underflows
    shape = (8, 6, 4)[:ndim]
    bounds = tuple((0.0, float(n)) for n in shape)
    mesh = AMRHierarchy(base_shape=shape, bounds=bounds, periodic=(True,) * ndim)
    nodes = CompositeNodes(mesh)
    # each axis alone at the value, the others on a node inside, then all at once
    seams = [(axis,) for axis in range(ndim)] + [tuple(range(ndim))]
    points = np.full((ndim, len(seams)), 2.0)
    on_seam = points.copy()
    for column, axes in enumerate(seams):
        points[list(axes), column] = value
        on_seam[list(axes), column] = 0.0

    for column in range(len(seams)):
        expected = nodes.deposit(on_seam[:, [column]], np.ones(1))
        patches = np.full(1, -2, dtype=np.int64)
        point = points[:, [column]]  # a contiguous copy, as the kernels need
        if version == "cuda":
            charge = np.zeros(nodes.num_nodes)
            kernel_testing.emulate_cuda_kernel(
                kernel.cuda_kernel.instantiate(Real=float, Charge=float),
                np.ascontiguousarray(point),
                np.ones(1),
                *nodes._deposit_maps(on_device=False),
                patches,
                charge,
                n_threads=1,
            )
        else:
            with xp.kernels.use_host_kernel_implementation(version):
                charge = nodes.deposit(point, np.ones(1), patches=patches)
                found, cell, _ = mesh._cells(list(point))  # locate_points wraps too
            assert found[0] == 0
            assert all(0 <= c[0] < n for c, n in zip(cell, shape, strict=True))
        assert np.count_nonzero(expected) == 1
        # to round-off: the neighbour may keep a weight of -5e-324
        np.testing.assert_allclose(charge, expected, rtol=0, atol=1e-15)
        assert patches[0] == 0


@pytest.mark.parametrize("value", [float(np.nextafter(0.0, -1.0)), -1e-310])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_kernels_wrap_a_subnormal_position_as_the_host_ones_do(
    ndim: int, value: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``floor(x / length)`` is -0 when the quotient underflows: without a correction
    the position stayed below the seam, outside the domain."""
    if kernel_testing.emulation_compiler() is None:
        pytest.skip("needs a C++ compiler")
    shape = (8, 6, 4)[:ndim]
    bounds = tuple((0.0, float(n)) for n in shape)
    mesh = AMRHierarchy(base_shape=shape, bounds=bounds, periodic=(True,) * ndim)
    mesh.allocate_field("rho", centering="node")
    point = [np.array([value])] * ndim

    def results() -> list[np.ndarray]:
        found, cell, _ = mesh._cells(point)
        return [
            found,
            *cell,
            mesh.cell_key(*point).copy(),
            mesh.owner(*point, name="rho").copy(),
            mesh.owner_mask(*point, name="rho").copy(),
        ]

    with xp.kernels.use_host_kernel_implementation("numpy"):
        expected = results()

    launched = []
    for name in ("locate_points", "cell_keys", "owner_points", "owner_masks"):
        module = importlib.import_module(f"patchwork.kernels.{name}")

        def emulated(*args: Any, _cuda: Any = module.kernel.cuda_kernel, _name=name):
            launched.append(_name)
            kernel_testing.emulate_cuda_kernel(_cuda, *args, n_threads=1)

        monkeypatch.setattr(module, "kernel", emulated)

    for got, wanted in zip(results(), expected, strict=True):
        assert np.array_equal(got, wanted)
    assert set(launched) == {
        "locate_points",
        "cell_keys",
        "owner_points",
        "owner_masks",
    }
    assert expected[0][0] == 0  # inside the domain, on the only patch


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_cuda_cells_next_to_lattice_planes_are_the_host_ones(
    ndim: int, periodic: bool
) -> None:
    """The CUDA versions multiply by the inverse spacing and divide only near a plane."""
    from cunumpy import kernel_testing

    from patchwork.kernels.cell_keys import kernel as cell_keys
    from patchwork.kernels.owner_masks import kernel as owner_masks
    from patchwork.kernels.owner_points import kernel as owner_points

    if kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    low, high = -1.1, 0.3
    # no spacing is a power of two
    mesh = AMRHierarchy(
        (22,) * ndim, bounds=((low, high),) * ndim, periodic=(periodic,) * ndim
    )
    mesh.add_patch(level=1, box=((10, 30),) * ndim)
    mesh.allocate_field("u", centering="node")
    planes = low + mesh.spacing(1)[0] * np.arange(-3, 48)
    near = [planes]
    for direction in (-np.inf, np.inf):
        moved = planes
        for _ in range(4):
            moved = np.nextafter(moved, direction)
            near.append(moved)
    edges = [low, high, 5e-324, 1e18, 1e250, 1e300, 1.7e308, np.inf, np.nan]
    line = np.concatenate([*near, edges, np.negative(edges)])
    rng = np.random.default_rng(8)
    points = np.stack([rng.permutation(np.tile(line, 4)) for _ in range(ndim)])
    points[:, : line.size] = line  # on a plane of every axis at once
    rows = [points[axis] if axis < ndim else points[0] for axis in range(3)]
    count = points.shape[1]
    keys, owners = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int32)
    owned = np.empty(count, dtype=bool)
    for kernel, arguments in (
        (cell_keys, (*mesh._key_tables(), keys)),
        (owner_points, (*mesh._owner_tables("u"), owners)),
        (owner_masks, (*mesh._owner_tables("u"), 0, owned)),
    ):
        kernel_testing.emulate_cuda_kernel(
            kernel.cuda_kernel, *rows, ndim, *arguments, n_threads=count
        )
    assert np.array_equal(keys, mesh.cell_key(*points))
    assert np.array_equal(owners, mesh.owner(*points, name="u"))
    assert np.array_equal(owned, mesh.owner_mask(*points, name="u"))
    assert (keys >= 0).any() and (keys < 0).any()


def _seam_positions(low: float, high: float) -> np.ndarray:
    """The multiples of the period, up to 20 periods out, with the 3 floats on each
    side; subnormals, the bounds and non-finite values."""
    length = high - low
    values = [0.0, 5e-324, -5e-324, low, high, -1e-18, np.nan, np.inf, -np.inf]
    for k in range(-20, 21):
        for seam in (k * length, low + k * length):
            values.append(seam)
            below = above = seam
            for _ in range(3):
                below = np.nextafter(below, -np.inf)
                above = np.nextafter(above, np.inf)
                values += [below, above]
    return np.array(values)


@pytest.mark.slow
@pytest.mark.parametrize("version", ["pyccel", "cpp", "cuda", "cuda-contracted"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize(
    "low, high",
    [(0.0, 0.3), (0.0, 0.7), (0.001, 1.001), (0.001, 0.301), (0.3, 0.9), (0.7, 2.9)],
)
def test_the_point_kernels_wrap_the_multiples_of_the_period_alike(
    low: float, high: float, ndim: int, version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every version finds the NumPy version's wrapped position and cell at and next
    to each periodic seam, and no finite position is outside."""
    if version.startswith("cuda") and kernel_testing.emulation_compiler() is None:
        pytest.skip("needs a C++ compiler")
    if version == "pyccel" and not _pyccel_available():
        pytest.skip("needs Pyccel")
    if version == "cpp" and not locate_points.host_kernel.kernel.available("cpp"):
        pytest.skip("no C++ compiler")
    options: tuple[str, ...] = ()
    if version == "cuda-contracted":
        cpuinfo = Path("/proc/cpuinfo")
        if not cpuinfo.exists() or " fma " not in cpuinfo.read_text():
            pytest.skip("needs a CPU with fused multiply-adds")
        options = ("-mfma", "-ffp-contract=fast", "-fexpensive-optimizations")
    shape = (8, 6, 4)[:ndim]
    mesh = AMRHierarchy(
        base_shape=shape, bounds=((low, high),) * ndim, periodic=(True,) * ndim
    )
    mesh.allocate_field("rho", centering="node")
    values = _seam_positions(low, high)
    finite = np.isfinite(values)
    # each axis in turn takes the values, the others stay inside
    inside = low + 0.4 * (high - low)

    def results() -> list[np.ndarray]:
        out = []
        for axis in range(ndim):
            points = [np.full(values.size, inside) for _ in range(ndim)]
            points[axis] = values.copy()
            found, cell, wrapped = mesh._cells(points)
            # inside positions keep their coordinate to the last bit
            kept = (values >= low) & (values < high)
            assert np.array_equal(wrapped[axis][kept], values[kept])
            assert np.array_equal(found >= 0, finite)
            keys = mesh.cell_key(*points).copy()
            owners = mesh.owner(*points, name="rho").copy()
            mask = mesh.owner_mask(*points, name="rho").copy()
            assert np.array_equal(keys >= 0, finite)
            assert np.array_equal(owners >= 0, finite)
            assert np.array_equal(mask, finite)
            out += [found, *cell, *[w[finite] for w in wrapped], keys, owners, mask]
        return out

    with xp.kernels.use_host_kernel_implementation("numpy"):
        expected = results()

    if version.startswith("cuda"):
        for name in ("locate_points", "cell_keys", "owner_points", "owner_masks"):
            module = importlib.import_module(f"patchwork.kernels.{name}")

            def emulated(*args: Any, _cuda: Any = module.kernel.cuda_kernel):
                kernel_testing.emulate_cuda_kernel(
                    _cuda, *args, n_threads=values.size, options=options
                )

            monkeypatch.setattr(module, "kernel", emulated)
        got = results()
    else:
        with xp.kernels.use_host_kernel_implementation(version):
            got = results()

    for ours, wanted in zip(got, expected, strict=True):
        assert np.array_equal(ours, wanted)


def _scattered(seed: int) -> AMRHierarchy:
    """Random patches on two levels, in 1D, 2D and 3D, with random periodic axes."""
    rng = np.random.default_rng(seed)
    ndim = 1 + seed % 3
    ratio = 3 if seed % 5 == 0 and ndim < 3 else 2
    n = (24, 12, 8)[ndim - 1]
    halves = None
    if seed % 4 == 1 and ndim > 1:  # a base of two patches that touch
        rest = ((0, n),) * (ndim - 1)
        halves = [((0, n // 2), *rest), ((n // 2, n), *rest)]
    mesh = AMRHierarchy(
        base_shape=(n,) * ndim,
        periodic=tuple(rng.random(ndim) < 0.5),
        refinement_ratio=ratio,
        base_boxes=halves,
    )
    width = 2 * ratio
    for level in (1, 2):
        for corner in np.ndindex(*(m // width for m in mesh.level_shape(level))):
            box = tuple((c * width, (c + 1) * width) for c in corner)
            if rng.random() < (0.5, 0.4, 0.15)[ndim - 1]:
                with contextlib.suppress(ValueError):  # not inside the level below
                    mesh.add_patch(level, box)
    return mesh


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() > 1, reason="reads whole patches")
@pytest.mark.parametrize("halo", [0, 1, 2])
@pytest.mark.parametrize("seed", range(12))
def test_accumulate_moves_every_copy_to_the_node_read(seed: int, halo: int) -> None:
    """Against a loop over all nodes: the owner has the sum, the other copies nothing."""
    mesh = _scattered(seed)
    mesh.allocate_field("u", centering="node", halo=halo)
    lattice = mesh.level_shape(mesh.max_level)
    rng = np.random.default_rng(seed)
    copies: dict[tuple, list[tuple[int, tuple]]] = {}
    given = []
    for number, patch in enumerate(mesh.patches):  # coarse to fine
        patch.field("u").local_with_halos[...] = 100.0  # dropped in the halo
        given.append(rng.integers(-9, 9, patch.node_shape).astype(float))
        patch.field("u").local[...] = given[-1]
        span = mesh.refinement_ratio ** (mesh.max_level - patch.level)
        for index in np.ndindex(patch.node_shape):
            key = tuple(
                (lo + i) * span % n if wrap else (lo + i) * span
                for (lo, _), i, n, wrap in zip(
                    patch.box, index, lattice, mesh.periodic, strict=True
                )
            )
            copies.setdefault(key, []).append((number, index))
    expected = [np.zeros(patch.node_shape) for patch in mesh.patches]
    for held in copies.values():  # the last copy: of the finest patch, the upper one
        owner, index = held[-1]
        expected[owner][index] = sum(given[number][at] for number, at in held)

    mesh.accumulate_halos("u")

    for patch, values in zip(mesh.patches, expected, strict=True):
        assert np.array_equal(patch.field("u").local, values)
    nodes = CompositeNodes(mesh)
    assert nodes.num_nodes == len(copies)
    found = nodes.from_patches("u")
    for (number, index), value in zip(
        (copies[key][-1] for key in sorted(copies)), found, strict=True
    ):  # the nodes are numbered in the order of the lattice
        assert value == expected[number][index]


def test_from_patches_refuses_a_hierarchy_with_a_new_patch() -> None:
    mesh = _meshes()["nested"]
    mesh.allocate_field("u", centering="node")
    nodes = CompositeNodes(mesh)
    nodes.from_patches("u")
    mesh.add_patch(level=1, box=((4, 8), (20, 24)))
    with pytest.raises(ValueError, match="other patches"):
        nodes.from_patches("u")


def test_from_patches_keeps_the_views_of_a_field_without_halos() -> None:
    mesh = _meshes()["nested"]
    mesh.allocate_field("u", centering="node", halo=0)
    held = [patch.field("u").local for patch in mesh.patches]
    nodes = CompositeNodes(mesh)
    nodes.from_patches("u")
    for values in held:
        values[...] = 2.0
    assert np.array_equal(nodes.from_patches("u"), np.full(nodes.num_nodes, 2.0))


def _calls(work: Callable[[], object]) -> int:
    """The Python and C functions that ``work`` calls."""
    count = [0]

    def counted(frame: object, event: str, argument: object) -> None:
        count[0] += event in ("call", "c_call")

    before = sys.getprofile()
    sys.setprofile(counted)
    try:
        work()
    finally:
        sys.setprofile(before)
    return count[0]


@pytest.mark.skipif(MPI.COMM_WORLD.Get_size() > 1, reason="the plans of one rank")
def test_node_transfers_do_not_loop_over_the_patches() -> None:
    """64 patches instead of 16: as many calls, and a few more per patch for the plans."""
    counts, lookups = [], []
    for blocks in (4, 8):
        mesh = AMRHierarchy(base_shape=(16, 16), periodic=(True, False))
        for i, j in np.ndindex(blocks, blocks):
            mesh.add_patch(1, ((4 * i, 4 * i + 4), (4 * j, 4 * j + 4)))
        mesh.allocate_field("u", centering="node")
        nodes = CompositeNodes(mesh)
        with mock.patch.object(nodes, "_lookup", wraps=nodes._lookup) as lookup:
            read = functools.partial(nodes.from_patches, "u")
            add = functools.partial(mesh.accumulate_halos, "u")
            mesh.accumulate_halos("u")  # what all fields share is made
            mesh._schedules.pop(("accumulate", "u"))
            counts.append([_calls(work) for work in (read, read, add, add)])
        lookups.append(lookup.call_count)
    (_, few_read, _, few_add), (_, many_read, _, many_add) = counts
    assert lookups == [2, 2]  # the base patch, and all fine patches together
    assert few_read == many_read
    assert few_add == many_add
    # the loop over the patches made 83 calls per patch for the reads, 127 for the moves
    assert counts[1][0] - counts[0][0] <= 12 * 48
    assert counts[1][2] - counts[0][2] <= 20 * 48
