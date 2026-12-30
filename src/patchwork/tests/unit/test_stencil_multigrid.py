"""The matrix-free nodal multigrid against the assembled operator and the LU."""

from __future__ import annotations

import importlib.util
import itertools
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import cunumpy as xp
import numpy as np
import pytest
import scipy.sparse
import scipy.sparse.linalg
from cunumpy import kernel_testing

from patchwork import (
    AMRHierarchy,
    CompositeNodes,
    Dirichlet,
    EmbeddedDirichlet,
    Neumann,
    NodalPoisson,
)
from patchwork.kernels import stencil_apply, stencil_cg, stencil_cycle
from patchwork.solvers.multigrid import CompositeMultigrid, MultigridBackend
from patchwork.solvers.stencil_multigrid import (
    INTERVAL,
    StencilMultigrid,
    why_assembled,
)

ASSEMBLED = MultigridBackend(matrix_free=False)


def random_mesh(seed: int, ndim: int) -> AMRHierarchy:
    """One to three levels of random patches that touch each other, walls and seams."""
    rng = np.random.default_rng(seed)
    base = tuple(
        int(n) for n in rng.choice([4, 6, 8, 12] if ndim == 3 else [6, 8, 12, 20], ndim)
    )
    boxes = None
    if rng.random() < 0.4:  # the base level in two patches, or an L
        half = 2 * (base[0] // 4)
        rest = [(0, n) for n in base[1:]]
        cut = [(0, base[1] // 2), *rest[1:]] if rng.random() < 0.5 else rest
        boxes = [((0, half), *rest), ((half, base[0]), *cut)]
    whole = boxes is None or boxes[1][1][1] == base[1]
    periodic = tuple(bool(whole and rng.random() < 0.4) for _ in base)
    bounds = tuple(
        (-0.3, -0.3 + n * h)
        for n, h in zip(base, rng.uniform(0.1, 0.2, ndim), strict=True)
    )
    mesh = AMRHierarchy(
        base_shape=base, bounds=bounds, periodic=periodic, base_boxes=boxes
    )
    for level in range(1, int(rng.integers(1, 4))):
        # the blocks of two cells of the level below, some of them refined
        shape = mesh.level_shape(level)
        block = 4 if level == 1 or ndim == 2 else 8
        for corner in itertools.product(*(range(0, n, block) for n in shape)):
            if rng.random() < 0.45:
                box = tuple(
                    (lo, min(lo + block, n))
                    for lo, n in zip(corner, shape, strict=True)
                )
                try:
                    mesh.add_patch(level=level, box=box)
                except ValueError:  # not within the patches below
                    continue
    return mesh


def random_faces(seed: int, mesh: AMRHierarchy) -> dict:
    """Prescribed values and fluxes on the walls, sometimes only fluxes."""
    rng = np.random.default_rng(100 + seed)
    only_fluxes = rng.random() < 0.25
    names = [
        f"{'xyz'[axis]}_{side}"
        for axis in range(mesh.ndim)
        if not mesh.periodic[axis]
        for side in ("lower", "upper")
    ] + ["inner"]
    faces: dict = {}
    for name in names:
        if only_fluxes:
            faces[name] = Neumann(0.0)
        elif rng.random() < 0.5:
            faces[name] = Dirichlet(lambda *x: 1.0 + x[0] - 2.0 * x[1])
        else:
            faces[name] = Neumann(float(rng.normal()))
    return faces


def random_case(seed: int, ndim: int) -> tuple[AMRHierarchy, dict]:
    """A mesh with its conditions, a coefficient and sometimes a reaction."""
    mesh = random_mesh(seed, ndim)
    options: dict = {"faces": random_faces(seed, mesh)}
    if seed % 3 == 1:
        options["reaction"] = 3.0
    if seed % 4 == 2:
        options["coefficient"] = 2.5
    return mesh, options


def nested(ndim: int, n: int, levels: int = 3, **options) -> AMRHierarchy:
    """Levels that each cover the middle half of the one below."""
    mesh = AMRHierarchy(base_shape=(n,) * ndim, **options)
    for level in range(1, levels):
        middle = 2 * (n * 2 ** (level - 1) // 2)  # on a node of the level below
        half = 2 * (n // 4)
        mesh.add_patch(level=level, box=((middle - half, middle + half),) * ndim)
    return mesh


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", range(24))
def test_the_operator_is_the_assembled_one(seed: int, ndim: int) -> None:
    mesh, options = random_case(seed, ndim)
    if seed % 3 == 1:  # a reaction that varies
        nodes = CompositeNodes(mesh)
        options["reaction"] = np.random.default_rng(seed).random(nodes.num_nodes)
    solver = NodalPoisson(
        mesh, backend=MultigridBackend(coarsest_unknowns=30), **options
    )
    assert isinstance(solver.solver, StencilMultigrid), why_assembled(solver)
    assembled = NodalPoisson(mesh, **options, backend=ASSEMBLED)
    assert "matrix" not in vars(solver)
    x = np.random.default_rng(seed).standard_normal(solver.free.size)
    expected = assembled.matrix @ x
    found = solver.solver.product(x)
    assert np.abs(found - expected).max() <= 1e-13 * np.abs(expected).max()
    scale = max(np.abs(assembled.constant).max(), 1e-300)
    assert np.abs(solver.constant - assembled.constant).max() <= 1e-13 * scale
    # the matrix that is assembled when asked for, and what is built on it
    assert abs(solver.matrix - assembled.matrix).max() == 0.0
    assert abs(solver.integral_load - assembled.integral_load).max() == 0.0
    assert solver.system.singular == assembled.system.singular


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", range(24))
def test_the_solution_is_that_of_the_lu(seed: int, ndim: int) -> None:
    mesh, options = random_case(seed, ndim)
    small = {"coarsest_unknowns": 30}
    solver = NodalPoisson(mesh, backend=MultigridBackend(**small), **options)
    assembled = NodalPoisson(
        mesh, backend=MultigridBackend(**small, matrix_free=False), **options
    )
    assert isinstance(solver.solver, StencilMultigrid)
    assert isinstance(assembled.solver, CompositeMultigrid)
    source = np.random.default_rng(seed).standard_normal(solver.nodes.num_nodes)
    found, other = solver.solve(source), assembled.solve(source)
    if solver.system.singular:
        volumes = solver.volumes
        assert abs(volumes @ found) <= 1e-9 * (volumes @ np.abs(found))
        # the LU with one node held at zero, for the balanced source
        reference = other
    else:
        reference = NodalPoisson(mesh, backend="lu", **options).solve(source)
    assert np.abs(found - reference).max() <= 1e-8 * np.abs(reference).max()
    assert solver.solver.iterations <= assembled.solver.iterations + 4


def test_any_number_of_threads_gives_the_same_solution() -> None:
    mesh = nested(3, 8)
    source = np.random.default_rng(0).random(CompositeNodes(mesh).num_nodes)
    one, several = (
        NodalPoisson(mesh, backend=MultigridBackend(num_threads=n)).solve(source)
        for n in (1, 4)
    )
    assert np.abs(one - several).max() <= 1e-9 * np.abs(one).max()


def _available() -> list[str]:
    host = stencil_cycle.kernel.host_kernel.kernel
    return [name for name in ("numpy", "cpp") if host.available(name)]


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", range(6))
def test_the_numpy_kernels_give_what_the_compiled_ones_give(
    seed: int, ndim: int
) -> None:
    """The lists of nodes to the entry, the vectors to round-off."""
    mesh, options = random_case(seed, ndim)
    source = np.random.default_rng(seed).standard_normal(CompositeNodes(mesh).num_nodes)
    results = []
    for language in ("numpy", "cpp"):
        if language not in _available():
            pytest.skip("no C++ compiler")
        with xp.kernels.use_host_kernel_implementation(language):
            solver = NodalPoisson(
                mesh,
                backend=MultigridBackend(coarsest_unknowns=30, matrix_free=True),
                **options,
            )
            mine = solver.solver
            assert isinstance(mine, StencilMultigrid)
            x = np.random.default_rng(3).standard_normal(solver.free.size)
            results.append(
                [
                    *mine.levels_of_nodes.arguments[:-1],
                    mine.product(x),
                    mine.cycle(x),
                    solver.solve(source),
                    np.array(mine.iterations),
                ]
            )
    for one, other in zip(*results, strict=True):
        assert one.dtype == other.dtype
        if one.dtype.kind == "i":
            assert np.array_equal(one, other)
        else:
            scale = max(np.abs(one).max(initial=0.0), 1.0)
            assert np.allclose(one, other, rtol=0, atol=1e-10 * scale)


def _emulate_stencil(module: Any, arguments: tuple, block: int = 32) -> None:
    """Run the CUDA version of a stencil kernel on the CPU through cunumpy's emulator."""
    cuda = module.kernel.cuda_kernel
    assert cuda is not None, module.__name__
    instance = cuda.kernel_for(*arguments) if hasattr(cuda, "kernel_for") else cuda
    kernel_testing.emulate_cuda_kernel(instance, *arguments, grid=1, block=block)


def _stencil_solver(seed: int, ndim: int) -> tuple[StencilMultigrid, tuple]:
    """A matrix-free solver and the mesh arguments of its levels."""
    mesh, options = random_case(seed, ndim)
    solver = NodalPoisson(
        mesh,
        backend=MultigridBackend(coarsest_unknowns=30, matrix_free=True),
        **options,
    )
    assert isinstance(solver.solver, StencilMultigrid), why_assembled(solver)
    return solver.solver, solver.solver.levels_of_nodes.arguments


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("seed", [0, 1, 5])
def test_the_emulated_cuda_stencil_kernels_give_what_the_host_ones_give(
    seed: int, ndim: int
) -> None:
    """The CUDA versions in emulation: apply's five modes, the cycle and one CG step."""
    if shutil.which("c++") is None or kernel_testing.emulation_compiler() is None:
        pytest.skip("no C++ compiler")
    solver, args = _stencil_solver(seed, ndim)
    levels = solver.levels_of_nodes
    rng = np.random.default_rng(seed + 10)
    inverse = args[12]
    original_inverse = inverse.copy()

    # the operator and its parts on every system
    for system in range(levels.num_systems):
        size = int(levels._systems[system, 4])
        for what in (0, 1, 2, 3):
            x, out = rng.standard_normal(size), rng.standard_normal(size)
            host = (x.copy(), out.copy())
            device = (x.copy(), out.copy())
            stencil_apply.kernel(*args, system, what, *host)
            expected_inverse = inverse.copy()
            inverse[...] = original_inverse
            _emulate_stencil(stencil_apply, (*args, system, what, *device))
            for a, b in zip(host, device, strict=True):
                scale = max(np.abs(a).max(initial=0.0), 1.0)
                assert np.allclose(b, a, rtol=0, atol=1e-10 * scale), (system, what)
            if what == 1:
                assert np.allclose(inverse, expected_inverse, rtol=0, atol=1e-12)
            inverse[...] = original_inverse
        if system + 1 < levels.num_systems:
            x = rng.standard_normal(size)
            out = rng.standard_normal(int(levels._systems[system + 1, 4]))
            host, device = (x.copy(), out.copy()), (x.copy(), out.copy())
            stencil_apply.kernel(*args, system, 4, *host)
            _emulate_stencil(stencil_apply, (*args, system, 4, *device))
            scale = max(np.abs(host[1]).max(initial=0.0), 1.0)
            assert np.allclose(device[1], host[1], rtol=0, atol=1e-10 * scale)

    # both halves of the V-cycle, in double and single precision
    for kind, tolerance in ((np.float64, 1e-10), (np.float32, 1e-5)):
        xs = rng.standard_normal(levels.vector_size).astype(kind)
        bs = rng.standard_normal(levels.vector_size).astype(kind)
        for up in (0, 1):
            for steps in (1, 2):
                step = np.zeros(levels.size, dtype=kind)
                rest = np.zeros(levels.size, dtype=kind)
                host = (xs.copy(), bs.copy(), step.copy(), rest.copy())
                device = (xs.copy(), bs.copy(), step.copy(), rest.copy())
                stencil_cycle.kernel(*args, up, steps, *INTERVAL, *host)
                _emulate_stencil(stencil_cycle, (*args, up, steps, *INTERVAL, *device))
                for a, b in zip(host, device, strict=True):
                    scale = max(np.abs(a).max(initial=0.0), 1.0)
                    assert np.allclose(b, a, rtol=0, atol=tolerance * scale), (
                        kind,
                        up,
                        steps,
                    )

    # one conjugate-gradient step, with single and double preconditioned residuals
    for z_kind in (np.float64, np.float32):
        for prior in (0.0, 1.5):
            z = rng.standard_normal(levels.size).astype(z_kind)
            direction, image, x, residual = (
                rng.standard_normal(levels.size) for _ in range(4)
            )
            sums = np.array([prior, 0.0, 0.0])
            host = tuple(v.copy() for v in (z, direction, image, x, residual, sums))
            device = tuple(v.copy() for v in (z, direction, image, x, residual, sums))
            scale = 0.25
            stencil_cg.kernel(*args, scale, *host)
            _emulate_stencil(stencil_cg, (*args, scale, *device))
            for name, a, b in zip(
                ("z", "direction", "image", "x", "residual", "sums"),
                host,
                device,
                strict=True,
            ):
                bound = max(np.abs(a).max(initial=0.0), 1.0)
                assert np.allclose(b, a, rtol=0, atol=1e-10 * bound), (
                    z_kind,
                    prior,
                    name,
                )


def test_the_cycle_is_symmetric_and_the_smoother_bounded() -> None:
    mesh = nested(2, 8)
    solver = NodalPoisson(mesh, backend=MultigridBackend(coarsest_unknowns=30))
    size = solver.free.size
    cycle = np.column_stack([solver.solver.cycle(row) for row in np.eye(size)])
    assert np.abs(cycle - cycle.T).max() <= 1e-12 * np.abs(cycle).max()
    # the conjugate gradients see a well-conditioned positive operator
    product = np.linalg.eigvals(cycle @ solver.matrix.toarray()).real
    assert 0.5 < product.min() and product.max() < 1.6


@pytest.mark.parametrize("ndim", [2, 3])
def test_the_bound_of_the_smoother(ndim: int) -> None:
    """The largest eigenvalue of the operator over the smoother's diagonal is at most 2."""
    for seed in range(4):
        mesh, options = random_case(seed, ndim)
        solver = NodalPoisson(
            mesh, backend=MultigridBackend(coarsest_unknowns=30), **options
        )
        # the diagonal of the sum over the cells, then reduced to the unknowns
        cells, _ = solver._operator(solver._cells)
        diagonal = solver.integrated(cells.diagonal())
        scaled = scipy.sparse.diags(1.0 / diagonal) @ solver.stiffness
        x = np.random.default_rng(seed).random(solver.free.size)
        for _ in range(200):
            x = scaled @ x
            x /= np.linalg.norm(x)
        assert x @ (scaled @ x) / (x @ x) <= INTERVAL[1] * (1.0 + 1e-10)


# Edges ------------------------------------------------------------------------------#
@pytest.mark.parametrize("ndim", [2, 3])
def test_one_level_and_an_odd_base(ndim: int) -> None:
    """One level that cannot be halved is solved directly, a larger one by its own cycle."""
    for n, stencil in ((9, False), (12, True), (18, True)):
        mesh = AMRHierarchy(base_shape=(n,) * ndim)
        solver = NodalPoisson(mesh, backend=MultigridBackend(coarsest_unknowns=60))
        assert isinstance(solver.solver, StencilMultigrid) is stencil
        if not stencil:
            assert why_assembled(solver) == "one level is solved directly"
        source = np.random.default_rng(n).random(solver.nodes.num_nodes)
        expected = NodalPoisson(mesh, backend="lu").solve(source)
        assert np.abs(solver.solve(source) - expected).max() <= 1e-8 * expected.max()
    # patches on a base level with an odd number of cells, too large for the LU
    mesh = nested(ndim, 7 if ndim == 3 else 21, levels=2)
    solver = NodalPoisson(mesh, backend=MultigridBackend(coarsest_unknowns=60))
    assert isinstance(solver.solver, StencilMultigrid)
    assert solver.solver.num_levels == 2
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    expected = NodalPoisson(mesh, backend="lu").solve(source)
    assert np.abs(solver.solve(source) - expected).max() <= 1e-8 * expected.max()


@pytest.mark.parametrize("ndim", [2, 3])
def test_patches_on_the_walls_and_across_the_seam(ndim: int) -> None:
    periodic = (True,) + (False,) * (ndim - 1)
    mesh = AMRHierarchy(base_shape=(8,) * ndim, periodic=periodic)
    rest = ((0, 8),) * (ndim - 1)
    mesh.add_patch(level=1, box=((0, 4), *rest))
    mesh.add_patch(level=1, box=((12, 16), *rest))
    mesh.add_patch(level=2, box=((0, 4),) + ((0, 8),) * (ndim - 1))
    mesh.add_patch(level=2, box=((28, 32),) + ((0, 8),) * (ndim - 1))
    solver = NodalPoisson(mesh, backend="multigrid")
    assembled = NodalPoisson(mesh, backend="lu")
    assert isinstance(solver.solver, StencilMultigrid)
    x = np.random.default_rng(0).random(solver.free.size)
    expected = assembled.matrix @ x
    error = np.abs(solver.solver.product(x) - expected).max()
    assert error <= 1e-13 * np.abs(expected).max()
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    expected = assembled.solve(source)
    assert np.abs(solver.solve(source) - expected).max() <= 1e-8 * expected.max()


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("periodic", [True, False])
def test_a_null_space(ndim: int, periodic: bool) -> None:
    """The solution of zero mean for the balanced source, as the assembled one gives."""
    mesh = nested(ndim, 8, periodic=(periodic,) * ndim)
    faces = (
        {}
        if periodic
        else {
            f"{axis}_{side}": Neumann(0.0)
            for axis in "xyz"[:ndim]
            for side in ("lower", "upper")
        }
    )
    solver = NodalPoisson(mesh, faces=faces, backend="multigrid")
    assembled = NodalPoisson(mesh, faces=faces, backend=ASSEMBLED)
    assert solver.solver.singular
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    found, expected = solver.solve(source), assembled.solve(source)
    assert np.abs(found - expected).max() <= 1e-8 * np.abs(expected).max()
    assert abs(solver.volumes @ found) <= 1e-12
    # a reaction takes the null space away, and gives it back
    solver.set_reaction(2.0)
    assert not solver.solver.singular
    one = solver.solve(np.ones(solver.nodes.num_nodes))
    assert np.allclose(one, 0.5, rtol=0, atol=1e-8)
    solver.set_reaction(None)
    assert (
        np.abs(solver.solve(source) - expected).max() <= 1e-8 * np.abs(expected).max()
    )


@pytest.mark.parametrize("reaction", [1e-6, 1.0, 1e5])
def test_a_reaction(reaction: float) -> None:
    mesh = nested(2, 12)
    values = reaction * (1.0 + CompositeNodes(mesh).coordinates[:, 0])
    solver = NodalPoisson(mesh, reaction=values, backend="multigrid")
    expected = NodalPoisson(mesh, reaction=values, backend="lu")
    assert isinstance(solver.solver, StencilMultigrid)
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    reference = expected.solve(source)
    assert np.abs(solver.solve(source) - reference).max() <= 1e-8 * reference.max()
    assert solver.solver.iterations <= 12


def test_a_negative_reaction_is_assembled() -> None:
    mesh = nested(2, 12)
    solver = NodalPoisson(mesh, backend="multigrid")
    solver.set_reaction(-1.0)
    assert isinstance(solver.solver, CompositeMultigrid)
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    expected = NodalPoisson(mesh, reaction=-1.0).solve(source)
    assert np.abs(solver.solve(source) - expected).max() <= 1e-8 * expected.max()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_source_that_is_not_finite_leaves_no_trace(bad: float) -> None:
    solver = NodalPoisson(nested(2, 12), backend="multigrid")
    source = np.ones(solver.nodes.num_nodes)
    expected = solver.solve(source)
    wrong = source.copy()
    wrong[solver.free[7]] = bad
    with np.errstate(all="ignore"), pytest.raises(RuntimeError, match="converge"):
        solver.solve(wrong)
    assert np.array_equal(solver.solve(source), expected)


@pytest.mark.parametrize("scale", [1e-120, 1e-30, 1e30, 1e120])
def test_sources_of_any_size(scale: float) -> None:
    """The cycle in single precision never overflows."""
    solver = NodalPoisson(nested(2, 12), backend="multigrid")
    assert solver.solver.vector_type is np.float32
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    expected = solver.solve(source)
    found = solver.solve(scale * source) / scale
    assert np.allclose(found, expected, rtol=0, atol=1e-9 * expected.max())
    assert not solver.solve(0.0 * source).any()


def test_complex_and_single_precision_sources() -> None:
    """A complex source is refused or loses its part as in every backend; float32 is taken."""
    mesh = nested(2, 12)
    solver = NodalPoisson(mesh, backend="multigrid")
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    expected = solver.solve(source.astype(np.float32).astype(float))
    found = solver.solve(source.astype(np.float32))
    assert found.dtype == np.float64
    assert np.array_equal(found, expected)

    def outcome(some: NodalPoisson) -> object:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
                return some.solve(source * (1.0 + 1.0j))
        except (TypeError, ValueError) as error:
            return type(error)

    mine, other = outcome(solver), outcome(NodalPoisson(mesh, backend=ASSEMBLED))
    if isinstance(other, type):
        assert mine is other
    else:
        assert np.allclose(mine, other, rtol=0, atol=1e-8)


DEVICE = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing

from patchwork import NodalPoisson
from patchwork.solvers.stencil_multigrid import StencilMultigrid
from patchwork.tests.unit.test_stencil_multigrid import nested

solver = NodalPoisson(nested(2, 12), backend="multigrid")
source = np.random.default_rng(1).random(solver.nodes.num_nodes)
host = solver.solve(source)
assert isinstance(solver.solver, StencilMultigrid)
assert "matrix" not in vars(solver)
with kernel_testing.fake_cupy_session(), \\
        xp.kernels.use_device_kernel_implementation("cuda"):
    device = solver.solve(xp.asarray(source))
    assert xp.is_gpu(device)
    assert np.allclose(xp.to_numpy(device), host, rtol=0, atol=1e-8 * abs(host).max())
    assert solver.solver.iterations > 0
"""


@pytest.mark.skipif(shutil.which("c++") is None, reason="no C++ compiler")
def test_a_source_on_the_device_takes_the_assembled_path() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(DEVICE, timeout=900)


def test_a_solver_rebuilt_after_a_regrid() -> None:
    """The solver of the new mesh is a fresh one; the one of the old mesh still solves."""
    old = nested(2, 16, levels=2)
    options = {"faces": {"x_lower": Dirichlet(1.0), "y_upper": Neumann(2.0)}}
    first = NodalPoisson(old, backend="multigrid", reaction=1.0, **options)
    source = np.ones(first.nodes.num_nodes)
    before = first.solve(source)
    mesh = AMRHierarchy(base_shape=(16, 16))
    mesh.add_patch(level=1, box=((4, 16), (8, 24)))
    second = first.rebuild(mesh)
    fresh = NodalPoisson(mesh, backend="multigrid", reaction=1.0, **options)
    assert isinstance(second.solver, StencilMultigrid)
    ones = np.ones(second.nodes.num_nodes)
    assert np.allclose(second.solve(ones), fresh.solve(ones), rtol=0, atol=1e-9)
    assert abs(second.matrix - fresh.matrix).max() == 0.0
    assert np.array_equal(first.solve(source), before)
    # the same layout: the setup is shared, the state is not
    third = first.rebuild(nested(2, 16, levels=2))
    third.set_reaction(None)
    assert np.array_equal(first.solve(source), before)
    assert not np.allclose(third.solve(source), before, rtol=0, atol=1e-6)
    # from an assembled solver to one without matrices and back
    bodyless = NodalPoisson(old, backend=ASSEMBLED).rebuild(mesh, backend="multigrid")
    assert isinstance(bodyless.solver, StencilMultigrid)
    back = bodyless.rebuild(old, backend=ASSEMBLED)
    assert isinstance(back.solver, CompositeMultigrid)
    assert np.allclose(back.solve(source), NodalPoisson(old).solve(source), atol=1e-9)


def test_new_coefficients() -> None:
    mesh = nested(2, 12)
    solver = NodalPoisson(mesh, backend="multigrid")
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    one = solver.solve(source)
    solver.set_coefficient(4.0)
    assert isinstance(solver.solver, StencilMultigrid)
    assert np.allclose(solver.solve(source), one / 4.0, rtol=0, atol=1e-9)
    varying = 1.0 + solver.nodes.cell_centers[:, 0]
    solver.set_coefficient(varying)
    assert isinstance(solver.solver, CompositeMultigrid)
    expected = NodalPoisson(mesh, coefficient=varying).solve(source)
    assert np.allclose(solver.solve(source), expected, rtol=0, atol=1e-9)
    solver.set_coefficient(None)
    assert isinstance(solver.solver, StencilMultigrid)
    assert np.allclose(solver.solve(source), one, rtol=0, atol=1e-12)
    solver.close()
    assert np.allclose(solver.solve(source), one, rtol=0, atol=1e-12)


def test_what_needs_the_matrix() -> None:
    """The assembled multigrid behind the ``update_*`` methods, and the linear operator."""
    mesh = nested(2, 12)
    solver = NodalPoisson(mesh, backend="multigrid")
    mine, matrix = solver.solver, NodalPoisson(mesh).matrix
    b = np.random.default_rng(2).random(solver.free.size)
    assert abs(mine.matrix - matrix).max() == 0.0
    assert len(mine.levels) == mine.num_levels - 1  # those above the coarsest
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        _ = mine.nothing
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        _ = solver.nothing
    found, info = scipy.sparse.linalg.cg(matrix, b, rtol=1e-10, M=mine.preconditioner)
    assert info == 0
    assert np.allclose(matrix @ found, b, rtol=0, atol=1e-7)
    # a new operator on the same unknowns
    other = mine.copied()
    weights = np.full(solver.nodes.num_nodes, 3.0)
    mine.update_reaction(weights)
    filled = solver.nodes.reduction[:, solver.free]
    shifted = matrix + filled.T @ scipy.sparse.diags(weights) @ filled
    assert np.allclose(shifted @ mine.solve(b), b, rtol=0, atol=1e-7)
    mine.update_operator(2.0 * matrix)
    assert np.allclose(2.0 * matrix @ mine.solve(b), b, rtol=0, atol=1e-7)
    mine.update_diagonal(shifted.diagonal())
    assert np.allclose(matrix @ other.solve(b), b, rtol=0, atol=1e-7)


def test_too_few_iterations() -> None:
    backend = MultigridBackend(max_iterations=2)
    solver = NodalPoisson(nested(2, 12), backend=backend)
    with pytest.raises(RuntimeError, match="did not converge in 2 iterations"):
        solver.solve(np.ones(solver.nodes.num_nodes))


def test_a_warm_start() -> None:
    mesh = nested(2, 12)
    solver = NodalPoisson(mesh, backend=MultigridBackend(warm_start=2))
    source = np.random.default_rng(1).random(solver.nodes.num_nodes)
    solver.solve(source)
    first = solver.solver.iterations
    expected = NodalPoisson(mesh).solve(1.001 * source)
    found = solver.solve(1.001 * source)
    assert solver.solver.iterations < first
    assert np.abs(found - expected).max() <= 1e-8 * expected.max()


@pytest.mark.parametrize(("ndim", "n"), [(2, 48), (3, 16)])
def test_auto_takes_the_stencil_multigrid_on_one_refined_mesh(
    ndim: int, n: int
) -> None:
    """A large refined Cartesian mesh is matrix-free on one rank; small and varying ones are not."""
    mesh = AMRHierarchy(base_shape=(n,) * ndim)
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2),) * ndim)
    solver = NodalPoisson(mesh, backend="auto")
    assert solver.free.size > 2000
    assert isinstance(solver.solver, StencilMultigrid)
    assert "matrix-free" in solver.backend.reason
    source = np.random.default_rng(1).standard_normal(solver.nodes.num_nodes)
    expected = NodalPoisson(mesh, backend="lu").solve(source)
    assert np.allclose(solver.solve(source), expected, atol=1e-8 * abs(expected).max())
    old = NodalPoisson(mesh, backend="distributed-multigrid").solve(source)
    assert np.allclose(solver.solve(source), old, atol=1e-8 * abs(old).max())
    small = AMRHierarchy(base_shape=(8, 8))
    small.add_patch(level=1, box=((4, 12), (4, 12)))
    assert not isinstance(NodalPoisson(small, backend="auto").solver, StencilMultigrid)
    cells = CompositeNodes(mesh).cell_centers.shape[0]
    varying = NodalPoisson(
        mesh, backend="auto", coefficient=np.linspace(1.0, 2.0, cells)
    )
    assert not isinstance(varying.solver, StencilMultigrid)


def test_what_is_assembled() -> None:
    """The cases without a stencil keep the matrix, and say why."""
    mesh = nested(2, 12)
    cells = CompositeNodes(mesh).cell_centers.shape[0]
    body = EmbeddedDirichlet(lambda x: np.hypot(x[0] - 0.5, x[1] - 0.5) < 0.2, 1.0)
    cases = {
        "takes a matrix": {"backend": "lu"},
        "Gauss-Seidel": {"backend": MultigridBackend(smoother="gauss-seidel")},
        "lumped": {"mass": "consistent"},
        "bodies": {"embedded": (body,)},
        "varies": {"coefficient": np.linspace(1.0, 2.0, cells)},
        "negative": {"reaction": -1.0},
    }
    for reason, options in cases.items():
        solver = NodalPoisson(mesh, **{"backend": "multigrid", **options})
        assert reason in str(why_assembled(solver))
        assert not isinstance(solver.solver, StencilMultigrid)
        assert "matrix" in vars(solver)
    pinned = NodalPoisson(mesh, pinned=[40], backend="multigrid")
    assert "pinned" in str(why_assembled(pinned))
    line = NodalPoisson(nested(1, 64), backend="multigrid")
    assert "line" in str(why_assembled(line))
    four = AMRHierarchy(base_shape=(16, 16), refinement_ratio=4)
    four.add_patch(level=1, box=((16, 32), (16, 32)))
    assert "by two" in str(why_assembled(NodalPoisson(four, backend="multigrid")))
    assert repr(ASSEMBLED).endswith("matrix_free=False)")


def test_no_unknowns() -> None:
    """Every node of the mesh on a prescribed wall."""
    mesh = AMRHierarchy(base_shape=(1, 1))
    solver = NodalPoisson(mesh, faces={"x_lower": Dirichlet(2.0)}, backend="multigrid")
    assert solver.solver is None
    assert solver.solve(np.ones(4)).max() == 2.0


JOB = Path(__file__).with_name("_mpi_stencil_multigrid_job.py")


@pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
def test_every_rank_has_the_solution() -> None:
    env = {"OMP_NUM_THREADS": "1", **os.environ}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [
            "timeout", "-k", "5", "100", "mpirun", "-n", "2", "--oversubscribe",
            sys.executable, str(JOB),
        ],
        capture_output=True, text=True, timeout=120, env=env, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout + result.stderr
    assert "MPI_JOB_OK" in result.stdout


def test_without_a_compiler_the_matrices_are_the_default() -> None:
    with xp.kernels.use_host_kernel_implementation("numpy"):
        solver = NodalPoisson(nested(2, 12), backend="multigrid")
        assert isinstance(solver.solver, CompositeMultigrid)
        assert "compiler" in str(why_assembled(solver))
