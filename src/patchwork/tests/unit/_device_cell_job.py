"""The multigrid solve of `CellOperator` on the device against the host's, one rank.

`main` runs on whatever device CuPy has: ``test_device.py`` calls it on the fake CuPy with
every launch emulated, and ``CUNUMPY_BACKEND=cupy python -m
patchwork.tests.unit._device_cell_job`` on a real GPU.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable
from importlib.util import find_spec
from typing import Any

import cunumpy as xp
import numpy as np
from cunumpy.profiling import count_transfers
from simgeometry import Circle

from patchwork import (
    AMRHierarchy,
    CellOperator,
    CutCellGeometry,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedFloating,
    Neumann,
)
from patchwork.solvers import multigrid
from patchwork.solvers.cell_fast import CompiledCellSolver
from patchwork.solvers.cell_operator import CellMultigrid, CellMultigridBackend
from patchwork.solvers.device_krylov import FIRST_VECTORS, Basis, gmres_cycle

#: Largest difference from the host, relative to the largest value.
TOLERANCE = 1e-8
#: The same for one V-cycle, which differs by round-off only.
CYCLE_TOLERANCE = 1e-11


def mesh_of(ndim: int, levels: int = 2, n: int | None = None) -> AMRHierarchy:
    """A refined box of 16 (3D: 8) base cells per axis."""
    n = n or (8 if ndim == 3 else 16)
    mesh = AMRHierarchy(base_shape=(n,) * ndim)
    lo, hi = 0, n
    for level in range(1, levels):
        quarter = (hi - lo) // 4
        lo, hi = 2 * (lo + quarter), 2 * (hi - quarter)
        mesh.add_patch(level=level, box=((lo, hi),) * ndim)
    return mesh


def varying(*x: np.ndarray) -> np.ndarray:
    """A diffusion between 0.5 and 1.5."""
    return 1.0 + 0.5 * np.sin(2.0 * np.pi * x[0]) * np.cos(np.pi * x[-1])


def operator_of(mesh: AMRHierarchy, **options: Any) -> CellOperator:
    """The general operator with a cycle of several levels."""
    backend = CellMultigridBackend(
        coarsest_unknowns=options.pop("coarsest", 5),
        smoothing_steps=options.pop("steps", 1),
    )
    return CellOperator(mesh, **{"diffusion": varying, "backend": backend, **options})


def source_of(operator: CellOperator, seed: int = 3) -> np.ndarray:
    """A random value in every cell."""
    return np.random.default_rng(seed).standard_normal(operator.cells.num_cells)


def close_to(device: Any, host: np.ndarray, what: Any, tolerance=TOLERANCE) -> None:
    """``device`` is a CuPy array with the values of ``host``."""
    assert xp.is_gpu(device), what
    difference = abs(xp.to_numpy(device) - host).max()
    assert difference <= tolerance * abs(host).max(), (what, difference)


def compare(operator: CellOperator, what: Any, same_levels: bool = True) -> None:
    """The same V-cycle, iterations (one apart at most) and solution."""
    f = source_of(operator)
    host = operator.solve(f)
    iterations = operator.iterations
    device = operator.solve(xp.to_cupy(f))
    close_to(device, host, what)
    if not same_levels:
        return
    assert abs(operator.iterations - iterations) <= 1, (what, operator.iterations)
    cycle = operator.solver.vcycle
    b = np.random.default_rng(5).standard_normal(cycle.levels[0].matrix.shape[0])
    close_to(cycle.cycle(xp.to_cupy(b)), cycle.cycle(b), what, CYCLE_TOLERANCE)


def raises(
    error: type[Exception],
    text: str,
    operator: CellOperator,
    *source: Any,
    **given: Any,
) -> None:
    """The solve raises ``error`` with ``text`` in its message."""
    try:
        operator.solve(*source, **given)
    except error as raised:
        assert text in str(raised), raised
    else:
        raise AssertionError(f"no {error.__name__} with {text!r}")


def grid() -> int:
    """Dimensions, levels, kinds of coarse-fine faces and smoothing steps."""
    cases = 0
    for ndim, levels, faces, steps in itertools.product(
        (1, 2, 3), (1, 2, 3), ("conservative", "symmetric"), (1, 2)
    ):
        operator = operator_of(
            mesh_of(ndim, levels), coarse_fine=faces, steps=steps, reaction=0.5
        )
        assert type(operator.solver) is CellMultigrid
        assert operator.solver.vcycle.num_levels > 1
        compare(operator, (ndim, levels, faces, steps))
        assert operator.solver.vcycle._device_cycle is not None
        cases += 1
    return cases


def krylov() -> None:
    """The GMRES cycle alone: the smallest residual, a growing basis, breakdowns."""
    n = 40
    random = np.random.default_rng(2)
    well = np.eye(n) + 0.8 * random.standard_normal((n, n)) / np.sqrt(n)
    b = random.standard_normal(n)
    size = float(np.linalg.norm(b))

    def cycle(a: np.ndarray, right: np.ndarray, steps: int, target: float = 0.0):
        device, estimates = xp.to_cupy(a), []
        y = gmres_cycle(
            lambda x: device @ x,
            xp.to_cupy(right),
            float(np.linalg.norm(right)),
            target,
            steps,
            basis,
            estimates.append,
        )
        return y if y is None else xp.to_numpy(y), estimates

    basis = Basis()
    # the second one loses the orthogonality in a single pass of Gram--Schmidt
    stiff = np.diag(np.logspace(0.0, -9.0, n))
    for matrix, steps in ((well, 1), (well, 5), (well, FIRST_VECTORS + 9), (stiff, 20)):
        y, estimates = cycle(matrix, b, steps)
        assert len(estimates) == steps
        space = b[:, None] / size  # orthogonal again after every vector
        for _ in range(steps - 1):
            more = np.column_stack((space, matrix @ space[:, -1]))
            space = np.linalg.qr(more)[0]
        best = np.linalg.norm(
            b - matrix @ space @ np.linalg.lstsq(matrix @ space, b, rcond=None)[0]
        )
        left = np.linalg.norm(b - matrix @ y)
        assert abs(left - best) <= 1e-9 * size, (steps, left, best)
        assert abs(estimates[-1] - left) <= 1e-9 * size, (steps, estimates[-1], left)
    # it ends at the target
    y, estimates = cycle(well, b, n, 1e-3 * size)
    assert estimates[-1] <= 1e-3 * size < estimates[-2]
    # an eigenvector: solved by one step, with no second direction
    y, estimates = cycle(2.0 * np.eye(n), b, 5)
    assert len(estimates) == 1 and np.allclose(y, 0.5 * b, rtol=1e-14)
    # three eigenvalues: three steps, then only rounding error is left
    values = np.resize([1.0, 2.0, 5.0], n)
    y, estimates = cycle(np.diag(values), b, 9)
    assert len(estimates) == 3 and np.allclose(y, b / values, rtol=1e-12), estimates
    # no direction at all, and values that are not finite
    y, estimates = cycle(np.zeros((n, n)), b, 5)
    assert not estimates and not y.any()
    assert cycle(np.full((n, n), np.inf), b, 5)[0] is None


def jumps() -> None:
    """Coefficients whose rounding error is above ``rtol``, and restarts."""

    def jump(*x: np.ndarray) -> np.ndarray:
        return np.where((x[0] < 0.4) & (x[1] < 0.6), 1e9, 1.0)

    operator = operator_of(mesh_of(2, 3), diffusion=jump)
    f = source_of(operator)
    close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), "jumps", 1e-6)
    assert operator.solver.last_residual > operator.solver.rtol


def no_copies() -> None:
    """A second solve copies no array and leaves the first solution alone."""
    for faces in ("conservative", "symmetric"):
        operator = operator_of(mesh_of(2, 3), coarse_fine=faces)
        first = operator.solve(xp.to_cupy(source_of(operator, 1)))
        kept, other = xp.to_numpy(first).copy(), xp.to_cupy(source_of(operator, 2))
        with count_transfers() as transfers:
            second = operator.solve(other)
        sizes = [event.nbytes for event in transfers.events if event.kind != "sync"]
        # the coefficients of the orthogonalization and of the combination
        assert max(sizes, default=0) <= 8 * (operator.iterations + 2), sizes
        assert len(transfers.events) <= 3 * operator.iterations + 5, transfers.events
        assert np.array_equal(xp.to_numpy(first), kept)
        assert not np.array_equal(xp.to_numpy(second), kept)


def sources() -> None:
    """Zeros, NaN, extreme sizes, other types and shapes, integrated sources."""
    for faces in ("conservative", "symmetric"):
        operator = operator_of(mesh_of(2), coarse_fine=faces)
        f = source_of(operator)
        assert not xp.to_numpy(operator.solve(xp.to_cupy(0.0 * f))).any()
        assert operator.iterations == 0
        host = operator.solve(f)
        for factor in (1e-250, 1e250):
            close_to(operator.solve(xp.to_cupy(f * factor)), host * factor, factor)
        load = f * operator.cells.volumes
        close_to(operator.solve(integrated=xp.to_cupy(load)), host, "integrated")
        single = f.astype(np.float32)
        close_to(operator.solve(xp.to_cupy(single)), operator.solve(single), "float32")
        close_to(operator.solve(xp.to_cupy(np.array(2.0))), operator.solve(2.0), "0-d")
        wrong = f.copy()
        wrong[7] = np.nan
        for value in (wrong, xp.to_cupy(wrong)):
            raises(RuntimeError, "the multigrid", operator, value)
        close_to(operator.solve(xp.to_cupy(f)), host, "after NaN")
        short = xp.to_cupy(f[:-1])
        raises(ValueError, "", operator, short)
        raises(ValueError, "expected values on the", operator, integrated=short)
        both = "either a source or an integrated"
        raises(ValueError, both, operator, xp.to_cupy(f), integrated=xp.to_cupy(f))
        operator.solve(xp.to_cupy(f), "u")
        close_to(xp.to_cupy(operator.cells.from_patches("u")), host, "field")


def bodies() -> None:
    """Fixed and floating bodies, prescribed values and gradients at the faces."""

    def disc(centre: float) -> Callable[[np.ndarray], np.ndarray]:
        return lambda x: ((x - centre) ** 2).sum(axis=0) < 0.12**2

    faces = {"x_lower": Dirichlet(2.0), "x_upper": Neumann(0.7)}
    embedded = (
        EmbeddedDirichlet(disc(0.3), 3.0),
        EmbeddedFloating(disc(0.7), 0.4),
    )
    for ndim in (2, 3):
        for chosen in (embedded, embedded[:1], embedded[1:], embedded[::-1]):
            for kind in ("conservative", "symmetric"):
                mesh = mesh_of(ndim, n=16)
                operator = operator_of(
                    mesh, faces=faces, embedded=chosen, coarse_fine=kind
                )
                compare(operator, (ndim, len(chosen), kind))
                operator.set_conditions(body_values=[-1.5] * len(chosen))
                compare(operator, "new values of the bodies")


def changes(compiled: bool) -> None:
    """New coefficients and conditions reach the device; a rebuilt operator is its own."""

    def fresh(**options: Any) -> CellOperator:
        if not compiled:
            return operator_of(mesh_of(2, 3), reaction=1.0, **options)
        backend = CellMultigridBackend()
        operator = CellOperator(
            mesh_of(2, 2, 64),
            diffusion=varying,
            reaction=1.0,
            backend=backend,
            **options,
        )
        assert type(operator.solver) is CompiledCellSolver
        return operator

    steps: tuple[tuple[str, Callable[[CellOperator], Any]], ...] = (
        ("diffusion", lambda op: op.set_diffusion(lambda *x: 2.0 + x[0])),
        ("reaction", lambda op: op.set_reaction(50.0)),
        ("value", lambda op: op.set_conditions({"x_lower": Dirichlet(4.0)})),
        ("kind", lambda op: op.set_conditions({"y_upper": Neumann(0.3)})),
        ("close", lambda op: op.close()),
    )
    operator = fresh()
    f = source_of(operator)
    compare(operator, "before", not compiled)
    for name, change in steps:
        copied = operator.rebuild(operator.cells.hierarchy)
        old = operator.solve(f)
        change(operator)
        compare(operator, (name, compiled), not compiled)
        close_to(copied.solve(xp.to_cupy(f)), old, ("the copy", name, compiled))
    # two changes at once
    operator.set_diffusion(1.5)
    operator.set_reaction(2.0)
    compare(operator, ("two", compiled), not compiled)
    if compiled:
        # the host stays with the compiled solver, and its result
        assert type(operator.solver) is CompiledCellSolver
        alone = fresh()
        before = alone.solve(f)
        general = alone.solve(xp.to_cupy(f))
        close_to(general, before, "compiled")
        assert alone._beside is not None
        assert np.array_equal(alone.solve(f), before)
        assert type(alone.solver) is CompiledCellSolver
        made = alone._beside[0]
        alone.solve(xp.to_cupy(f))
        alone.set_conditions({"x_lower": Dirichlet(1.0)})
        alone.solve(xp.to_cupy(f))
        assert alone._beside[0] is made  # not assembled again


def automatic() -> None:
    """``"auto"`` leaves its LU for the multigrid at a CuPy source, and keeps to it."""

    def disc(x: np.ndarray) -> np.ndarray:
        return ((x - 0.3) ** 2).sum(axis=0) < 0.1**2

    def mesh_with(corner: int) -> AMRHierarchy:
        mesh = AMRHierarchy(base_shape=(80, 80))
        mesh.add_patch(level=1, box=((16, 48), (16, 48)))
        mesh.add_patch(level=1, box=((corner, corner + 16),) * 2)
        return mesh

    options: dict[str, Any] = {
        "diffusion": varying,
        "reaction": lambda x, y: 1.0 + x,
        "embedded": (EmbeddedDirichlet(disc, 3.0),),
    }
    operator = CellOperator(mesh_with(80), **options)
    f = source_of(operator)

    def check(tested: CellOperator, what: str) -> None:
        reference = CellOperator(tested.cells.hierarchy, backend="lu", **options)
        source = source_of(tested)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            device = tested.solve(xp.to_cupy(source))
        close_to(device, reference.solve(source), what)
        assert type(tested.solver) is CellMultigrid, what
        assert tested.last_solve == "iterative" and tested._factorization is None, what

    assert operator._is_lu(operator._chosen_backend)
    assert operator._factorization is None
    check(operator, "after a new operator")
    solver = operator.solver
    options["diffusion"] = 2.0
    operator.set_diffusion(2.0)
    check(operator, "after a new diffusion")
    assert operator.solver is solver
    close_to(xp.to_cupy(operator.solve(f)), operator.solve(f), "a host source")
    moved = operator.rebuild(mesh_with(112))
    assert type(moved.solver) is CellMultigrid
    assert 0 < moved.assembled_rows < moved.cells.num_cells
    check(moved, "after a moved patch")
    # an operator that a host source has factorized drops the factors
    host = CellOperator(mesh_with(80), **options)
    host.solve(f)
    assert host._factorization is not None
    check(host, "after a host source")
    # and the LU is final once the multigrid failed
    host.solver.max_iterations = 1
    expected = CellOperator(host.cells.hierarchy, backend="lu", **options).solve(f)
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            close_to(host.solve(xp.to_cupy(f)), expected, "after a failure")
        assert any("on the host" in str(w.message) for w in caught)
        assert host._factorization is not None and host.last_solve == "direct"
    # complex prescribed values stay with the host and its LU
    values = {**options, "faces": {"x_lower": Dirichlet(1.0 + 1.0j)}}
    kept = CellOperator(mesh_with(80), **values)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        close_to(kept.solve(xp.to_cupy(f)), kept.solve(f), "complex values")
    assert kept._is_lu(kept._chosen_backend) and kept._factorization is not None


def indefinite() -> None:
    """``"auto"`` leaves a multigrid that breaks down on the device, ``"multigrid"`` raises."""
    # the compiled solver takes -60, the general multigrid beside it does not
    for reaction, compiled in ((-60.0, True), (-1000.0, False)):
        operator = CellOperator(mesh_of(2, 1, 100), reaction=reaction)
        assert type(operator.solver) is CompiledCellSolver
        f = source_of(operator)
        host = CellOperator(mesh_of(2, 1, 100), reaction=reaction, backend="lu")
        expected = host.solve(f)
        wrong = f.copy()
        wrong[7] = np.nan
        raises(RuntimeError, "the multigrid", operator, xp.to_cupy(wrong))
        for _ in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                close_to(operator.solve(xp.to_cupy(f)), expected, reaction)
            assert any("on the host" in str(w.message) for w in caught)
        assert operator._fast_mode == compiled
        close_to(xp.to_cupy(operator.solve(f)), expected, "a host source")
    given = operator_of(
        mesh_of(2, 1, 32), diffusion=1.0, reaction=-1000.0, coarsest=2000
    )
    f = source_of(given)
    raises(RuntimeError, "broke down", given, xp.to_cupy(f))


def counted() -> None:
    """After the LU taken by the count, a CuPy source brings the compiled solver back."""
    operator = CellOperator(mesh_of(2, 1, 100), diffusion=1.0, reaction=1.0)
    f = source_of(operator)
    expected = operator.solve(f)
    operator._lu_saving = 1.0e9
    close_to(xp.to_cupy(operator.solve(f)), expected, "the LU")
    assert operator.last_solve == "direct" and not operator._fast_mode
    close_to(operator.solve(xp.to_cupy(f)), expected, "a CuPy source after the LU")
    assert type(operator.solver) is CompiledCellSolver
    operator._lu_saving = 1.0e9  # not beside the multigrid of the CuPy sources
    close_to(xp.to_cupy(operator.solve(f)), expected, "a host source")
    assert operator._fast_mode


def cancelled() -> None:
    """A diagonal that the reaction cancels: the multigrid has none, the host's LU solves."""
    options = {"faces": {"y_upper": Neumann(0.0)}}
    # at 88 the double diagonal is zero, the single one is not
    for n, share in ((100, 1.0), (100, 1.0 + 1e-7), (88, 1.0)):
        options["reaction"] = -4.0 * n**2 * share
        operator = CellOperator(mesh_of(2, 1, n), **options)
        f = source_of(operator)
        expected = CellOperator(mesh_of(2, 1, n), backend="lu", **options).solve(f)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            close_to(operator.solve(xp.to_cupy(f)), expected, (n, share))
        assert any("on the host" in str(w.message) for w in caught)


def coarsest() -> None:
    """More levels than on the host below a large coarsest one, or none."""
    limit, multigrid.DENSE_COARSEST = multigrid.DENSE_COARSEST, 100
    from patchwork.solvers import cell_operator

    kept = cell_operator.DENSE_COARSEST, cell_operator.COARSEST_UNKNOWNS
    cell_operator.DENSE_COARSEST, cell_operator.COARSEST_UNKNOWNS = 100, 30
    try:
        for levels, bodies_ in itertools.product((1, 2, 3), (False, True)):
            embedded = (
                (EmbeddedFloating(lambda x: (abs(x - 0.4) < 0.1).all(axis=0), 1.0),)
                if bodies_
                else ()
            )
            operator = operator_of(
                mesh_of(2, levels, 32), coarsest=65536, embedded=embedded
            )
            f = source_of(operator)
            host = operator.solve(f)
            close_to(operator.solve(xp.to_cupy(f)), host, ("deep", levels))
            deep = operator.solver._deep
            assert deep.num_levels > operator.solver.vcycle.num_levels
            copied = operator.rebuild(operator.cells.hierarchy)
            operator.set_reaction(30.0)
            new = operator.solve(f)
            close_to(operator.solve(xp.to_cupy(f)), new, ("deep, new", levels))
            assert operator.solver._deep is not deep
            close_to(copied.solve(xp.to_cupy(f)), host, ("deep, copy", levels))
        # an odd number of cells cannot be coarsened: the LU of the host
        operator = operator_of(mesh_of(2, 2, 20), coarsest=65536)
        cell_operator.COARSEST_UNKNOWNS = 10**6
        f = source_of(operator)
        close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), "no more levels")
        assert operator.solver._deep is None
    finally:
        multigrid.DENSE_COARSEST = limit
        cell_operator.DENSE_COARSEST, cell_operator.COARSEST_UNKNOWNS = kept


def on_the_host() -> None:
    """What the device does not solve: the host does, and the result is copied."""
    mesh = mesh_of(2)
    for backend, warned in (("auto", 1), ("lu", 0)):
        operator = CellOperator(mesh, diffusion=varying, backend=backend)
        f = source_of(operator)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            device = operator.solve(xp.to_cupy(f))
        assert len([w for w in caught if "on the host" in str(w.message)]) == warned
        close_to(device, operator.solve(f), backend)
    operator = operator_of(mesh, reaction=1.0 + 2.0j)
    close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), "complex operator")
    operator = operator_of(mesh)
    f = f + 1j * source_of(operator, 9)
    close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), "complex source")
    operator = operator_of(mesh, faces={"x_lower": Dirichlet(1.0 + 1.0j)})
    f = np.real(f)
    close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), "complex values")
    if find_spec("pyamg") is not None:
        operator = CellOperator(mesh, diffusion=varying, backend="amg")
        close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), "amg")
    cut_mesh = mesh_of(2, 1)
    geometry = CutCellGeometry(cut_mesh, Circle((0.5, 0.5), 0.25))
    operator = CellOperator(cut_mesh, cut_cells=geometry, cut_boundary=Dirichlet(1.0))
    f = source_of(operator)
    for name in ("source", "integrated", "charge"):
        host = operator.solve(**{name: f})
        assert np.isfinite(host).all()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            device = operator.solve(**{name: xp.to_cupy(f)})
        assert len([w for w in caught if "on the host" in str(w.message)]) == 1, name
        close_to(device, host, ("cut cells", name))
    # a charge without cut cells: the host's error
    try:
        operator_of(mesh).solve(charge=xp.to_cupy(f))
    except ValueError as raised:
        assert "charge needs cut_cells" in str(raised)
    else:
        raise AssertionError("a charge without cut cells was taken")


def other_cycles() -> None:
    """One level, which the host solves in every cycle, and Gauss--Seidel smoothing."""
    for n in (16, 32):
        backend = CellMultigridBackend(coarsest_unknowns=65536)
        operator = CellOperator(mesh_of(2, 1, n), diffusion=varying, backend=backend)
        assert operator.solver.vcycle.num_levels == 1
        f = source_of(operator)
        close_to(operator.solve(xp.to_cupy(f)), operator.solve(f), ("one level", n))
    for faces in ("conservative", "symmetric"):
        backend = CellMultigridBackend(smoother="gauss-seidel", coarsest_unknowns=5)
        operator = CellOperator(
            mesh_of(2, 2), diffusion=varying, backend=backend, coarse_fine=faces
        )
        f = source_of(operator)
        host = operator.solve(f)
        iterations = operator.iterations
        close_to(operator.solve(xp.to_cupy(f)), host, ("gauss-seidel", faces))
        assert abs(operator.iterations - iterations) <= 1


def main() -> None:
    """Every case; prints ``DEVICE_CELLS_OK`` and the number of the grid's."""
    cases = grid()
    krylov()
    jumps()
    no_copies()
    sources()
    bodies()
    changes(compiled=False)
    changes(compiled=True)
    automatic()
    counted()
    indefinite()
    cancelled()
    coarsest()
    on_the_host()
    other_cycles()
    print(f"DEVICE_CELLS_OK {cases} cases")


if __name__ == "__main__":
    main()
