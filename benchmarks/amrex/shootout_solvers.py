"""Solver backend shootout for the AMReX plan spike 7.4 (#1603).

Runs one backend configuration on one box and prints one JSON line: setup
time, first and repeated solve times, iterations, error against the
manufactured Gaussian and peak RSS (per rank and summed). Put the checkout
under test first on ``PYTHONPATH``; ``--source-label`` records which one.

Every solve uses a new source (`centre`), and a solver with a restartable
initial guess (`PetscSystem.reset`) is reset before each solve, so a fresh
solve never starts from the previous answer. ``--warm-start`` leaves PETSc's
previous solution in place and labels the row ``warm``.

Examples::

    PYTHONPATH=src python shootout_solvers.py --problem nodal --ndim 2 --n 128 \
        --config multigrid --source-label devel --repeats 2
    PYTHONPATH=src mpirun -n 4 python shootout_solvers.py --problem nodal \
        --ndim 3 --n 64 --config petsc --placement balanced --source-label devel
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import resource
import time

import numpy as np
from mpi4py import MPI

S = 0.1
COMM = MPI.COMM_WORLD


def peak_mb() -> float:
    """Peak RSS of this process in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def boxes(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    """A box split into boxes of at most ``size`` cells per axis."""
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(itertools.pairwise(edges))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def hierarchy(ndim: int, n: int, nlevels: int, placement: str):
    """The B1-B3 hierarchy: levels cover the middle half of the one below."""
    from patchwork import AMRHierarchy

    split = placement != "all"
    mesh = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=boxes(0, n, 64, ndim) if split else None,
        placement=placement,
    )
    lo, hi = 0, n
    for level in range(1, nlevels):
        quarter = (hi - lo) // 4
        lo, hi = 2 * (lo + quarter), 2 * (hi - quarter)
        for box in boxes(lo, hi, 64, ndim) if split else [((lo, hi),) * ndim]:
            mesh.add_patch(level=level, box=box)
    return mesh


def gaussian(x: np.ndarray, c: float = 0.5) -> np.ndarray:
    """The exact manufactured solution at ``(ndim, m)`` points."""
    return np.exp(-((x - c) ** 2).sum(axis=0) / S**2)


def laplacian(x: np.ndarray, c: float = 0.5) -> np.ndarray:
    """The Laplacian of the Gaussian."""
    r2 = ((x - c) ** 2).sum(axis=0)
    return gaussian(x, c) * (4 * r2 / S**4 - 2 * x.shape[0] / S**2)


def centre(repeat: int, repeats: int) -> float:
    """A new source every solve, the last centred at 0.5."""
    return 0.5 + 0.04 * ((repeats - repeat) % 3)


def coefficient(x: np.ndarray) -> np.ndarray:
    """The diffusion coefficient of the B3 cell problem."""
    return 1.0 + 0.5 * np.sin(2 * np.pi * x[0]) * np.sin(2 * np.pi * x[1])


def cell_source(x: np.ndarray, c: float = 0.5) -> np.ndarray:
    """``-div(a grad u) + u`` for the Gaussian and ``coefficient``."""
    u = gaussian(x, c)
    grad_u = -2 * (x - c) / S**2 * u
    grad_a = (
        0.5
        * 2
        * np.pi
        * np.array(
            [
                np.cos(2 * np.pi * x[0]) * np.sin(2 * np.pi * x[1]),
                np.sin(2 * np.pi * x[0]) * np.cos(2 * np.pi * x[1]),
            ]
        )
    )
    return -((grad_a * grad_u).sum(axis=0) + coefficient(x) * laplacian(x, c)) + u


def backend_of(config: str):
    """The backend name or object of a configuration for the composite solvers."""
    from patchwork.solvers import backends as b

    if config in ("lu", "fft", "multigrid", "amg", "auto", "petsc", "lu-consistent"):
        return "lu" if config == "lu-consistent" else config
    if config == "petsc-gamg":
        return b.PetscBackend(options={"pc_type": "gamg"})
    if config == "petsc-hypre-l1":
        return b.PetscBackend(
            options={
                "pc_type": "hypre",
                "pc_hypre_boomeramg_relax_type_all": "l1-GS",
            }
        )
    if config == "distributed-multigrid":
        return "distributed-multigrid"
    if config == "distributed-multigrid-zero":
        from patchwork import DistributedMultigridBackend

        try:
            return DistributedMultigridBackend(initial_guess="zero")
        except TypeError as error:
            raise ValueError("initial_guess option not available") from error
    raise ValueError(f"unknown configuration {config!r}")


def precheck(
    problem: str, config: str, ndim: int, n: int, nlevels: int, source: str
) -> str | None:
    """A reason the configuration does not apply before trying it."""
    if problem == "nodal" and config in ("fft", "capacitance") and nlevels != 1:
        return "FFT/Capacitance need a uniform one-level box; B1/B2 are refined"
    if (
        problem == "nodal"
        and config in ("lu", "lu-consistent")
        and ndim == 3
        and n >= 64
    ):
        return "direct 3D LU at base 64 exceeds the time/memory budget"
    if (
        problem == "nodal"
        and config == "auto"
        and ndim == 3
        and n >= 64
        and source.startswith("devel")
    ):
        return (
            "devel AutoBackend picks the direct LU on a refined mesh (fixed in PR #157)"
        )
    if config.startswith("petsc") and importlib.util.find_spec("petsc4py") is None:
        return "petsc4py not installed"
    if config == "amg" and importlib.util.find_spec("pyamg") is None:
        return "pyamg not installed"
    return None


def versions() -> dict[str, str]:
    """The installed optional libraries, recorded with every run."""
    result = {}
    for name, module in (("petsc4py", "petsc4py"), ("pyamg", "pyamg")):
        if importlib.util.find_spec(module) is None:
            result[name] = "absent"
        else:
            mod = __import__(module)
            result[name] = str(getattr(mod, "__version__", "present"))
    import scipy

    result["scipy"] = scipy.__version__
    return result


def reset_and_solve(solver, source, warm_start: bool, comm) -> tuple[float, object]:
    """Solve one source from a fresh start (or PETSc's warm start if asked)."""
    inner = getattr(solver, "solver", None)
    reset = getattr(inner, "reset", None)
    if callable(reset) and not warm_start:
        reset()
    comm.Barrier()
    start = time.perf_counter()
    result = solver.solve(source)
    comm.Barrier()
    return time.perf_counter() - start, result


def iterations_of(solver) -> object:
    """The last solve's Krylov iterations, or None for a direct solver."""
    inner = getattr(solver, "solver", None)
    value = getattr(inner, "iterations", None)
    if value is None:
        value = getattr(solver, "iterations", None)
    return value


def run_nodal(args) -> dict:
    """B1/B2 nodal Poisson on the refined hierarchy."""
    from patchwork import NodalPoisson

    mesh = hierarchy(args.ndim, args.n, args.nlevels, args.placement)
    backend = backend_of(args.config)
    mass = "consistent" if args.config == "lu-consistent" else args.mass
    comm = COMM
    comm.Barrier()
    start = time.perf_counter()
    solver = NodalPoisson(mesh, backend=backend, mass=mass)
    comm.Barrier()
    build = time.perf_counter() - start
    points = solver.nodes.coordinates.T
    sources = [
        -laplacian(points, centre(r, args.repeats)) for r in range(args.repeats + 1)
    ]
    times = []
    iterations = []
    result = None
    for source in sources:
        elapsed, result = reset_and_solve(solver, source, args.warm_start, comm)
        times.append(elapsed)
        iterations.append(iterations_of(solver))
    return {
        "build_s": build,
        "first_solve_s": times[0],
        "solve_s": float(np.median(times[1:])),
        "iterations": iterations[1:],
        "error": float(np.abs(np.real(result) - gaussian(points)).max()),
        "points": int(points.shape[1]),
    }


def run_cell(args) -> dict:
    """B3 cell-centred variable coefficient on the 2D refined hierarchy."""
    from patchwork import CellOperator, CompositeCells

    comm = COMM
    mesh = hierarchy(args.ndim, args.n, args.nlevels, args.placement)
    cells = CompositeCells(mesh)
    points = cells.centers.T
    diffusion = coefficient(points)
    sources = [
        cell_source(points, centre(r, args.repeats)) for r in range(args.repeats + 1)
    ]
    backend = backend_of(args.config)
    comm.Barrier()
    start = time.perf_counter()
    try:
        solver = CellOperator(
            mesh,
            diffusion=diffusion,
            reaction=1.0,
            cells=cells,
            coarse_fine="conservative",
            backend=backend,
        )
    except TypeError as error:
        if "backend" not in str(error):
            raise
        if args.config not in ("auto", "lu"):
            raise ValueError("CellOperator backends need the 2.1 branch") from error
        solver = CellOperator(
            mesh,
            diffusion=diffusion,
            reaction=1.0,
            cells=cells,
            coarse_fine="conservative",
        )
    comm.Barrier()
    build = time.perf_counter() - start
    times = []
    iterations = []
    result = None
    for source in sources:
        elapsed, result = reset_and_solve(solver, source, args.warm_start, comm)
        times.append(elapsed)
        iterations.append(iterations_of(solver))
    return {
        "build_s": build,
        "first_solve_s": times[0],
        "solve_s": float(np.median(times[1:])),
        "iterations": iterations[1:],
        "error": float(np.abs(np.real(result) - gaussian(points)).max()),
        "points": int(points.shape[1]),
    }


def run_block(args) -> dict:
    """Uniform box with `BlockPoisson` (BlockMultigrid / BlockFFT / PETSc)."""
    import mpiarray as mpa

    from patchwork import (
        BlockFFTBackend,
        BlockMultigridBackend,
        BlockPoisson,
        Dirichlet,
        PetscBackend,
    )

    comm = COMM
    shape = (args.n,) * args.ndim
    layout = mpa.Layout(shape, comm=comm)
    bounds = ((0.0, 1.0),) * args.ndim
    names = ("x_lower", "x_upper", "y_lower", "y_upper", "z_lower", "z_upper")
    faces = {name: Dirichlet(0.0) for name in names[: 2 * args.ndim]}
    if args.config == "block-multigrid":
        backend = BlockMultigridBackend()
    elif args.config == "block-fft":
        backend = BlockFFTBackend()
    elif args.config == "block-fft-single":
        backend = BlockFFTBackend(precision="single")
    elif args.config == "petsc":
        backend = PetscBackend()
    elif args.config == "petsc-gamg":
        backend = PetscBackend(options={"pc_type": "gamg"})
    else:
        raise ValueError(f"unknown block configuration {args.config!r}")
    comm.Barrier()
    start = time.perf_counter()
    block = BlockPoisson(layout, bounds, faces=faces, backend=backend)
    comm.Barrier()
    build = time.perf_counter() - start
    axes = [np.linspace(0.0, 1.0, args.n)[a:b] for a, b in layout.index_bounds]
    grid = np.meshgrid(*axes, indexing="ij")
    mode = np.prod([np.sin(np.pi * g) for g in grid], axis=0)
    sources = [
        (1.0 + 0.2 * r) * args.ndim * np.pi**2 * mode for r in range(args.repeats + 1)
    ]
    times = []
    for source in sources:
        elapsed, result = reset_and_solve(block, source, args.warm_start, comm)
        times.append(elapsed)
    exact = (1.0 + 0.2 * args.repeats) * mode
    error = float(comm.allreduce(float(np.abs(result - exact).max()), op=MPI.MAX))
    value = iterations_of(block)
    return {
        "build_s": build,
        "first_solve_s": times[0],
        "solve_s": float(np.median(times[1:])),
        "iterations": [] if value is None else [value],
        "error": error,
        "points": int(np.prod(shape)),
    }


def main() -> None:
    """Run one backend configuration and print its JSON line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--problem", choices=("nodal", "cell", "block"), default="nodal"
    )
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--nlevels", type=int, default=3)
    parser.add_argument("--config", required=True)
    parser.add_argument("--mass", default="lumped")
    parser.add_argument("--placement", default="all")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--source-label", default="devel")
    parser.add_argument("--warm-start", action="store_true")
    args = parser.parse_args()
    comm = COMM
    import patchwork

    base = peak_mb()
    label = {
        "task": "shootout",
        "problem": args.problem,
        "source": args.source_label,
        "config": args.config + ("-warm" if args.warm_start else ""),
        "ndim": args.ndim,
        "n": args.n,
        "nlevels": args.nlevels,
        "ranks": comm.Get_size(),
        "placement": args.placement,
        "mass": args.mass,
        "versions": versions(),
        "patchwork": patchwork.__file__,
    }
    reason = precheck(
        args.problem, args.config, args.ndim, args.n, args.nlevels, args.source_label
    )
    if reason is not None:
        if comm.Get_rank() == 0:
            print(
                json.dumps({**label, "status": "unavailable", "reason": reason}),
                flush=True,
            )
        return
    try:
        if args.problem == "nodal":
            row = run_nodal(args)
        elif args.problem == "cell":
            row = run_cell(args)
        else:
            row = run_block(args)
    except Exception as error:  # record a failure, never omit it silently
        if comm.Get_rank() == 0:
            print(
                json.dumps(
                    {
                        **label,
                        "status": "failed",
                        "reason": f"{type(error).__name__}: {error}",
                    }
                ),
                flush=True,
            )
        return
    local = peak_mb()
    row.update(
        status="ok",
        peak_rank_mb=float(comm.allreduce(local, op=MPI.MAX)),
        peak_sum_mb=float(comm.allreduce(local, op=MPI.SUM)),
        baseline_rank_mb=float(comm.allreduce(base, op=MPI.MAX)),
        baseline_sum_mb=float(comm.allreduce(base, op=MPI.SUM)),
    )
    if comm.Get_rank() == 0:
        print(json.dumps({**label, **row}), flush=True)


if __name__ == "__main__":
    main()
