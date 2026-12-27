"""patchwork side of the solver benchmarks against AMReX (B1-B3).

The same problems as ``cpp/bench_solve.cpp``: a Gaussian ``exp(-|x - 0.5|^2 / s^2)``,
``s = 0.1``, with zero Dirichlet faces, on a hierarchy whose levels each cover the
middle half of the one below.

- ``--mode nodal``: ``-lap(phi) = f`` on the nodes, `NodalPoisson`;
- ``--mode cell``: ``-div(a grad u) + u = f`` on the cells, `CellOperator`, with
  ``a = 1 + 0.5 sin(2 pi x) sin(2 pi y)`` (2D).

Prints one JSON line, with the keys of the AMReX driver. ``--profile-out`` and ``--weak``:
see ``profiled.py``.
"""

from __future__ import annotations

import argparse
import itertools
import resource
import time

import numpy as np
import profiled
from mpi4py import MPI

from patchwork import AMRHierarchy, CellOperator, CompositeCells, NodalPoisson
from patchwork.spaces.distributed_nodes import DistributedNodes

S = 0.1


def boxes(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    """The box ``[lo, hi)^ndim`` cut into boxes of at most ``size`` per axis."""
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def hierarchy(ndim: int, n: int, nlevels: int, placement: str = "all") -> AMRHierarchy:
    """Levels covering the middle half of the patch below, as in the AMReX driver.

    Under MPI with ``placement="balanced"`` every level is cut into patches of at most
    64 cells per axis, spread over the ranks (as AMReX's boxes).
    """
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
    """The exact solution at points ``(ndim, n)``, centred at ``(c, ..., c)``."""
    return np.exp(-((x - c) ** 2).sum(axis=0) / S**2)


def laplacian(x: np.ndarray, c: float = 0.5) -> np.ndarray:
    """Laplacian of the Gaussian."""
    r2 = ((x - c) ** 2).sum(axis=0)
    return gaussian(x, c) * (4 * r2 / S**4 - 2 * x.shape[0] / S**2)


def centre(repeat: int, repeats: int) -> float:
    """A new source every solve (no warm start), the last one centred at 0.5."""
    return 0.5 + 0.04 * ((repeats - repeat) % 3)


def coefficient(x: np.ndarray) -> np.ndarray:
    """The diffusion coefficient of the cell case."""
    return 1.0 + 0.5 * np.sin(2 * np.pi * x[0]) * np.sin(2 * np.pi * x[1])


def cell_source_into(
    x: np.ndarray, c: float, out: np.ndarray, w1: np.ndarray, w2: np.ndarray
) -> np.ndarray:
    """``-div(a grad u) + u`` for the Gaussian into ``out``, using two work arrays."""
    s2 = S**2
    dx0 = np.subtract(x[0], c, out=w1)
    np.multiply(dx0, dx0, out=w1)
    np.subtract(x[1], c, out=w2)
    np.multiply(w2, w2, out=w2)
    w1 += w2
    np.multiply(w1, 4.0 / S**4, out=out)
    out -= 4.0 / s2
    # sin(2 pi x) sin(2 pi y) and the coefficient a = 1 + 0.5 sin sin
    np.multiply(x[0], 2.0 * np.pi, out=w1)
    np.sin(w1, out=w1)
    np.multiply(x[1], 2.0 * np.pi, out=w2)
    np.sin(w2, out=w2)
    np.multiply(w1, w2, out=w2)
    np.multiply(out, w2, out=out)
    out *= -0.5
    # Q = 4 r2 / s^4 - 4 / s^2, recomputed for the -Q term
    np.subtract(x[0], c, out=w1)
    np.multiply(w1, w1, out=w1)
    np.subtract(x[1], c, out=w2)
    np.multiply(w2, w2, out=w2)
    w1 += w2
    np.multiply(w1, 4.0 / S**4, out=w1)
    w1 -= 4.0 / s2
    out -= w1
    out += 1.0
    factor = 2.0 * np.pi / s2
    # dx cos(2 pi x) sin(2 pi y)
    np.multiply(x[1], 2.0 * np.pi, out=w1)
    np.sin(w1, out=w1)
    np.multiply(x[0], 2.0 * np.pi, out=w2)
    np.cos(w2, out=w2)
    w1 *= w2
    np.subtract(x[0], c, out=w2)
    w1 *= w2
    w1 *= factor
    out += w1
    # dy sin(2 pi x) cos(2 pi y)
    np.multiply(x[0], 2.0 * np.pi, out=w1)
    np.sin(w1, out=w1)
    np.multiply(x[1], 2.0 * np.pi, out=w2)
    np.cos(w2, out=w2)
    w1 *= w2
    np.subtract(x[1], c, out=w2)
    w1 *= w2
    w1 *= factor
    out += w1
    # multiply the bracket by u = exp(-r2 / s^2)
    np.subtract(x[0], c, out=w1)
    np.multiply(w1, w1, out=w1)
    np.subtract(x[1], c, out=w2)
    np.multiply(w2, w2, out=w2)
    w1 += w2
    w1 *= -1.0 / s2
    np.exp(w1, out=w2)
    out *= w2
    return out


def cell_source(x: np.ndarray, c: float = 0.5) -> np.ndarray:
    """``-div(a grad u) + u`` for the Gaussian and `coefficient`."""
    out = np.empty(x.shape[1])
    return cell_source_into(x, c, out, np.empty_like(out), np.empty_like(out))


def gaussian_error(points: np.ndarray, result: np.ndarray) -> float:
    """Maximum error against the Gaussian without allocating a full field."""
    count = int(points.shape[1])
    chunk = min(1 << 15, max(count, 1))
    scratch = np.empty(2 * chunk)
    best = 0.0
    real = np.real(result)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        size = stop - start
        d = scratch[:size]
        tmp = scratch[chunk : chunk + size]
        np.subtract(points[0, start:stop], 0.5, out=d)
        np.multiply(d, d, out=d)
        np.subtract(points[1, start:stop], 0.5, out=tmp)
        np.multiply(tmp, tmp, out=tmp)
        d += tmp
        d *= -1.0 / S**2
        np.exp(d, out=d)
        np.subtract(real[start:stop], d, out=tmp)
        np.abs(tmp, out=tmp)
        value = float(tmp.max())
        if value > best:
            best = value
    return best


def peak_mb() -> float:
    """Peak resident memory of the process (Linux: kB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def nodal_sources(args: argparse.Namespace, solver: NodalPoisson) -> tuple:
    """The solve of a nodal solver, its points and the arguments of the solves.

    On several ranks each rank has only the nodes it owns, as in AMReX; with ``--gather``
    all nodes, and the potential on every rank.
    """
    nodes = solver.nodes
    centres = [centre(r, args.repeats) for r in range(args.repeats + 1)]
    if args.gather or not isinstance(nodes, DistributedNodes):
        points = nodes.coordinates.T
        return solver.solve, points, [-laplacian(points, c) for c in centres]
    points = nodes.local_coordinates.T
    # the hanging nodes' share goes to the nodes they hang from
    share = nodes.local_reduction.T.tocsr()[nodes.owned_nonhanging_local]
    charges = [share @ (nodes.local_volumes * -laplacian(points, c)) for c in centres]
    return solver.solve_owned, points[:, nodes.owned_nonhanging_local], charges


def run(args: argparse.Namespace, comm) -> dict:
    """Build the hierarchy and the solver, solve ``repeats + 1`` times; the JSON line."""
    baseline = peak_mb()
    start = time.perf_counter()
    mesh = hierarchy(args.ndim, args.n, args.nlevels, args.placement)
    data = time.perf_counter() - start

    work = profiled.cells(mesh)
    comm.Barrier()
    times = []
    result = None
    error = 0.0
    if args.mode == "cell":
        # Data generation is measured apart from the solver's assembly, as in the
        # AMReX driver (which fills its fields before building the operator).
        start = time.perf_counter()
        cells = CompositeCells(mesh)
        points = cells.centers.T
        diffusion = coefficient(points)
        data += time.perf_counter() - start
        start = time.perf_counter()
        with profiled.region("b2.setup", work, "cell"):
            solver = CellOperator(
                mesh,
                diffusion=diffusion,
                reaction=1.0,
                cells=cells,
                coarse_fine=args.coarse_fine,
                backend=args.backend,
            )
            comm.Barrier()
        build = time.perf_counter() - start
        del diffusion
        source_time = 0.0
        result = None
        source = np.empty(int(points.shape[1]), dtype=np.float64)
        for repeat in range(args.repeats + 1):
            result = None
            source_start = time.perf_counter()
            w1 = np.empty_like(source)
            w2 = np.empty_like(source)
            cell_source_into(points, centre(repeat, args.repeats), source, w1, w2)
            del w1, w2
            source_time += time.perf_counter() - source_start
            start = time.perf_counter()
            with profiled.region(
                "b2.solve" if repeat else "b2.first_solve", work, "cell"
            ):
                result = solver.solve(source)
                comm.Barrier()
            times.append(time.perf_counter() - start)
        data += source_time
        error = gaussian_error(points, result)
    else:
        start = time.perf_counter()
        with profiled.region("b2.setup", work, "cell"):
            solver = NodalPoisson(mesh, backend=args.backend, mass=args.mass)
            comm.Barrier()
        build = time.perf_counter() - start
        start = time.perf_counter()
        solve, points, sources = nodal_sources(args, solver)
        data += time.perf_counter() - start
        for repeat, source in enumerate(sources):
            start = time.perf_counter()
            with profiled.region(
                "b2.solve" if repeat else "b2.first_solve", work, "cell"
            ):
                result = solve(source)
                comm.Barrier()
            times.append(time.perf_counter() - start)
    assert result is not None
    if args.mode != "cell":
        if solve == solver.solve_owned:  # the hanging nodes too
            nodes = solver.nodes
            owned = np.zeros(nodes._owned_local.size)
            owned[nodes._owned_slot >= 0] = result
            result = nodes.local_reduction @ nodes.exchange_owned_field(owned)
            points = nodes.local_coordinates.T
        differences = np.abs(np.real(result) - gaussian(points))
        error = max(comm.allgather(float(differences.max(initial=0.0))))

    # as AMReX reports it: the largest peak of one rank, not the sum
    peaks = comm.allgather(peak_mb())
    return {
        "mode": args.mode,
        "backend": args.backend,
        "mass": args.mass,
        "coarse_fine": args.coarse_fine,
        "ndim": args.ndim,
        "n_cell": args.n,
        "nlevels": args.nlevels,
        "ranks": comm.size,
        "placement": args.placement,
        "points": solver.nodes.num_nodes
        if args.mode == "nodal"
        else int(points.shape[1]),
        "data_s": data,
        "build_s": build,
        "first_solve_s": times[0],
        "solve_s": float(np.median(times[1:])),
        "error": error,
        "peak_mb": max(peaks),
        "peak_sum_mb": sum(peaks),
        "baseline_mb": baseline,
    }


def main() -> None:
    """Run one case and print its JSON line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nodal", "cell"), default="nodal")
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--nlevels", type=int, default=3)
    parser.add_argument("--backend", default="lu")
    parser.add_argument("--mass", default="lumped")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--placement", default="all")
    parser.add_argument("--coarse-fine", default="conservative")
    parser.add_argument(
        "--gather",
        action="store_true",
        help="nodal: sources and potentials on all nodes on every rank",
    )
    profiled.add_arguments(parser)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    # each level covers the middle half of the one below: n stays a multiple of 8
    if args.weak:
        args.n = profiled.weak(args.n, args.ndim, 8, comm.size)
    with profiled.session(args):
        result = run(args, comm)
    profiled.report(args, result, comm.rank)


if __name__ == "__main__":
    main()
