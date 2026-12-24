"""Benchmark the scratch matrix-free stencil multigrid prototype.

The prototype is a small C++ shared library operating on flat patch arrays
(``stencil_mg.cpp``), called through ctypes.  It implements the three B1-B3
benchmark problems of ``studies/code_studies/patchwork_amrex``:

- B1: nodal Poisson in 2D, n=512, three nested patches;
- B2: nodal Poisson in 3D, n=64, three nested patches;
- B3: cell-centred -div(a grad u) + u in 2D, n=512, three nested patches,
  conservative coarse-fine faces.

The output follows the study's JSON conventions where they apply: a JSON line
with build, first and repeated solve times, iterations, max-norm error against
the manufactured Gaussian and peak RSS; ``baseline_mb`` is taken before the
solver library is loaded, as the study measures its baseline after imports.
This is a scratch prototype: it imports only the standard library (no NumPy,
SciPy or patchwork), so its interpreter baseline is smaller than the study's.

Run, for example::

    python3 prototypes/stencil_multigrid/bench_stencil_mg.py --case B1
"""

from __future__ import annotations

import argparse
import ctypes
import json
import resource
import statistics
import sys
import time
from pathlib import Path

S = 0.1
CASES = {
    "B1": dict(mode="nodal", ndim=2, n=512, nlevels=3, nu=1, omega=0.8),
    "B2": dict(mode="nodal", ndim=3, n=64, nlevels=3, nu=1, omega=0.9),
    "B3": dict(mode="cell", ndim=2, n=512, nlevels=3, nu=1, omega=0.8),
}


def peak_mb() -> float:
    """Peak resident memory of the process in MiB (Linux: ru_maxrss is kB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def centre(repeat: int, repeats: int) -> float:
    """The study's source centre: a new source every solve, last at 0.5."""
    return 0.5 + 0.04 * ((repeats - repeat) % 3)


def load_library(path: str):
    lib = ctypes.CDLL(path)
    lib.mg_create.restype = ctypes.c_void_p
    lib.mg_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.mg_unknowns.argtypes = [ctypes.c_void_p]
    lib.mg_unknowns.restype = ctypes.c_int
    lib.mg_nlevels.argtypes = [ctypes.c_void_p]
    lib.mg_nlevels.restype = ctypes.c_int
    lib.mg_set_rhs.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.mg_solve.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mg_solve.restype = ctypes.c_int
    lib.mg_error.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.mg_error.restype = ctypes.c_double
    lib.mg_setup_times.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.mg_setup_times.restype = None
    lib.mg_free.argtypes = [ctypes.c_void_p]
    lib.mg_free.restype = None
    return lib


def run(args: argparse.Namespace) -> dict:
    baseline = peak_mb()
    case = CASES[args.case] if args.case else {}
    mode = args.mode or case["mode"]
    ndim = args.ndim if args.ndim is not None else case["ndim"]
    n = args.n if args.n is not None else case["n"]
    nlevels = args.nlevels if args.nlevels is not None else case["nlevels"]
    nu = args.nu if args.nu is not None else case.get("nu", 2)
    omega = args.omega if args.omega is not None else case.get("omega", 0.8)
    mode_id = 0 if mode == "nodal" else 1

    # Python-side setup: problem configuration, library load/binding and the
    # output buffer.  The solver hierarchy/operator is built by mg_create below.
    t0 = time.perf_counter()
    lib = load_library(args.lib)
    mode_id = 0 if mode == "nodal" else 1
    centres = [centre(r, args.repeats) for r in range(args.repeats + 1)]
    py_config_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    solver = lib.mg_create(mode_id, ndim, n, nlevels)
    kernel_build_s = time.perf_counter() - t0
    if not solver:
        raise RuntimeError("mg_create failed (mode/dimension unsupported or OOM)")
    unknowns = lib.mg_unknowns(solver)
    mg_levels = lib.mg_nlevels(solver)
    phase = (ctypes.c_double * 4)()
    lib.mg_setup_times(solver, phase)
    t0 = time.perf_counter()
    out = (ctypes.c_double * unknowns)()
    py_workspace_s = time.perf_counter() - t0
    python_setup_s = py_config_s + py_workspace_s
    build_s = python_setup_s + kernel_build_s

    times: list[float] = []
    rhs_times: list[float] = []
    iterations: list[int] = []
    for c in centres:
        t0 = time.perf_counter()
        lib.mg_set_rhs(solver, c)
        rhs_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        it = lib.mg_solve(
            solver, args.max_iter, args.rtol, omega, nu, 1, out
        )
        times.append(time.perf_counter() - t0)
        iterations.append(int(it))

    nnodes = ctypes.c_int()
    error = lib.mg_error(solver, out, centres[-1], ctypes.byref(nnodes))
    peak = peak_mb()
    lib.mg_free(solver)

    rest = times[1:] if len(times) > 1 else times
    row = {
        "case": args.case or "custom",
        "mode": mode,
        "ndim": ndim,
        "n_cell": n,
        "nlevels": nlevels,
        "unknowns": int(unknowns),
        "mg_levels": int(mg_levels),
        "points": int(nnodes.value),
        "repeats": args.repeats,
        "rtol": args.rtol,
        "nu": nu,
        "omega": omega,
        "baseline_mb": baseline,
        "peak_mb": peak,
        "data_s": py_config_s,
        "python_setup_s": python_setup_s,
        "kernel_build_s": kernel_build_s,
        "build_s": build_s,
        "kernel_build_levels_s": float(phase[0]),
        "kernel_build_diag_s": float(phase[1]),
        "kernel_build_transfers_s": float(phase[2]),
        "kernel_build_coarse_s": float(phase[3]),
        "rhs_prep_s": float(statistics.median(rhs_times[1:] if len(rhs_times) > 1 else rhs_times)),
        "first_solve_s": times[0],
        "solve_s": float(statistics.median(rest)),
        "solve_with_rhs_s": float(
            statistics.median([t + r for t, r in zip(times[1:], rhs_times[1:])]) if len(times) > 1 else times[0] + rhs_times[0]
        ),
        "iterations": iterations[-1],
        "iterations_all": iterations,
        "error": float(error),
        "library": str(Path(args.lib)),
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), default=None)
    parser.add_argument("--mode", choices=("nodal", "cell"), default=None)
    parser.add_argument("--ndim", type=int, default=None)
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--nlevels", type=int, default=None)
    parser.add_argument("--nu", type=int, default=None)
    parser.add_argument("--omega", type=float, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--rtol", type=float, default=1e-10)
    parser.add_argument("--lib", default="/tmp/opencode/libstencil_mg.so")
    args = parser.parse_args()
    if args.case is None and (args.mode is None or args.ndim is None or args.n is None):
        parser.error("give --case B1|B2|B3 or --mode/--ndim/--n")
    if args.nlevels is None:
        args.nlevels = 3
    row = run(args)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
