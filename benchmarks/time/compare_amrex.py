"""Compare patchwork.TimeStepper with an AMReX AmrLevel subcycling run.

Both codes advance the same two-level periodic box (16 x 16 base cells and one
level-1 patch over the middle half), the same Gaussian blob, first-order upwind
advection with velocity (1, 0.5), explicit Euler, bilinear coarse-fine fill and
FluxRegister refluxing, for the same number of steps and the same dt. AMReX runs
the C++ driver next to this file (``bench_time.cpp``)::

    cmake -S . -B build -DAMReX_DIR=<amrex-install>/lib/cmake/AMReX
    cmake --build build -j

then::

    python compare_amrex.py --amrex-bin build/bench_time --steps 20

It prints a JSON line with the largest final-field difference, the AMReX and
patchwork times, their step tables and the wall times. Exit code 1 when the
fields or times disagree.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from patchwork import AMRHierarchy
from patchwork.time import TimeStepper

N = 16
VX, VY = 1.0, 0.5


def blob(x, y):
    """The Gaussian blob of the test, 1 + exp(-|x - c|^2 / 0.01)."""
    return 1.0 + np.exp(-((x - 0.3) ** 2 + (y - 0.35) ** 2) / 0.01)


def upwind(patch):
    """Upwind face fluxes of velocity (VX, VY) on one patch."""
    array = patch.field("u")
    u = np.asarray(array.local_with_halos)
    h = array.layout.halo[0]
    nx, ny = array.layout.local_shape
    rows = u[h - 1 : h + nx + 1, h : h + ny]
    columns = u[h : h + nx, h - 1 : h + ny + 1]
    return VX * rows[:-1], VY * columns[:, :-1]


def patchwork_run(steps: int, dt: float):
    """Run the steps in patchwork and return the field, stepper and seconds."""
    mesh = AMRHierarchy((N, N), periodic=(True, True))
    mesh.add_patch(1, ((N // 2, 3 * N // 2),) * 2)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "u")
        patch.field("u").local[...] = blob(x, y)
    mesh.restrict("u")

    def advance(level, step):
        level.update("u", upwind, step)

    stepper = TimeStepper(mesh, "u", advance, dt=dt)
    start = time.perf_counter()
    stepper.run(steps)
    seconds = time.perf_counter() - start
    field = {}
    for patch in mesh.local_patches:
        array = patch.field("u")
        bounds = array.layout.index_bounds
        values = np.asarray(array.local)
        i0, j0 = patch.box[0][0], patch.box[1][0]
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                field[(patch.level, i0 + bounds[0][0] + i, j0 + bounds[1][0] + j)] = (
                    float(values[i, j])
                )
    return field, stepper, seconds


def amrex_run(amrex_bin: Path, steps: int, dt: float):
    """Run the steps in AMReX and return the field and result metadata."""
    with tempfile.TemporaryDirectory(prefix="patchwork-time-amrex-") as tmp:
        root = Path(tmp)
        # the level-1 patch is the middle half of the 16 x 16 base on level 0:
        # fine cells (8..23, 8..23) in AMReX's inclusive boxes, (4..11, 4..11)
        # on the coarse grid the grids file is read against.
        (root / "grids.init").write_text("1\n1\n((4,4) (11,11) (0,0))\n")
        (root / "inputs").write_text(
            f"""timebench.steps = {steps}
timebench.dt = {dt:.17g}
geometry.is_periodic = 1 1
geometry.coord_sys = 0
geometry.prob_lo = 0.0 0.0
geometry.prob_hi = 1.0 1.0
amr.n_cell = {N} {N}
amr.max_level = 1
amr.ref_ratio = 2 2
amr.regrid_int = -1
amr.blocking_factor = 8
amr.max_grid_size = {N}
amr.checkpoint_files_output = 0
amr.plot_files_output = 0
amr.initial_grid_file = {root / "grids.init"}
amr.v = 0
"""
        )
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        result = subprocess.run(
            [str(amrex_bin), str(root / "inputs")],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    meta = None
    field = {}
    for line in result.stdout.splitlines():
        if line.startswith("{"):
            meta = json.loads(line)
        elif line.startswith("F "):
            _, level, i, j, value = line.split()
            field[(int(level), int(i), int(j))] = float(value)
    if meta is None:
        raise RuntimeError("the AMReX driver printed no result line")
    return field, meta


def main() -> int:
    """Parse the options, run both codes and print the comparison JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--amrex-bin",
        type=Path,
        default=os.environ.get("AMREX_TIME_BIN"),
        required=os.environ.get("AMREX_TIME_BIN") is None,
        help="the built AMReX bench_time executable (or AMREX_TIME_BIN)",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.2 / 32.0 / 1.5)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-12,
        help="largest allowed field difference",
    )
    args = parser.parse_args()
    if args.steps < 0 or args.dt <= 0:
        parser.error("steps must be >= 0 and dt > 0")

    amrex_field, meta = amrex_run(args.amrex_bin, args.steps, args.dt)
    pw_field, stepper, pw_seconds = patchwork_run(args.steps, args.dt)

    different = set(amrex_field) ^ set(pw_field)
    common = set(amrex_field) & set(pw_field)
    diff = (
        max((abs(amrex_field[key] - pw_field[key]) for key in common), default=0.0)
        if common
        else float("inf")
    )
    amrex_steps = meta.get("level_steps", [])[:2]
    pw_steps = [stepper.level(0).step_count, stepper.level(1).step_count]
    time_diff = abs(float(meta["time"]) - stepper.time)
    ok = (
        not different
        and len(common) == len(amrex_field) == len(pw_field)
        and diff <= args.tolerance
        and time_diff <= 1e-12
        and amrex_steps == pw_steps
    )
    summary = {
        "code": "compare",
        "ok": bool(ok),
        "steps": args.steps,
        "dt": args.dt,
        "cells": len(pw_field),
        "different_cells": len(different),
        "field_max_diff": diff,
        "field_tolerance": args.tolerance,
        "time": stepper.time,
        "time_diff": time_diff,
        "level_steps_amrex": meta.get("level_steps"),
        "level_steps_patchwork": pw_steps,
        "amrex_seconds": meta.get("seconds"),
        "patchwork_seconds": pw_seconds,
    }
    print(json.dumps(summary))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
