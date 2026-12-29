r"""Reused LU against warm-started multigrid on a fixed refined 2D mesh.

Questions: for one fixed operator with a sequence of right-hand sides (a smooth source
that translates a little each step), which solves them faster after setup, the reused
direct LU factorization or the geometric multigrid with the last solutions as starting
guesses (`warm_start`)?  And how much does the warm start cut the multigrid's iterations?

Each row builds a hierarchy (a square box with one centred, refined patch), times its
setup, the first solve and ``--solves`` further solves with the source moved by ``shift``
domain widths per step, and records the median of the later solves and their iterations
for the LU and for the multigrid with ``warm_start=0, 4, 8``.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \\
        benchmarks/warm_start/warm_start.py --json results.json --markdown RESULTS.md
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from patchwork import AMRHierarchy, CellOperator, NodalPoisson
from patchwork.solvers.cell_operator import CellMultigridBackend
from patchwork.solvers.multigrid import MultigridBackend


@dataclass(frozen=True)
class Backend:
    """One solve path: the LU or a multigrid with a number of kept solutions."""

    label: str
    kind: str
    warm_start: int = 0


BACKENDS: tuple[Backend, ...] = (
    Backend("lu", "lu"),
    Backend("multigrid-w0", "multigrid", 0),
    Backend("multigrid-w4", "multigrid", 4),
    Backend("multigrid-w8", "multigrid", 8),
)

#: Domain widths the source moves per step: static, slow and fast; the source stays inside.
SHIFTS: tuple[float, ...] = (0.0, 0.005, 0.02, 0.05)
SIZES: tuple[int, ...] = (32, 64, 128)


@dataclass(frozen=True)
class Case:
    """One refined mesh and the operator built on it."""

    name: str
    kind: str
    size: int
    description: str


CASES: tuple[Case, ...] = tuple(
    Case(
        f"{kind}-{n}",
        kind,
        n,
        f"{n} x {n} box with one centred patch at ratio 2",
    )
    for kind in ("nodal", "cell")
    for n in SIZES
)


def make_mesh(n: int) -> AMRHierarchy:
    """An ``n x n`` box with the central half refined once (ratio 2)."""
    mesh = AMRHierarchy((n, n))
    mesh.add_patch(level=1, box=((n // 2, 3 * n // 2), (n // 2, 3 * n // 2)))
    return mesh


def moving_blob(points: np.ndarray, shift: float, step: int) -> np.ndarray:
    """A smooth Gaussian moving along x by ``shift`` domain widths per step."""
    x, y = points.T
    return np.exp(-((x - 0.4 - shift * step) ** 2 + (y - 0.5) ** 2) / 0.02)


def build(kind: str, mesh: AMRHierarchy, backend: Backend) -> Any:
    """The nodal or cell operator on ``mesh`` with ``backend``."""
    if kind not in ("nodal", "cell"):
        raise ValueError(f"unknown operator kind {kind!r}")
    if kind == "nodal":
        if backend.kind == "lu":
            return NodalPoisson(mesh, backend="lu")
        return NodalPoisson(
            mesh, backend=MultigridBackend(warm_start=backend.warm_start)
        )
    if backend.kind == "lu":
        return CellOperator(mesh, backend="lu")
    return CellOperator(
        mesh, backend=CellMultigridBackend(warm_start=backend.warm_start)
    )


def points_of(kind: str, operator: Any) -> np.ndarray:
    """The points the source is evaluated at, one per row."""
    if kind == "nodal":
        return operator.nodes.coordinates
    return operator.cells.centers


def path_of(operator: Any, kind: str) -> str:
    """The selected backend and solver class that actually ran."""
    if kind == "nodal":
        solver = (
            type(operator.solver).__name__ if operator.solver is not None else "none"
        )
        return f"{operator.backend.name} [{solver}]"
    chosen = getattr(operator._chosen_backend, "name", None) or "none"  # noqa: SLF001
    if operator._fast_mode:  # noqa: SLF001
        return f"{chosen} [CompiledCellSolver]"
    solver = (
        type(operator.solver).__name__
        if operator.solver is not None
        else ("SuperLU" if chosen == "lu" else "none")
    )
    return f"{chosen} [{solver}]"


def unknowns_of(operator: Any, kind: str) -> int:
    """The number of floating unknowns."""
    if kind == "cell":
        floating = len(getattr(operator, "_floating", ()))  # noqa: SLF001
        return int(operator.free.size) + floating
    return int(operator.free.size)


def iterations_of(operator: Any, kind: str) -> int | None:
    """The iterations of the last solve, zero included, or ``None`` for the LU."""
    if kind == "cell":
        return int(operator.iterations)
    return int(getattr(operator.solver, "iterations", 0) or 0)


def run_row(
    case: Case, shift: float, backend: Backend, solves: int = 10
) -> dict[str, Any]:
    """Time setup, the first solve and ``solves`` further solves of one row."""
    mesh = make_mesh(case.size)
    row: dict[str, Any] = {
        "case": case.name,
        "kind": case.kind,
        "size": case.size,
        "shift": shift,
        "backend": backend.label,
        "status": "ok",
        "reason": "",
        "unknowns": None,
        "path": "",
        "setup_s": None,
        "first_solve_s": None,
        "repeat_solve_s": None,
        "iterations": None,
        "solve_samples_s": [],
        "iteration_samples": [],
        "sequence_s": None,
    }
    try:
        start = time.perf_counter()
        operator = build(case.kind, mesh, backend)
        row["setup_s"] = time.perf_counter() - start
        row["unknowns"] = unknowns_of(operator, case.kind)
        row["path"] = path_of(operator, case.kind)
        points = points_of(case.kind, operator)
        start = time.perf_counter()
        operator.solve(moving_blob(points, shift, 0))
        row["first_solve_s"] = time.perf_counter() - start
        times, iterations = [], []
        for step in range(1, solves + 1):
            source = moving_blob(points, shift, step)
            start = time.perf_counter()
            operator.solve(source)
            times.append(time.perf_counter() - start)
            iterations.append(iterations_of(operator, case.kind))
        # The median over the later solves: the history starts empty and fills first.
        tail = times[len(times) // 2 :] if times else []
        count = iterations[len(iterations) // 2 :] if iterations else []
        row["solve_samples_s"] = times
        row["iteration_samples"] = iterations
        row["repeat_solve_s"] = statistics.median(tail) if tail else None
        if backend.kind == "multigrid":
            row["iterations"] = int(statistics.median(count)) if count else None
        row["sequence_s"] = (
            row["setup_s"] + row["first_solve_s"] + sum(times)
            if row["setup_s"] is not None and row["first_solve_s"] is not None
            else None
        )
    except Exception as error:  # noqa: BLE001 - report a refused case as a row
        row["status"] = "error"
        row["reason"] = f"{type(error).__name__}: {error}"
    return row


def warm_up() -> None:
    """Load the kernels and imports once before the timed rows.

    The mesh is large enough for the compiled cell solver (above 4096 leaf cells), so
    its setup and first solve do not absorb the lazy loading of the first measured row.
    """
    for kind in ("nodal", "cell"):
        for backend in BACKENDS:
            try:
                mesh = make_mesh(64)
                operator = build(kind, mesh, backend)
                operator.solve(moving_blob(points_of(kind, operator), 0.0, 0))
            except Exception:  # noqa: BLE001 - a refusal reports itself in the rows
                pass


def format_table(rows: list[dict[str, Any]], solves: int = 10) -> str:
    """The rows as Markdown, with failures below the table."""
    ok = [row for row in rows if row["status"] == "ok"]
    failed = [row for row in rows if row["status"] != "ok"]
    lines = [
        f"| Case | Shift | Backend | Unknowns | Path | Setup (ms) | First (ms) "
        f"| Repeat (ms) | Iterations | {solves}-solve sequence (ms) |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in ok:
        setup = row["setup_s"] * 1e3
        first = row["first_solve_s"] * 1e3
        repeat = row["repeat_solve_s"] * 1e3
        sequence = row["sequence_s"] * 1e3
        iterations = "-" if row["iterations"] is None else str(row["iterations"])
        lines.append(
            f"| {row['case']} | {row['shift']:g} | {row['backend']} "
            f"| {row['unknowns']} | {row['path']} | {setup:.2f} | {first:.2f} "
            f"| {repeat:.2f} | {iterations} | {sequence:.1f} |"
        )
    if failed:
        lines += ["", "## Refused or failed", ""]
        lines += [
            f"- `{row['case']}` / {row['backend']}: {row['reason']}" for row in failed
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the selected cases, print the table and write the requested files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["*"], help="case names or globs")
    parser.add_argument(
        "--shifts", type=float, nargs="+", default=list(SHIFTS), help="moves per step"
    )
    parser.add_argument("--solves", type=int, default=10, help="repeated solves")
    parser.add_argument("--json", type=Path, help="write all rows as JSON")
    parser.add_argument("--markdown", type=Path, help="write the table as Markdown")
    parser.add_argument("--no-warmup", action="store_true", help="skip the warm-up")
    args = parser.parse_args()

    cases = [
        case
        for case in CASES
        if any(fnmatch.fnmatch(case.name, pattern) for pattern in args.cases)
    ]
    if not args.no_warmup:
        warm_up()
    rows: list[dict[str, Any]] = []
    for case in cases:
        for shift in args.shifts:
            for backend in BACKENDS:
                row = run_row(case, shift, backend, args.solves)
                rows.append(row)
                if row["status"] == "ok":
                    iterations = "-" if row["iterations"] is None else row["iterations"]
                    print(
                        f"{case.name:<10} shift={shift:<6g} {backend.label:<14} "
                        f"setup {row['setup_s'] * 1e3:7.2f} ms  "
                        f"repeat {row['repeat_solve_s'] * 1e3:7.3f} ms  "
                        f"iters {iterations}  {row['path']}",
                        flush=True,
                    )
                else:
                    print(
                        f"{case.name:<10} shift={shift:<6g} {backend.label:<14} "
                        f"FAILED {row['reason']}",
                        flush=True,
                    )
    table = format_table(rows, args.solves)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
        print(f"Wrote {args.json}")
    if args.markdown:
        args.markdown.write_text(table)
        print(f"Wrote {args.markdown}")
    if not args.json and not args.markdown:
        print(table)


if __name__ == "__main__":
    main()
