r"""Performance scorecard of the nodal and cell Poisson solvers across the solve matrix.

Each case builds a hierarchy (a box, a mapped domain or a refined mesh), then for every
backend times the operator setup, the first solve and ``--solves`` further solves with a
slightly moved Gaussian source.  The rows record the unknowns, the path that actually
ran (the selected backend or solver class) and the Krylov iterations of the last solve.
A backend that refuses a case is listed with its reason instead of ending the run.

Usage::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \\
        benchmarks/scorecard/scorecard.py --json results.json --markdown RESULTS.md
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from patchwork import (
    AMRHierarchy,
    AnnulusMap,
    CellOperator,
    ColellaMap,
    Dirichlet,
    NodalPoisson,
    TableMap,
)
from patchwork.spaces.boundaries import faces_of


@dataclass(frozen=True)
class Case:
    """One hierarchy and the backends to time on it."""

    name: str
    kind: str
    make_mesh: Callable[[], AMRHierarchy]
    center: tuple[float, ...]
    width: float
    backends: tuple[str, ...]
    description: str


def _box_2d() -> AMRHierarchy:
    return AMRHierarchy((48, 48))


def _box_2d_refined() -> AMRHierarchy:
    mesh = AMRHierarchy((32, 32))
    mesh.add_patch(1, ((16, 48), (16, 48)))
    mesh.add_patch(2, ((48, 80), (48, 80)))
    return mesh


def _box_3d() -> AMRHierarchy:
    return AMRHierarchy((20, 20, 20))


def _box_3d_refined() -> AMRHierarchy:
    mesh = AMRHierarchy((12, 12, 12))
    mesh.add_patch(1, ((6, 18), (6, 18), (6, 18)))
    return mesh


def _annulus(
    shape: tuple[int, ...],
    patches: tuple[tuple[int, tuple[tuple[int, int], ...]], ...] = (),
) -> AMRHierarchy:
    dims = len(shape)
    mapping = AnnulusMap(dims)
    mesh = AMRHierarchy(shape, mapping.bounds, periodic=mapping.periodic, map=mapping)
    for level, box in patches:
        mesh.add_patch(level, box)
    return mesh


def _annulus_2d() -> AMRHierarchy:
    return _annulus((36, 72))


def _annulus_2d_refined() -> AMRHierarchy:
    return _annulus((16, 32), ((1, ((8, 24), (16, 48))),))


def _annulus_3d() -> AMRHierarchy:
    return _annulus((10, 20, 10))


def _annulus_3d_refined() -> AMRHierarchy:
    return _annulus(
        (8, 16, 8),
        ((1, ((4, 12), (8, 24), (4, 12))),),
    )


def _colella_3d_refined() -> AMRHierarchy:
    mapping = ColellaMap(3)
    mesh = AMRHierarchy((10, 10, 10), mapping.bounds, map=mapping)
    mesh.add_patch(1, ((4, 16), (4, 16), (4, 16)))
    return mesh


def _table_2d_refined() -> AMRHierarchy:
    shape = (24, 24)
    mapping = TableMap(ColellaMap(2), cells=shape)
    mesh = AMRHierarchy(shape, mapping.bounds, map=mapping)
    mesh.add_patch(1, ((12, 36), (12, 36)))
    return mesh


def _cell_box_2d() -> AMRHierarchy:
    return AMRHierarchy((48, 48))


def _cell_box_2d_refined() -> AMRHierarchy:
    # 4840 leaf cells: above the compiled multigrid's 4096-cell threshold, with one
    # centred n x n patch per level, so "auto" and "multigrid" take CompiledCellSolver.
    mesh = AMRHierarchy((44, 44))
    mesh.add_patch(1, ((22, 66), (22, 66)))
    mesh.add_patch(2, ((66, 110), (66, 110)))
    return mesh


def _cell_box_3d() -> AMRHierarchy:
    return AMRHierarchy((20, 20, 20))


def _cell_box_3d_refined() -> AMRHierarchy:
    mesh = AMRHierarchy((12, 12, 12))
    mesh.add_patch(1, ((6, 18), (6, 18), (6, 18)))
    return mesh


def _cell_box_3d_large() -> AMRHierarchy:
    return AMRHierarchy((28, 28, 28))


def _cell_annulus_2d() -> AMRHierarchy:
    return _annulus((24, 48))


def _cell_annulus_2d_refined() -> AMRHierarchy:
    return _annulus((16, 32), ((1, ((8, 24), (16, 48))),))


def _cell_colella_2d_refined() -> AMRHierarchy:
    mapping = ColellaMap(2)
    mesh = AMRHierarchy((24, 24), mapping.bounds, map=mapping)
    mesh.add_patch(1, ((12, 36), (12, 36)))
    return mesh


NODAL_BACKENDS = ("auto", "lu", "multigrid", "amg")
CELL_BACKENDS = ("auto", "lu", "multigrid", "amg")

CASES: tuple[Case, ...] = (
    Case(
        "box-2d-uniform",
        "nodal",
        _box_2d,
        (0.5, 0.5),
        0.02,
        ("auto", "lu", "fft", "multigrid", "amg"),
        "48 x 48 box, Dirichlet",
    ),
    Case(
        "box-2d-refined",
        "nodal",
        _box_2d_refined,
        (0.5, 0.5),
        0.02,
        NODAL_BACKENDS,
        "32 x 32 box with two nested centred patches",
    ),
    Case(
        "box-3d-uniform",
        "nodal",
        _box_3d,
        (0.5, 0.5, 0.5),
        0.02,
        ("auto", "lu", "fft", "multigrid", "amg"),
        "20^3 box, Dirichlet",
    ),
    Case(
        "box-3d-refined",
        "nodal",
        _box_3d_refined,
        (0.5, 0.5, 0.5),
        0.02,
        NODAL_BACKENDS,
        "12^3 box with one centred patch",
    ),
    Case(
        "table-2d-refined",
        "nodal",
        _table_2d_refined,
        (0.5, 0.5),
        0.02,
        NODAL_BACKENDS,
        "24 x 24 Colella table map with one patch",
    ),
    Case(
        "annulus-2d-uniform",
        "nodal",
        _annulus_2d,
        (1.5, 0.0),
        0.02,
        NODAL_BACKENDS,
        "36 x 72 polar annulus, analytic map",
    ),
    Case(
        "annulus-2d-refined",
        "nodal",
        _annulus_2d_refined,
        (1.5, 0.0),
        0.02,
        NODAL_BACKENDS,
        "16 x 32 polar annulus with one patch",
    ),
    Case(
        "colella-3d-refined",
        "nodal",
        _colella_3d_refined,
        (0.5, 0.5, 0.5),
        0.02,
        NODAL_BACKENDS,
        "10^3 Colella map with one patch",
    ),
    Case(
        "annulus-3d-uniform",
        "nodal",
        _annulus_3d,
        (1.5, 0.0, 0.5),
        0.02,
        NODAL_BACKENDS,
        "10 x 20 x 10 polar annulus, analytic map",
    ),
    Case(
        "annulus-3d-refined",
        "nodal",
        _annulus_3d_refined,
        (1.5, 0.0, 0.5),
        0.02,
        NODAL_BACKENDS,
        "8 x 16 x 8 polar annulus with one patch",
    ),
    Case(
        "cell-box-2d-uniform",
        "cell",
        _cell_box_2d,
        (0.5, 0.5),
        0.02,
        CELL_BACKENDS,
        "48 x 48 box, Dirichlet",
    ),
    Case(
        "cell-box-2d-refined",
        "cell",
        _cell_box_2d_refined,
        (0.5, 0.5),
        0.02,
        CELL_BACKENDS,
        "44 x 44 box with two centred patches (4840 leaf cells)",
    ),
    Case(
        "cell-box-3d-uniform",
        "cell",
        _cell_box_3d,
        (0.5, 0.5, 0.5),
        0.02,
        CELL_BACKENDS,
        "20^3 box, Dirichlet",
    ),
    Case(
        "cell-box-3d-refined",
        "cell",
        _cell_box_3d_refined,
        (0.5, 0.5, 0.5),
        0.02,
        CELL_BACKENDS,
        "12^3 box with one centred patch",
    ),
    Case(
        "cell-box-3d-large",
        "cell",
        _cell_box_3d_large,
        (0.5, 0.5, 0.5),
        0.02,
        ("auto", "multigrid", "amg"),
        "28^3 box, Dirichlet (above the 3D auto LU limit)",
    ),
    Case(
        "cell-annulus-2d-uniform",
        "cell",
        _cell_annulus_2d,
        (1.5, 0.0),
        0.02,
        CELL_BACKENDS,
        "24 x 48 polar annulus, analytic map",
    ),
    Case(
        "cell-annulus-2d-refined",
        "cell",
        _cell_annulus_2d_refined,
        (1.5, 0.0),
        0.02,
        CELL_BACKENDS,
        "16 x 32 polar annulus with one patch",
    ),
    Case(
        "cell-colella-2d-refined",
        "cell",
        _cell_colella_2d_refined,
        (0.5, 0.5),
        0.02,
        CELL_BACKENDS,
        "24 x 24 Colella map with one patch",
    ),
)


def _faces(mesh: AMRHierarchy) -> dict[str, Dirichlet]:
    return {
        name: Dirichlet(0.0)
        for name, (axis, _) in faces_of(mesh.ndim).items()
        if not mesh.periodic[axis]
    }


def _source(
    points: np.ndarray, center: tuple[float, ...], width: float, phase: int
) -> np.ndarray:
    shifted = list(center)
    shifted[0] += 0.015 * phase
    radius_squared = np.zeros(points.shape[1])
    for axis, middle in enumerate(shifted):
        radius_squared += (points[axis] - middle) ** 2
    return np.exp(-radius_squared / width)


def _path(operator: Any, kind: str, requested: str) -> str:
    if kind == "nodal":
        solver = (
            type(operator.solver).__name__ if operator.solver is not None else "none"
        )
        if requested == "auto":
            reason = getattr(operator.backend, "reason", "") or operator.backend.name
            return f"auto -> {reason} [{solver}]"
        return f"{operator.backend.name} [{solver}]"
    chosen = getattr(operator._chosen_backend, "name", None) or "none"  # noqa: SLF001
    if operator._fast_mode:  # noqa: SLF001
        return (
            f"{'auto -> ' if requested == 'auto' else ''}{chosen} [CompiledCellSolver]"
        )
    solver = (
        type(operator.solver).__name__
        if operator.solver is not None
        else ("SuperLU" if chosen == "lu" else "none")
    )
    prefix = "auto -> " if requested == "auto" else ""
    return f"{prefix}{chosen} [{solver}]"


def _iterations(operator: Any, kind: str) -> int | None:
    if kind == "cell":
        value = getattr(operator, "iterations", None)
        return int(value) if value else None
    solver = operator.solver
    value = getattr(solver, "iterations", None)
    return int(value) if value else None


def _unknowns(operator: Any, kind: str) -> int:
    if kind == "cell":
        floating = len(getattr(operator, "_floating", ()))  # noqa: SLF001
        return int(operator.free.size) + floating
    return int(operator.free.size)


def _build(case: Case, mesh: AMRHierarchy, backend: str) -> tuple[Any, np.ndarray]:
    faces = _faces(mesh)
    if case.kind == "nodal":
        operator: Any = NodalPoisson(mesh, faces=faces, backend=backend)
        return operator, operator.nodes.coordinates.T
    operator = CellOperator(mesh, faces=faces, diffusion=1.0, backend=backend)
    return operator, operator.cells.centers.T


def run_case(
    case: Case, backend: str, solves: int = 3, warmup: bool = True
) -> dict[str, Any]:
    """Time setup, first solve and ``solves`` further solves of one case and backend."""
    row: dict[str, Any] = {
        "case": case.name,
        "kind": case.kind,
        "backend": backend,
        "status": "ok",
        "reason": "",
        "unknowns": None,
        "path": "",
        "iterations": None,
        "setup_s": None,
        "first_solve_s": None,
        "repeat_solve_s": None,
        "repeat_solve_samples_s": [],
    }
    try:
        mesh = case.make_mesh()
        if warmup:
            try:
                warm, warm_points = _build(case, mesh, backend)
                warm.solve(_source(warm_points, case.center, case.width, 0))
                del warm, warm_points
            except Exception:  # noqa: BLE001 - the measured attempt reports the refusal
                pass
        start = time.perf_counter()
        faces = _faces(mesh)
        if case.kind == "nodal":
            operator: Any = NodalPoisson(mesh, faces=faces, backend=backend)
        else:
            operator = CellOperator(mesh, faces=faces, diffusion=1.0, backend=backend)
        row["setup_s"] = time.perf_counter() - start
        if case.kind == "nodal":
            points = operator.nodes.coordinates.T
        else:
            points = operator.cells.centers.T
        row["unknowns"] = _unknowns(operator, case.kind)
        row["path"] = _path(operator, case.kind, backend)
        right_hand_side = _source(points, case.center, case.width, 0)
        start = time.perf_counter()
        potential = operator.solve(right_hand_side)
        row["first_solve_s"] = time.perf_counter() - start
        if not np.all(np.isfinite(potential)):
            raise FloatingPointError("the potential is not finite")
        row["iterations"] = _iterations(operator, case.kind)
        samples = []
        for phase in range(1, solves + 1):
            right_hand_side = _source(points, case.center, case.width, phase)
            start = time.perf_counter()
            potential = operator.solve(right_hand_side)
            samples.append(time.perf_counter() - start)
            if not np.all(np.isfinite(potential)):
                raise FloatingPointError("the potential is not finite")
        row["repeat_solve_samples_s"] = samples
        row["repeat_solve_s"] = float(statistics.median(samples)) if samples else None
        row["iterations"] = _iterations(operator, case.kind)
    except Exception as error:  # noqa: BLE001 - a scorecard row records failures
        row["status"] = "error"
        row["reason"] = f"{type(error).__name__}: {error}"
    return row


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{1e3 * value:.2f}"


def format_table(rows: list[dict[str, Any]]) -> str:
    """A Markdown table of the measured rows, then the refused or failed ones."""
    header = (
        "| Case | Backend | Unknowns | Path | Setup (ms) | First solve (ms) "
        "| Repeat solve (ms) | Iterations |"
    )
    lines = [header, "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    failed = []
    for row in rows:
        if row["status"] != "ok":
            failed.append(row)
            continue
        lines.append(
            f"| {row['case']} | {row['backend']} | {row['unknowns']} | {row['path']} "
            f"| {_ms(row['setup_s'])} | {_ms(row['first_solve_s'])} "
            f"| {_ms(row['repeat_solve_s'])} "
            f"| {row['iterations'] if row['iterations'] is not None else '-'} |"
        )
    if failed:
        lines += ["", "## Refused or failed", ""]
        for row in failed:
            lines.append(f"- `{row['case']}` / `{row['backend']}`: {row['reason']}")
    ok = [row for row in rows if row["status"] == "ok"]
    if ok:
        slow_setup = max(ok, key=lambda row: row["setup_s"])
        slow_solve = max(
            (row for row in ok if row["repeat_solve_s"] is not None),
            key=lambda row: row["repeat_solve_s"],
        )
        lines += [
            "",
            "## Slowest",
            "",
            f"- Setup: `{slow_setup['case']}` / `{slow_setup['backend']}` "
            f"({_ms(slow_setup['setup_s'])} ms)",
            f"- Repeated solve: `{slow_solve['case']}` / `{slow_solve['backend']}` "
            f"({_ms(slow_solve['repeat_solve_s'])} ms)",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Run the selected cases and print the scorecard table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--solves", type=int, default=3, help="repeated solves after the first"
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="case names or glob patterns to run (default: all)",
    )
    parser.add_argument(
        "--backends", nargs="*", default=None, help="backend names to run"
    )
    parser.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        help="skip the untimed warm-up that loads cached compiled kernels",
    )
    parser.add_argument(
        "--json", type=Path, default=None, help="write the rows as JSON"
    )
    parser.add_argument(
        "--markdown", type=Path, default=None, help="write the table as Markdown"
    )
    args = parser.parse_args(argv)
    selected = []
    for case in CASES:
        if args.cases and not any(
            fnmatch.fnmatchcase(case.name, pattern) for pattern in args.cases
        ):
            continue
        for backend in case.backends:
            if args.backends and backend not in args.backends:
                continue
            selected.append((case, backend))
    rows = [
        run_case(case, backend, args.solves, args.warmup) for case, backend in selected
    ]
    table = format_table(rows)
    print(table, end="")
    if args.markdown is not None:
        args.markdown.write_text(table)
    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
