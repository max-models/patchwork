"""Turn the shootout JSON lines into Markdown tables (spike 7.4, #1603)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> list[dict]:
    """The JSON rows of ``path``."""
    rows = []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("task") == "shootout":
            rows.append(row)
    return rows


def table(rows: list[dict], title: str) -> list[str]:
    """One Markdown table of build/solve ms (iterations, RSS MB) per config and n."""
    sel = [r for r in rows if r.get("status") == "ok"]
    ns = sorted({r["n"] for r in sel})
    configs = sorted({r["config"] for r in sel})
    lines = [f"### {title}", ""]
    lines.append("| config | " + " | ".join(f"n={n}" for n in ns) + " |")
    lines.append("|---|" + "---|" * len(ns))
    for config in configs:
        cells = []
        for n in ns:
            found = [r for r in sel if r["config"] == config and r["n"] == n]
            if not found:
                cells.append("-")
                continue
            r = found[0]
            iterations = r.get("iterations")
            if isinstance(iterations, (list, tuple)) and iterations:
                kind = f"{iterations[0]} it" if iterations[0] is not None else "direct"
            elif iterations is None:
                kind = "direct"
            else:
                kind = f"{iterations} it"
            cells.append(
                f"{1000 * r['build_s']:.1f} / {1000 * r['solve_s']:.1f} ms "
                f"({kind}, {r.get('peak_sum_mb', r.get('peak_rank_mb', 0.0)):.0f} MB)"
            )
        lines.append(f"| {config} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def section(rows: list[dict], problem: str, source: str, **filters) -> list[str]:
    """Collect the rows of a problem/source with extra equality filters."""
    sel = []
    for r in rows:
        if r["problem"] != problem or r["source"] != source:
            continue
        if any(r.get(key) != value for key, value in filters.items()):
            continue
        sel.append(r)
    if not sel:
        return []
    title = f"{problem} {source} " + " ".join(f"{k}={v}" for k, v in filters.items())
    return table(sel, title)


def main() -> None:
    """Print the Markdown tables of the result file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    rows = load(args.path)
    lines = [
        "# Solver backend shootout (spike 7.4, #1603)",
        "",
        "Each cell is setup / median repeated solve (iterations, peak RSS summed over ranks), "
        "from `benchmarks/amrex/shootout_solvers.py`; the full rows are in `shootout.jsonl`.",
        "",
        "Sources: `devel` = origin/devel `381a140` (with #151); "
        "`pr157-9f03083` = PR #157 (split multigrid Chebyshev-f32 + FMG, auto); "
        "`pr2.1-917ce40` = branch `max/amrex-cell-operator` (CellOperator iterative backends).",
        "",
    ]
    specs = [
        ("nodal", "devel", {"ndim": 2, "ranks": 1, "nlevels": 3, "placement": "all"}),
        (
            "nodal",
            "pr157-9f03083",
            {"ndim": 2, "ranks": 1, "nlevels": 3, "placement": "all"},
        ),
        ("nodal", "devel", {"ndim": 3, "ranks": 1, "nlevels": 3, "placement": "all"}),
        (
            "nodal",
            "pr157-9f03083",
            {"ndim": 3, "ranks": 1, "nlevels": 3, "placement": "all"},
        ),
        (
            "cell",
            "pr2.1-917ce40",
            {"ndim": 2, "ranks": 1, "nlevels": 3, "placement": "all"},
        ),
        (
            "nodal",
            "devel",
            {"ndim": 3, "ranks": 2, "nlevels": 3, "n": 64, "placement": "balanced"},
        ),
        (
            "nodal",
            "devel",
            {"ndim": 3, "ranks": 4, "nlevels": 3, "n": 64, "placement": "balanced"},
        ),
        (
            "nodal",
            "pr157-9f03083",
            {"ndim": 3, "ranks": 2, "nlevels": 3, "n": 64, "placement": "balanced"},
        ),
        (
            "nodal",
            "pr157-9f03083",
            {"ndim": 3, "ranks": 4, "nlevels": 3, "n": 64, "placement": "balanced"},
        ),
        ("block", "devel", {"ndim": 2, "n": 128}),
        ("block", "devel", {"ndim": 3, "n": 32}),
        ("block", "devel", {"ndim": 3, "n": 64}),
        ("nodal", "devel", {"nlevels": 1}),
        ("nodal-body", "devel", {}),
    ]
    for problem, source, filters in specs:
        lines += section(rows, problem, source, **filters)
    # non-ok statuses
    failed = [r for r in rows if r.get("status") != "ok"]
    lines += ["## Unavailable or failed configurations", ""]
    seen = set()
    for r in failed:
        key = (
            r["problem"],
            r["source"],
            r["config"],
            r["n"],
            r["status"],
            r["reason"][:80],
        )
        if key in seen:
            continue
        seen.add(key)
        reason = " ".join(str(r.get("reason", "")).split())[:220]
        lines.append(
            f"- {r['problem']} {r['ndim']}D n={r['n']} {r['source']} "
            f"{r['config']} ({r['ranks']} ranks): {r['status']}: {reason}"
        )
    lines.append("")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
