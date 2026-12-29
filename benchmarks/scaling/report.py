"""Tables of a scaling campaign: time, parallel efficiency, ratio to AMReX and memory of a rank.

    python benchmarks/scaling/report.py _profiling_jobs/packaged > scaling.md

Reads what ``scope-profiler jobs`` packaged (``run_metadata.json`` of every run, and the failed
runs of ``case_metadata.json``) below the given folders. The efficiency is the work per second and
core over that of the same code on its fewest cores, with the unknowns, cells or markers as
the work: a weak case rounds its cells per axis, so its work per core is not constant. The ratio is
patchwork over AMReX on the same number of cores.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

#: per kind of run: its title, the field with its work and its timed parts
KINDS = {
    "poisson": (
        "B2: nodal Poisson",
        "points",
        {"build_s": "setup", "first_solve_s": "first solve", "solve_s": "solve"},
    ),
    "halo": (
        "B4: halos and restriction",
        "cells",
        {"first_s": "first fill", "fill_s": "fill", "restrict_s": "restrict"},
    ),
    "markers": (
        "B6: markers",
        "markers",
        {
            "migrate_s": "migrate",
            "deposit_s": "deposit",
            "gather_s": "gather",
            "sort_s": "sort",
        },
    ),
    "pic": ("PIC cycle on an adaptive mesh", "markers", {"step_s": "step"}),
}


def kind(row: dict) -> str | None:
    """The kind of run a JSON line comes from."""
    if row.get("mode") == "nodal":
        return "poisson"
    if row.get("mode") == "halo":
        return "halo"
    if "migrate_s" in row:
        return "markers"
    return "pic" if "step_s" in row else None


def series(row: dict) -> str:
    """The code of a run, with its mesh and its threads: a column of the tables."""
    name = "AMReX" if row["code"] == "amrex" else "patchwork"
    if row.get("method"):
        name = f"{row['method']}, {row['placement']}"
    return name + (f", {row['threads']} threads" if row["threads"] > 1 else "")


def unthreaded(name: str) -> str:
    """The name of a series without its threads."""
    return re.sub(r", \d+ threads$", "", name)


def read(folders: list[Path]) -> tuple[list[dict], list[str]]:
    """The JSON lines of all packaged runs, and a sentence for each run without a usable one."""
    rows, problems = [], []
    for folder in folders:
        for path in sorted(folder.rglob("case_metadata.json")):
            case = json.loads(path.read_text())
            label = case["general_information"]["label"]
            for run in case["runs"]:
                name = f"{label}, {run['ntasks']} ranks, {', '.join(run['metadata'].values())}"
                if run.get("failed"):
                    problems.append(f"{name}: {run['state']}")
                    continue
                record = json.loads((path.parent / run["run_metadata"]).read_text())
                row = record["application_metadata"]
                if not row or kind(row) is None:
                    problems.append(f"{name}: no result line")
                elif row["ranks"] != run["ntasks"]:
                    # each process ran alone: the launcher does not fit the MPI library
                    problems.append(f"{name}: MPI saw {row['ranks']} ranks")
                else:
                    rows.append(row)
    return rows, problems


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def efficiency(
    points: dict[str, dict[int, dict]], name: str, cores: int, metric: str
) -> float:
    """The work per second and core of series ``name``, over that of its code on the fewest cores.

    Series that differ only in their threads share that reference: 4 threads count against
    one rank with one thread.
    """

    def rate(point: dict, cores: int) -> float:
        return point["work"] / (point[metric] * cores)

    reference, fewest = name, min(points[name])
    for other, by_cores in points.items():
        if unthreaded(other) == unthreaded(name) and min(by_cores) < fewest:
            reference, fewest = other, min(by_cores)
    return rate(points[name][cores], cores) / rate(points[reference][fewest], fewest)


def tables(rows: list[dict]) -> str:
    """The tables of every case: one per timed part, one for the memory."""
    cases = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        found = kind(row)
        assert found is not None
        case = (found, row.get("ndim", 2), row["scaling"])
        cases[case][series(row)][row["ranks"] * row["threads"]].append(row)
    out = []
    for (found, ndim, scaling), by_series in sorted(cases.items()):
        title, work, parts = KINDS[found]
        out.append(f"## {title}, {ndim}D, {scaling} scaling\n")
        # the median over repeated campaigns
        points = {
            name: {
                cores: {
                    "work": runs[0][work],
                    "n": runs[0].get("n_cell"),
                    **{
                        key: statistics.median(run[key] for run in runs)
                        for key in (*parts, "peak_mb")
                        if key in runs[0]
                    },
                }
                for cores, runs in by_cores.items()
            }
            for name, by_cores in by_series.items()
        }
        names = sorted(points, key=lambda name: (name.startswith("AMReX"), name))
        all_cores = sorted(
            {cores for by_cores in points.values() for cores in by_cores}
        )
        cells = {
            cores: next(p[cores]["n"] for p in points.values() if cores in p)
            for cores in all_cores
        }
        for metric, label in parts.items():
            having = [n for n in names if any(metric in p for p in points[n].values())]
            header = ["cores", "cells per axis"]
            for name in having:
                header += [f"{name}, ms", "efficiency"]
                if name != "AMReX" and "AMReX" in having:
                    header.append("/ AMReX")
            body = []
            for cores in all_cores:
                line = [str(cores), str(cells[cores] or "")]
                for name in having:
                    point = points[name].get(cores)
                    ratio = name != "AMReX" and "AMReX" in having
                    if point is None:
                        line += [""] * (3 if ratio else 2)
                        continue
                    line += [
                        f"{1e3 * point[metric]:.3g}",
                        f"{100 * efficiency(points, name, cores, metric):.0f} %",
                    ]
                    if ratio:
                        other = points["AMReX"].get(cores)
                        line.append(
                            f"{point[metric] / other[metric]:.2f}" if other else ""
                        )
                body.append(line)
            out += [f"### {label.capitalize()}\n", table(header, body) + "\n"]
        body = [
            [str(cores)]
            + [
                f"{points[name][cores]['peak_mb']:.0f}" if cores in points[name] else ""
                for name in names
            ]
            for cores in all_cores
        ]
        header = ["cores", *(f"{name}, MB" for name in names)]
        out += ["### Largest peak memory of a rank\n", table(header, body) + "\n"]
    return "\n".join(out)


def main() -> None:
    """Print the tables and the runs that are missing from them."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("folders", type=Path, nargs="+")
    rows, problems = read(parser.parse_args().folders)
    if not rows and not problems:
        raise SystemExit("no packaged runs of scope-profiler jobs in these folders")
    print(tables(rows))
    if problems:
        print("## Runs without a result\n")
        print("\n".join(f"- {problem}" for problem in problems))


if __name__ == "__main__":
    main()
