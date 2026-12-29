"""The scaling campaign: its job scripts on a cluster preset, its patches and its report."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
from scope_profiler.jobs import load_clusters
from scope_profiler.jobs.config import load_case_config, run_case_config

ROOT = Path(__file__).resolve().parents[4]
CASES = ("poisson_3d", "halos", "markers", "amr_pic")
pytestmark = pytest.mark.skipif(
    not (ROOT / "profiling").is_dir(), reason="needs a checkout of the repository"
)


def script(path: str):
    """A script of ``benchmarks/`` as a module."""
    file = ROOT / "benchmarks" / path
    spec = importlib.util.spec_from_file_location(file.stem, file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = module
    spec.loader.exec_module(module)
    return module


def option(args: list[str], name: str, default: int) -> int:
    """The value of ``--name`` in ``args``."""
    return int(args[args.index(name) + 1]) if name in args else default


@pytest.mark.parametrize("case", [*CASES, "smoke"])
def test_the_job_scripts_fit_the_nodes_of_the_preset(case, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HPC_SYSTEM", "pitagora")
    folder = ROOT / ("benchmarks/scaling" if case == "smoke" else "profiling")
    load_clusters(ROOT / "profiling" / "clusters" / "pitagora.toml")
    cases = run_case_config(folder / f"{case}.toml", scheduler="dry-run")
    jobs = [job for one in cases for job in one.job_infos]
    assert jobs
    for job in jobs:
        subprocess.run(["bash", "-n", job["job_script_path"]], check=True)
        pragmas = job["sbatch"]
        threads = pragmas.get("cpus_per_task", 1)
        assert threads == int(job["env"].get("OMP_NUM_THREADS", 1))
        assert pragmas["ntasks_per_node"] * threads <= 256
        assert pragmas["nodes"] * pragmas["ntasks_per_node"] == job["ntasks"]
        assert pragmas["partition"] == "dcgp_fua_prod"
        assert pragmas["mem"] == "0"
        assert "account" not in pragmas


@pytest.mark.parametrize("case", ["poisson_3d", "halos", "markers"])
def test_a_rank_of_the_largest_run_has_a_patch(case):
    profiled = script("amrex/profiled.py")
    config = load_case_config(ROOT / "profiling" / f"{case}.toml")
    for launch in config["launch"]:
        ranks = max(launch["ntasks"])
        for name, variant in config["variants"].items():
            args = [*variant["args"], *launch["args"]]
            ndim, box = option(args, "--ndim", 2), option(args, "--box", 64)
            tile = option(args, "--tile", 0)
            n = option(args, "--n", 64)
            if "--weak" in args:
                n = profiled.weak(n, ndim, 2 * tile or 8, ranks)
            if tile:
                levels = {
                    0: profiled.boxes(0, n, box, ndim),
                    1: profiled.boxes(n // 2, 3 * n // 2, tile, ndim),
                }
            else:
                levels = profiled.nested(n, 3, box, ndim)
            if case == "poisson_3d" and name == "strong":
                continue  # its rows are split by unknowns, not by patches
            rule = profiled.placement("hilbert", levels, ranks)
            used = {rule(level, box) for level in levels for box in levels[level]}
            assert len(used) == ranks, (name, ranks)


def row(code: str, ranks: int, threads: int, solve: float, points: int) -> dict:
    """The JSON line of a solve."""
    return {
        "code": code,
        "mode": "nodal",
        "ndim": 3,
        "ranks": ranks,
        "threads": threads,
        "scaling": "strong",
        "n_cell": 64,
        "points": points,
        "build_s": 1.0,
        "first_solve_s": 1.0,
        "solve_s": solve,
        "peak_mb": 100.0 * ranks,
    }


def test_the_report_has_efficiency_ratio_memory_and_failures(tmp_path):
    report = script("scaling/report.py")
    results = [
        (1, row("patchwork", 1, 1, 0.8, 1000)),
        (2, row("patchwork", 2, 1, 0.5, 1000)),
        (1, row("patchwork", 1, 2, 0.5, 1000)),
        (2, row("amrex", 2, 1, 1.0, 1100)),
        (4, row("patchwork", 1, 1, 0.8, 1000)),  # the ranks did not find each other
    ]
    runs = []
    for number, (ntasks, result) in enumerate(results):
        folder = tmp_path / "case" / f"run{number:02d}"
        folder.mkdir(parents=True)
        (folder / "run_metadata.json").write_text(
            json.dumps({"application_metadata": result})
        )
        runs.append(
            {
                "ntasks": ntasks,
                "metadata": {"code": result["code"]},
                "run_metadata": f"{folder.name}/run_metadata.json",
            }
        )
    runs.append({"ntasks": 8, "metadata": {}, "failed": True, "state": "OUT_OF_MEMORY"})
    (tmp_path / "case" / "case_metadata.json").write_text(
        json.dumps({"general_information": {"label": "poisson"}, "runs": runs})
    )
    rows, problems = report.read([tmp_path])
    assert len(rows) == 4
    assert [text.split(": ")[1] for text in problems] == [
        "MPI saw 1 ranks",
        "OUT_OF_MEMORY",
    ]
    lines = report.tables(rows).splitlines()
    solve = lines[lines.index("### Solve") + 2 :]
    assert solve[2] == "| 1 | 64 | 800 | 100 % |  |  |  |  |  |  |"[: len(solve[2])]
    # 2 cores: 0.8 / (2 x 0.5), 0.5 of AMReX's second; 2 threads count against one core too
    assert solve[3].startswith("| 2 | 64 | 500 | 80 % | 0.50 | 500 | 80 % | 0.50 |")
    memory = lines[lines.index("### Largest peak memory of a rank") + 2 :]
    assert memory[3] == "| 2 | 200 | 100 | 200 |"


def test_the_efficiency_counts_the_work_of_a_rounded_weak_case():
    report = script("scaling/report.py")
    points = {"patchwork": {1: {"work": 100, "s": 1.0}, 4: {"work": 440, "s": 1.1}}}
    assert report.efficiency(points, "patchwork", 4, "s") == pytest.approx(1.0)
