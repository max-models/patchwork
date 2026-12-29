"""The warm-start benchmark's rows, paths and table."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _script():
    """The benchmark script under ``benchmarks/warm_start`` as a module."""
    file = ROOT / "benchmarks" / "warm_start" / "warm_start.py"
    spec = importlib.util.spec_from_file_location("warm_start_benchmark", file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_lu_row_and_the_warm_multigrid_row_differ_in_iterations() -> None:
    benchmark = _script()
    case = benchmark.Case("nodal-8", "nodal", 8, "tiny refined box")
    lu = benchmark.run_row(case, 0.02, benchmark.Backend("lu", "lu"), solves=3)
    assert lu["status"] == "ok"
    assert lu["unknowns"] > 0
    assert lu["path"] == "lu [LaggedLU]"
    assert lu["iterations"] is None
    assert lu["setup_s"] > 0.0
    assert lu["repeat_solve_s"] >= 0.0
    assert lu["sequence_s"] >= lu["setup_s"] + lu["first_solve_s"]
    warm = benchmark.run_row(
        case, 0.02, benchmark.Backend("multigrid-w4", "multigrid", 4), solves=3
    )
    assert warm["status"] == "ok"
    assert warm["path"] == "multigrid [StencilMultigrid]"
    assert isinstance(warm["iterations"], int)
    assert warm["iterations"] >= 0
    assert len(warm["iteration_samples"]) == 3
    assert all(isinstance(count, int) for count in warm["iteration_samples"])


def test_the_cell_row_uses_the_general_multigrid_below_the_compiled_limit() -> None:
    benchmark = _script()
    case = benchmark.Case("cell-8", "cell", 8, "tiny refined box")
    row = benchmark.run_row(
        case, 0.0, benchmark.Backend("multigrid-w4", "multigrid", 4), solves=2
    )
    assert row["status"] == "ok"
    assert row["path"] == "multigrid [CellMultigrid]"
    assert row["unknowns"] == 8 * 8 - 4 * 4 + 8 * 8
    assert row["iterations"] == 0
    assert all(count == 0 for count in row["iteration_samples"])


def test_a_failure_stays_in_the_table_with_its_reason() -> None:
    benchmark = _script()
    case = benchmark.Case("bogus-8", "bogus", 8, "no such operator")
    row = benchmark.run_row(case, 0.0, benchmark.Backend("lu", "lu"), solves=1)
    assert row["status"] == "error"
    assert "Error" in row["reason"]
    table = benchmark.format_table([row], solves=1)
    assert "Refused or failed" in table
    assert "`bogus-8` / lu" in table
    assert row["reason"] in table
