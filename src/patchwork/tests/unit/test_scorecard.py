"""The solver scorecard's runner, paths and table."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from patchwork import AMRHierarchy

ROOT = Path(__file__).resolve().parents[4]


def _script():
    """The scorecard script of ``benchmarks/`` as a module."""
    file = ROOT / "benchmarks" / "scorecard" / "scorecard.py"
    spec = importlib.util.spec_from_file_location("scorecard", file)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[file.stem] = module
    spec.loader.exec_module(module)
    return module


def test_a_row_records_the_path_and_both_solve_times() -> None:
    scorecard = _script()
    case = scorecard.Case(
        "tiny-box",
        "nodal",
        lambda: AMRHierarchy((8, 8)),
        (0.5, 0.5),
        0.05,
        ("lu",),
        "8 x 8 box",
    )
    row = scorecard.run_case(case, "lu", solves=2, warmup=False)
    assert row["status"] == "ok"
    assert row["unknowns"] == 49
    assert row["path"] == "lu [LaggedLU]"
    assert row["setup_s"] > 0.0
    assert row["first_solve_s"] > 0.0
    assert row["repeat_solve_s"] > 0.0
    assert len(row["repeat_solve_samples_s"]) == 2


def test_a_cell_row_counts_its_unknowns_and_direct_path() -> None:
    scorecard = _script()
    case = scorecard.Case(
        "tiny-cell",
        "cell",
        lambda: AMRHierarchy((6, 6)),
        (0.5, 0.5),
        0.05,
        ("lu",),
        "6 x 6 box",
    )
    row = scorecard.run_case(case, "lu", solves=1, warmup=False)
    assert row["status"] == "ok"
    assert row["unknowns"] == 36
    assert row["path"] == "lu [SuperLU]"
    assert row["iterations"] is None
    assert len(row["repeat_solve_samples_s"]) == 1


def test_the_table_prints_failures_with_their_reason(tmp_path: Path) -> None:
    scorecard = _script()
    case = scorecard.Case(
        "tiny-refused",
        "cell",
        lambda: AMRHierarchy((4, 4)),
        (0.5, 0.5),
        0.05,
        ("fft",),
        "4 x 4 box",
    )
    row = scorecard.run_case(case, "fft", solves=1, warmup=False)
    assert row["status"] == "error"
    assert "ValueError" in row["reason"]
    table = scorecard.format_table([row])
    assert "Refused or failed" in table
    assert "tiny-refused" in table
    assert "fft" in table
    output = tmp_path / "table.md"
    output.write_text(table)
    assert output.read_text() == table
