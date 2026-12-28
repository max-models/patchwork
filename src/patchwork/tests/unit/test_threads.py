"""The halo and restriction kernels give the serial values at every thread count."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from cunumpy.kernel_testing import emulation_compiler

JOB = Path(__file__).with_name("_threads_job.py")
MPIRUN = shutil.which("mpirun")

pytestmark = pytest.mark.skipif(emulation_compiler() is None, reason="no C++ compiler")


def _job(threads: int, ranks: int = 0, *arguments: str) -> str:
    """The job's line with ``threads`` threads (0: built without OpenMP)."""
    env = os.environ | {
        "PATCHWORK_OPENMP": "1" if threads else "0",
        "OMP_NUM_THREADS": str(threads or 4),
    }
    command = [sys.executable, str(JOB), *arguments]
    if ranks:
        command = [
            str(MPIRUN),
            "-n",
            str(ranks),
            "--bind-to",
            "none",
            "--oversubscribe",
            *command,
        ]
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            env |= {
                "OMPI_ALLOW_RUN_AS_ROOT": "1",
                "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1",
            }
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=300, check=False, env=env
    )
    word = arguments[0].upper() if arguments else "DIGEST"
    lines = [line for line in result.stdout.splitlines() if line.startswith(word)]
    assert result.returncode == 0 and len(lines) == 1, (
        result.stdout[-2000:] + result.stderr[-2000:]
    )
    return lines[0]


@pytest.mark.slow
def test_halos_and_restriction_do_not_depend_on_the_threads(monkeypatch) -> None:
    """To the last bit: cells and nodes, 1D to 3D, small and large, periodic or not."""
    serial = _job(0)
    for threads in (1, 2, 4):
        assert _job(threads) == serial, threads
    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")  # OpenMP gives two of the four threads
    assert _job(4) == serial


@pytest.mark.skipif(sys.platform != "linux", reason="counts threads in /proc")
def test_large_cases_start_the_threads_and_small_ones_do_not() -> None:
    found = _job(3, 0, "started")
    assert found == "STARTED halo_apply halo_planned local_halo restrict"


@pytest.mark.skipif(sys.platform != "linux", reason="forks")
def test_a_forked_child_finishes() -> None:
    assert _job(3, 0, "forked") == "FORKED 0"


needs_mpi = pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)


@needs_mpi
@pytest.mark.skipif(sys.platform != "linux", reason="counts threads in /proc")
def test_the_kernels_used_between_ranks_start_the_threads_too() -> None:
    found = _job(3, 2, "started").split()
    assert {"halo_grouped", "restrict_means"} <= set(found)


@pytest.mark.slow
@needs_mpi
def test_ranks_with_threads_agree_also_when_oversubscribed() -> None:
    """Two ranks with 1 to 4 threads; then more threads in all than cores."""
    serial = _job(0, ranks=2)
    for threads in (1, 2, 4, (os.cpu_count() or 4) + 1):
        assert _job(threads, ranks=2) == serial, threads
