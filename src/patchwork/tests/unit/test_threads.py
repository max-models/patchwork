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


def _digest(threads: int, ranks: int = 0) -> str:
    """The job's digest with ``threads`` threads (0: built without OpenMP)."""
    env = os.environ | {
        "PATCHWORK_OPENMP": "1" if threads else "0",
        "OMP_NUM_THREADS": str(threads or 4),
    }
    command = [sys.executable, str(JOB)]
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
    lines = [line for line in result.stdout.splitlines() if line.startswith("DIGEST")]
    assert result.returncode == 0 and len(lines) == 1, (
        result.stdout[-2000:] + result.stderr[-2000:]
    )
    return lines[0]


def test_halos_and_restriction_do_not_depend_on_the_threads() -> None:
    """To the last bit: cells and nodes, 1D to 3D, small and large, periodic or not."""
    serial = _digest(0)
    for threads in (1, 2, 4):
        assert _digest(threads) == serial, threads


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
def test_ranks_with_threads_agree_also_when_oversubscribed() -> None:
    """Two ranks with 1 to 4 threads; then more threads in all than cores."""
    serial = _digest(0, ranks=2)
    for threads in (1, 2, 4, (os.cpu_count() or 4) + 1):
        assert _digest(threads, ranks=2) == serial, threads
