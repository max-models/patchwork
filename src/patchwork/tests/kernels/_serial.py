"""Run the serial Python checks of the kernel tests in a child process."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from cunumpy.kernel_testing import MPI_LAUNCHER_PREFIXES
from maybempi import MPI, OVERRIDE_VARIABLE


def run_serial_python(
    code: str, *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    """Run ``code`` in a child process that does not join the parent's MPI job.

    The kernel checks that spawn a child are serial, so under MPI they run on
    rank 0 only. The child gets no launcher variables and ``MAYBEMPI=0``, so
    importing ``patchwork`` in it cannot start a second MPI session in the same
    job.
    """
    comm = MPI.COMM_WORLD
    if comm.Get_size() > 1 and comm.Get_rank() != 0:
        pytest.skip("serial child process runs on MPI rank 0")
    child_env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(MPI_LAUNCHER_PREFIXES)
    }
    if env:
        child_env.update(env)
    child_env[OVERRIDE_VARIABLE] = "0"
    return subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", code],
        env=child_env,
        capture_output=True,
        text=True,
    )
