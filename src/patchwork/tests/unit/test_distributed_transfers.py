"""Deposits, fetches and sums on `DistributedNodes`, on one rank and under ``mpirun``."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from cunumpy import kernel_testing

from patchwork.spaces.distributed_nodes import sparse_zeros
from patchwork.tests.unit import _mpi_transfers_job

JOB = Path(_mpi_transfers_job.__file__)
MPIRUN = shutil.which("mpirun")


def _run(command: list[str], backend: str) -> None:
    """Run the job; ``timeout`` also ends ranks that wait for each other."""
    env = os.environ | {"OMP_NUM_THREADS": "1"}
    if backend == "cupy":
        env |= {"CUNUMPY_BACKEND": "cupy", "CUNUMPY_FAKE_CUPY": "1"}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env |= {"OMPI_ALLOW_RUN_AS_ROOT": "1", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM": "1"}
    limit = ["timeout", "-k", "5", "120"] if shutil.which("timeout") else []
    result = subprocess.run(
        [*limit, *command, sys.executable, str(JOB)],
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


def test_one_rank_gives_what_the_whole_nodes_give(capsys) -> None:
    _mpi_transfers_job.main()
    assert "MPI_JOB_OK" in capsys.readouterr().out


needs_emulator = pytest.mark.skipif(
    kernel_testing.emulation_compiler() is None, reason="no C++ compiler"
)


@needs_emulator
def test_points_on_the_gpu() -> None:
    """With cunumpy's stand-in for CuPy, in a new process."""
    _run([], "cupy")


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize(
    ("ranks", "backend"),
    [
        (2, "numpy"),
        (3, "numpy"),
        (4, "numpy"),
        pytest.param(2, "cupy", marks=needs_emulator),
    ],
)
def test_every_rank_gives_what_the_whole_nodes_give(ranks: int, backend: str) -> None:
    """No rank builds the nodes of the whole mesh; see the job's docstring."""
    assert MPIRUN is not None
    _run([MPIRUN, "-n", str(ranks), "--oversubscribe"], backend)


def test_sparse_zeros_are_zeros_that_can_be_written() -> None:
    lattice = sparse_zeros((300, 5))
    assert lattice.dtype == np.int64 and lattice.shape == (300, 5)
    assert not lattice.any()
    lattice[7, 2] = 3
    assert lattice.sum() == 3
    assert sparse_zeros((0, 4)).shape == (0, 4)
