"""Distributed 3D nodal Poisson scaling: numbering, auto resolution and edges."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from patchwork import (
    AMRHierarchy,
    AutoBackend,
    Neumann,
    NodalPoisson,
    PetscBackend,
)
from patchwork.solvers import nodal_poisson
from patchwork.solvers.backends import AMGBackend
from patchwork.solvers.distributed_multigrid import DistributedMultigridBackend
from patchwork.tests.unit import _mpi_nodal_3d_job

JOB = Path(_mpi_nodal_3d_job.__file__)
MPIRUN = shutil.which("mpirun")


def test_one_rank_passes_the_3d_job() -> None:
    _mpi_nodal_3d_job.main()


@pytest.mark.skipif(
    MPIRUN is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize(
    "ranks",
    [
        pytest.param(2, marks=pytest.mark.slow),
        3,
        pytest.param(4, marks=pytest.mark.slow),
    ],
)
def test_the_3d_job_on_several_ranks(ranks: int) -> None:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(JOB)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


def _refined_2d(size: int = 48) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(size, size))
    mesh.add_patch(
        level=1, box=((size // 2, size * 3 // 2), (size // 2, size * 3 // 2))
    )
    return mesh


def test_auto_resolves_by_size_and_takes_the_refined_path() -> None:
    small = NodalPoisson(AMRHierarchy(base_shape=(8, 8)), backend="auto")
    assert small.backend.choose(small.system).name == "fft"
    large = NodalPoisson(_refined_2d(), backend="auto")
    assert large.backend.choose(large.system).name == "distributed-multigrid"
    assert "distributed-multigrid" in large.backend.reason


def test_auto_falls_back_and_says_so_when_geometric_multigrid_refuses(monkeypatch):
    from patchwork.solvers import backends

    monkeypatch.setattr(backends, "AUTO_LU_UNKNOWNS", 0)
    system = NodalPoisson(_refined_2d(8)).system
    monkeypatch.setattr(
        DistributedMultigridBackend,
        "unsupported",
        lambda self, _system: "mapped patches are not supported",
    )
    auto = AutoBackend()

    import patchwork.solvers.distributed as distributed

    monkeypatch.setattr(distributed, "has_petsc", lambda: True)
    chosen, reason = auto.resolve(system)
    assert isinstance(chosen, PetscBackend)
    assert "falls back to PETSc" in reason

    monkeypatch.setattr(distributed, "has_petsc", lambda: False)
    monkeypatch.setitem(sys.modules, "pyamg", types.ModuleType("pyamg"))
    chosen, reason = auto.resolve(system)
    assert isinstance(chosen, AMGBackend)
    assert "pyamg" in reason

    monkeypatch.setitem(sys.modules, "pyamg", None)
    with pytest.raises(ValueError, match="PETSc"):
        auto.resolve(system)


def test_singular_loose_solve_keeps_the_zero_mean_gauge() -> None:
    mesh = AMRHierarchy(base_shape=(8, 8))
    faces = {
        f"{axis}_{side}": Neumann(0.0) for axis in "xy" for side in ("lower", "upper")
    }
    solver = NodalPoisson(
        mesh,
        faces=faces,
        backend=DistributedMultigridBackend(rtol=1e-4),
    )
    x, y = solver.nodes.coordinates.T
    values = np.exp(-((x - 0.4) ** 2 + (y - 0.5) ** 2) / 0.05)
    weights = np.asarray(solver.volumes, dtype=float)
    values -= float(values @ weights) / float(weights.sum())
    solution = solver.solve(values)
    mean = float(solution[solver.unknowns] @ weights[solver.unknowns]) / float(
        weights[solver.unknowns].sum()
    )
    assert abs(mean) < 1e-12


def test_auto_on_device_arrays_says_it_solves_on_the_host(monkeypatch) -> None:
    solver = NodalPoisson(_refined_2d(8), backend="auto")
    x, y = solver.nodes.coordinates.T
    source = np.exp(-((x - 0.4) ** 2 + (y - 0.5) ** 2) / 0.02)
    rhs = solver.load @ source + solver.constant
    from cunumpy import _device_copies

    monkeypatch.setattr(_device_copies, "_to_device", lambda host: host)
    monkeypatch.setattr(nodal_poisson.xp, "to_cupy", lambda array: np.asarray(array))
    monkeypatch.setattr(nodal_poisson.xp, "to_numpy", lambda array: np.asarray(array))
    with pytest.warns(RuntimeWarning, match="solves on the host"):
        found = solver._solve_on_device(rhs)
    expected = solver.solve(source)
    assert np.abs(found - expected).max() < 1e-8 * np.abs(expected).max()
