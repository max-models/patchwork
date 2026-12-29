"""Patches on their own communicators, under ``mpirun``."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

JOB = Path(__file__).with_name("_mpi_placement_job.py")
DEPOSIT_JOB = Path(__file__).with_name("_mpi_deposit_job.py")
GPU_DEPOSIT_JOB = Path(__file__).with_name("_mpi_gpu_deposit_job.py")
MPIRUN = shutil.which("mpirun")

pytestmark = pytest.mark.skipif(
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
def test_patches_on_some_ranks_give_what_one_rank_gives(ranks: int) -> None:
    """Placement, gathers, both solvers and the plot (see the job's docstring)."""
    env = os.environ.copy()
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


@pytest.mark.parametrize(
    "ranks",
    [
        pytest.param(1, marks=pytest.mark.slow),
        pytest.param(2, marks=pytest.mark.slow),
        3,
        pytest.param(4, marks=pytest.mark.slow),
    ],
)
def test_distributed_deposit_and_gather_traffic(ranks: int) -> None:
    """One fused call and one sparse neighbour step on 1 to 4 ranks (see the job)."""
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(DEPOSIT_JOB)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.parametrize(
    "ranks",
    [
        pytest.param(1, marks=pytest.mark.slow),
        pytest.param(2, marks=pytest.mark.slow),
        3,
    ],
)
def test_gpu_deposit_gather_and_accumulation(ranks: int) -> None:
    """On fake CuPy as on the host, also on ranks without patches (see the job)."""
    env = os.environ.copy()
    env.update(CUNUMPY_FAKE_CUPY="1", CUNUMPY_BACKEND="numpy")  # the job switches
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        [
            MPIRUN,
            "-n",
            str(ranks),
            "--oversubscribe",
            sys.executable,
            str(GPU_DEPOSIT_JOB),
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_GPU_JOB_OK" in result.stdout, (
        result.stdout[-2000:] + result.stderr[-2000:]
    )


MESH_TESTS = [
    "test_halos.py",
    "test_mpi_halos.py",
    "test_short_periodic.py",
    "test_staggered.py",
    "test_regrid.py",
    "test_transfer.py",
    "test_box_index.py",
    "test_quadtree.py",
    "test_markers.py",
    "test_particles.py",
    "test_reflux.py",
    "test_time.py",
    "test_line_patches.py",
    "test_line.py",
    "test_3d.py",
    "test_output.py",
]


def _run_under_mpi(ranks: int, *tests: str) -> None:
    """Run these test files on every rank, all in one ``mpirun``: a launch takes seconds."""
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    result = subprocess.run(
        # `timeout` ends the ranks too, which wait for each other if a test fails on one
        ["timeout", "-k", "5", "600", MPIRUN, "-n", str(ranks), "--oversubscribe"]
        + [sys.executable, "-m", "pytest", "-v", "--tb=short", "-p", "no:cacheprovider"]
        + [str(Path(__file__).with_name(name)) for name in tests],
        capture_output=True,
        text=True,
        timeout=620,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stdout[-6000:] + result.stderr[-2000:]


@pytest.mark.parametrize(
    "ranks",
    [
        pytest.param(2, marks=pytest.mark.slow),
        3,
        pytest.param(4, marks=pytest.mark.slow),
    ],
)
def test_halos_and_regridding_under_mpi(ranks: int) -> None:
    """The mesh tests on every rank, with patches on one, some and all ranks."""
    _run_under_mpi(ranks, *MESH_TESTS)


@pytest.mark.slow
def test_halos_with_more_ranks_than_fine_patches() -> None:
    """The halo tests on 8 ranks: in 2D only 4 of them hold patches."""
    _run_under_mpi(8, "test_mpi_halos.py")


@pytest.mark.parametrize(
    ("saved", "loaded", "placement"),
    [
        (2, 3, "hilbert"),
        (3, 2, "balanced"),
        *(
            pytest.param(saved, loaded, placement, marks=pytest.mark.slow)
            for saved, loaded in [(1, 2), (2, 1), (2, 3), (3, 2)]
            for placement in ["all", "balanced", "hilbert"]
            if (saved, loaded, placement) not in [(2, 3, "hilbert"), (3, 2, "balanced")]
        ),
    ],
)
def test_a_restart_on_another_number_of_ranks(
    tmp_path: Path, saved: int, loaded: int, placement: str
) -> None:
    """One run saves a hierarchy, another one loads it and finds the same fields."""
    job = Path(__file__).with_name("_mpi_output_job.py")
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    for action, ranks in (("save", saved), ("load", loaded)):
        command = [sys.executable, str(job), action, str(tmp_path / "f.h5"), placement]
        result = subprocess.run(
            [MPIRUN, "-n", str(ranks), "--oversubscribe", *command],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            env=env,
        )
        assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr


@pytest.mark.parametrize("ranks", [pytest.param(2, marks=pytest.mark.slow), 3])
def test_ratios_per_axis_and_level_on_several_ranks(ranks: int) -> None:
    """Halos, restriction, regrid and markers as on one rank (see the job)."""
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    job = Path(__file__).with_name("_mpi_ratio_job.py")
    result = subprocess.run(
        [MPIRUN, "-n", str(ranks), "--oversubscribe", sys.executable, str(job)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


def test_solves_with_ratios_per_axis_on_several_ranks() -> None:
    """Both solvers give on three ranks what they give on one (see the job)."""
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")
    job = Path(__file__).with_name("_mpi_ratio_solvers_job.py")
    result = subprocess.run(
        [MPIRUN, "-n", "3", "--oversubscribe", sys.executable, str(job)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env=env,
    )
    assert "MPI_JOB_OK" in result.stdout, result.stdout[-2000:] + result.stderr[-2000:]


@pytest.mark.parametrize(
    ("place", "rank"),
    [
        ("block", 1),
        ("gather", 0),
        *(
            pytest.param(place, rank, marks=pytest.mark.slow)
            for place in ["open", "dataset", "block", "close", "20000", "gather"]
            for rank in [0, 1]
            # rank 0 meets the limit when it writes the description, and every rank raises:
            # test_output.py::test_a_description_that_cannot_be_written
            if (place, rank) not in [("block", 1), ("gather", 0), ("20000", 0)]
        ),
    ],
)
def test_a_save_that_fails_on_one_rank_ends_the_job(
    tmp_path: Path, place: str, rank: int
) -> None:
    """With the message of that rank, and no rank waits; the older file stays."""
    h5py = pytest.importorskip("h5py")
    if place != "gather" and not h5py.get_config().mpi:
        pytest.skip("rank 0 writes the file: needs an h5py built for MPI")
    job = Path(__file__).with_name("_mpi_output_job.py")
    env = os.environ.copy()
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")

    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        # `timeout` ends the ranks too, which wait for each other if the test fails
        return subprocess.run(
            ["timeout", "-k", "5", "60", MPIRUN, "-n", "2", "--oversubscribe"]
            + [sys.executable, str(job), *arguments],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=env,
        )

    path = str(tmp_path / "f.h5")
    assert "MPI_JOB_OK" in run("save", path).stdout
    failed = run("fail", path, place, str(rank))
    output = failed.stdout[-2000:] + failed.stderr[-3000:]
    assert failed.returncode not in (0, 124, 137), output
    assert f"[rank {rank}] saving the hierarchy to {path}" in failed.stderr, output
    assert "SAVED" not in failed.stdout
    if not place.isdigit():
        assert "OSError: No space left on device" in failed.stderr, output
    assert [file.name for file in tmp_path.iterdir()] == ["f.h5"]
    assert "MPI_JOB_OK" in run("load", path).stdout
