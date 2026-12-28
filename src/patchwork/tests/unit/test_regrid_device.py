"""Regrid on a CuPy field: it is done on the host, the values end up on the device."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys

import pytest
from cunumpy import kernel_testing

CODE = """
import numpy as np
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork import AMRHierarchy, gradient_tags

def run(device):
    mesh = AMRHierarchy(base_shape=(16, 16))
    mesh.allocate_field("rho")
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        values = np.exp(-((x - 0.4) ** 2 + (y - 0.5) ** 2) / 0.01)
        patch.field("rho").local[...] = xp.asarray(values) if device else values
    tags = gradient_tags(mesh, "rho", 0.5)
    new = mesh.regrid(tags, max_patch_size=8)
    return new.max_level, sorted(
        (patch.level, patch.box, xp.to_numpy(patch.field("rho").local))
        for patch in new.patches
    )

host_level, host = run(False)
with kernel_testing.fake_cupy_session():
    device_level, device = run(True)
assert host_level == device_level
assert len(host) == len(device)
for (level, box, values), (level_d, box_d, values_d) in zip(
    host, device, strict=True
):
    assert level == level_d and box == box_d
    assert np.allclose(values, values_d, rtol=0, atol=1e-12)
"""


def test_regrid_on_a_fake_cupy_field_gives_the_host_values() -> None:
    kernel_testing.run_in_fake_cupy_subprocess(CODE, timeout=120)


JOB = """
import cunumpy as xp
from cunumpy import kernel_testing
from patchwork.tests.unit._device_regrid_job import main

with (
    kernel_testing.fake_cupy_session(),
    xp.kernels.use_device_kernel_implementation("cuda"),
):
    main()
"""


def test_a_device_field_is_regridded_as_on_the_host() -> None:
    """The same tags, boxes and values, with a fixed number of copies (see the job)."""
    done = kernel_testing.run_in_fake_cupy_subprocess(JOB, timeout=300)
    assert "DEVICE_REGRID_OK 1 ranks" in done.stdout


@pytest.mark.skipif(
    shutil.which("mpirun") is None or importlib.util.find_spec("mpi4py") is None,
    reason="needs mpirun and mpi4py",
)
@pytest.mark.parametrize("ranks", [2, 3])
def test_the_same_on_several_ranks(ranks: int) -> None:
    """The job of the test above, its patches spread over the ranks."""
    environment = {**os.environ, "CUNUMPY_FAKE_CUPY": "1", "CUNUMPY_BACKEND": "cupy"}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        environment.update(
            OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1"
        )
    launch = ["mpirun", "-n", str(ranks), "--oversubscribe", sys.executable, "-c", JOB]
    done = subprocess.run(
        ["timeout", "-k", "5", "300", *launch],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert f"DEVICE_REGRID_OK {ranks} ranks" in done.stdout, (
        done.stdout[-2000:] + done.stderr[-2000:]
    )
