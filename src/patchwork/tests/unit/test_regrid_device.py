"""Regrid on a CuPy field: the host fallback gives the host values on the device."""

from __future__ import annotations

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
