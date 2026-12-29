"""A fused kernel as another package would write it, on `patchwork/kernels/patch_markers`."""

import cunumpy as xp

PACKAGE = xp.kernels.KernelPackage("patchwork-tests")
kernel = PACKAGE.from_folder(
    __name__,
    host_suffix="_numpy",
    compile_host=None,
    include_dirs=xp.kernels.source_roots("cunumpy", "patchwork"),
)
