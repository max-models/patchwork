"""The scatter_blocks kernel: C++, Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version on CuPy arrays (one thread per marker, atomic
additions), else the C++ version, the Pyccel version, or the NumPy version if the
compiler is unavailable (see ``cunumpy.kernels.set_host_kernel_implementation`` to
choose).
"""

import cunumpy as xp

from patchwork.kernels import KERNEL_PACKAGE

# one thread per marker (rel is (ndim, n)); the stencils from patchwork's spline_cell.cuh
kernel = KERNEL_PACKAGE.from_folder(
    __name__,
    n_threads_from="last_axis",
    include_dirs=xp.kernels.source_roots("cunumpy", "patchwork"),
)
