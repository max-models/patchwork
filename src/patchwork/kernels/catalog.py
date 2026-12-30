"""patchwork's compiled kernels: one folder per kernel, with a version per device.

Every kernel ``<name>`` lives in its own folder::

    patchwork/kernels/<name>/__init__.py        kernel = KERNEL_PACKAGE.from_folder(__name__)
    patchwork/kernels/<name>/<name>_cpp.cpp     void <name>(...)              CPU, compiled as C++17
    patchwork/kernels/<name>/<name>_pyccel.py   def <name>(...)               CPU, compiled with Pyccel
    patchwork/kernels/<name>/<name>_cuda.cu     __global__ void <name>(...)   GPU, compiled with NVRTC
    patchwork/kernels/<name>/<name>_numpy.py    def <name>(...)               CPU, without a compiler
    patchwork/kernels/<name>/<name>_metal.py    def <name>(...)               Apple-silicon GPU, float32

All versions take the same arguments, so a call site is the same on every device::

    from patchwork.kernels.gather_linear_2d import kernel as gather_linear_2d

    gather_linear_2d(positions, field, result, lower_x, lower_y, dx, dy, nx, ny, px, py)

runs the CUDA version when the arrays live on the GPU (CuPy) and the compiled C++
version otherwise (``dispatch="arrays"``). The kernel object is a
`cunumpy.kernels.Kernel`, built in the folder's ``__init__.py`` by
``KERNEL_PACKAGE.from_folder`` (see `patchwork.kernels`). Both versions are
compiled on first use: importing this module needs neither a compiler nor CuPy. The C++ and
CUDA sources include patchwork's headers relative to the source root:
``#include "patchwork/kernels/grid_markers.hpp"``.

The ``scatter_patches_1d/2d/3d`` kernels are the linear deposit into the flat node arrays
of a set of patches at once, described by a finest-lattice patch map and per-patch block
metadata (C++, Pyccel, NumPy and CUDA; no Metal version yet). ``gather_patches_1d/2d/3d``
are their transpose: the linear gather from the same flat arrays at the markers. Their
``*_patches_spline_*`` counterparts (host C++ and NumPy) deposit and gather the same arrays
with B-spline degrees 2 and 3, folding the stencil at the block edges.

The kernels are the linear (``*_linear_*``), quadratic (``*_quadratic_*``) and spline
(``*_spline_*``: B-splines of degree 0 to 3, chosen by their last argument ``degree``;
no Metal version yet) deposits and gathers of `patchwork.fields.weighting`, and the edge gathers
(``gather_edges_*``) and path deposits (``deposit_paths_*``) of `patchwork.fields.edges` (edge
fields ``num_nodes + (ndim,)``, paths ``(ndim, N)``, charges ``(N,)``; no Metal version
yet). The quadratic and spline ones (the latter with ``degree`` after the geometry), the
1D and 2D linear gathers and the 2D linear deposit take the arguments of the weighting
kernel convention; the linear 1D deposit takes one component (``(N,)`` markers, an
``(nx,)`` grid) and the linear 3D kernels the grid as rows ``(nx * ny * nz, ncomp)``.

The kernels ``*_line_1d`` are the linear node and edge ones on a line of sorted nodes
with any spacing: the arrays of their uniform counterparts (``scatter_linear_1d``,
``gather_linear_1d``, ``gather_edges_1d``, ``deposit_paths_1d``), then the ``geometry`` of
a `patchwork.LineGrid`.

Marker arrays are component-major: positions ``(ndim, N)``, gather results and
scatter values ``(ncomp, N)``. The kernels take float32 or float64 marker arrays (one
element type for a call; the field is float64): their C++ and Pyccel versions compute in
double, their CUDA versions are templates whose float instance computes in float. Grid
fields are ``num_gridpoints + (ncomp,)``; the linear 3D kernels take them flattened to
``(nx * ny * nz, ncomp)`` rows.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

import cunumpy as xp
from cunumpy.kernels import metal_available

__all__ = ["KERNELS", "KERNEL_NAMES", "METAL_KERNEL_NAMES", "metal_kernel"]

#: The kernels, by name.
KERNEL_NAMES = (
    "scatter_patches_1d",
    "scatter_patches_2d",
    "scatter_patches_3d",
    "gather_patches_1d",
    "gather_patches_2d",
    "gather_patches_3d",
    "gather_linear_1d",
    "gather_linear_2d",
    "gather_linear_3d",
    "scatter_linear_1d",
    "scatter_linear_2d",
    "scatter_linear_3d",
    "gather_quadratic_1d",
    "gather_quadratic_2d",
    "gather_quadratic_3d",
    "scatter_quadratic_1d",
    "scatter_quadratic_2d",
    "scatter_quadratic_3d",
    "gather_spline_1d",
    "gather_spline_2d",
    "gather_spline_3d",
    "scatter_spline_1d",
    "scatter_spline_2d",
    "scatter_spline_3d",
    "gather_edges_1d",
    "gather_edges_2d",
    "gather_edges_3d",
    "deposit_paths_1d",
    "deposit_paths_2d",
    "deposit_paths_3d",
    "gather_edges_spline_1d",
    "gather_edges_spline_2d",
    "gather_edges_spline_3d",
    "deposit_paths_spline_1d",
    "deposit_paths_spline_2d",
    "deposit_paths_spline_3d",
    "gather_forms_spline_1d",
    "gather_forms_spline_2d",
    "gather_forms_spline_3d",
    "scatter_forms_spline_1d",
    "scatter_forms_spline_2d",
    "scatter_forms_spline_3d",
    "gather_line_1d",
    "scatter_line_1d",
    "gather_edges_line_1d",
    "deposit_paths_line_1d",
)

_PACKAGE = __name__.rpartition(".")[0]

#: Every kernel of patchwork, by name.
KERNELS = xp.kernels.KernelCatalog(
    {
        name: importlib.import_module(f"{_PACKAGE}.{name}").kernel
        for name in KERNEL_NAMES
    }
)

#: The kernels with a Metal version (``<name>/<name>_metal.py``): the linear and
#: quadratic node weightings', not yet the spline ones (``*_spline_*``), the edge ones
#: (``gather_edges_*``, ``deposit_paths_*``) or those of a line (``*_line_1d``).
METAL_KERNEL_NAMES = tuple(
    name
    for name in KERNEL_NAMES
    if not name.startswith(
        (
            "gather_edges",
            "deposit_paths",
            "gather_spline",
            "scatter_spline",
            "gather_forms",
            "scatter_forms",
            "gather_line_",  # with the underscore: gather_linear_* has one
            "scatter_line_",
            "scatter_patches",
            "gather_patches",
        )
    )
)


def metal_kernel(name: str) -> Callable[..., None]:
    """Return the Metal version of kernel ``name``: a function with the Pyccel arguments.

    Needs MLX and a Metal GPU (``pip install 'patchwork[metal]'``); the arrays are NumPy
    arrays, computed in float32 and written back into the output arrays.

    Raises:
        KeyError: If the kernel has no Metal version.
        RuntimeError: If there is no usable Metal GPU.
    """
    if name not in METAL_KERNEL_NAMES:
        raise KeyError(f"{name!r} has no Metal version; have {METAL_KERNEL_NAMES}")
    if not metal_available():
        raise RuntimeError("Metal kernels need MLX and a Metal GPU (patchwork[metal])")
    module = importlib.import_module(f"{_PACKAGE}.{name}.{name}_metal")
    return getattr(module, name)
