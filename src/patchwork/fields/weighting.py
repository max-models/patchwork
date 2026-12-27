"""Weightings: how marker values are deposited onto the nodes and gathered back.

A `Weighting` pairs a scatter (deposit) kernel and a gather (interpolation)
kernel for each number of dimensions it covers, and says how many halo nodes a
split field needs for it. `Field.scatter` and
`Field.gather` take one; built in are

- `LINEAR`: cloud-in-cell, two nodes per axis (the default);
- `QUADRATIC`: the quadratic B-spline ("triangular-shaped cloud"), three
  nodes per axis, the nearest node and its neighbours;
- `CUBIC`: the cubic B-spline, four nodes per axis, on the spline kernels that
  take the degree (0 to 3) as an argument.

Each built-in weighting knows its B-spline degree (`Weighting.degree`);
`patchwork.fields.splines` pairs it with the edge weighting of the same degree.

The gather of a weighting is the transpose of its scatter, so that
``sum_i gather(G)(x_i) q_i == sum_n G_n scatter(q)_n``: a deposit and a gather
with different weightings break momentum and energy conservation, so they come
together.

The kernel convention: a weighting's kernels for ``ndim`` axes are called as::

    scatter(positions, values, field, *geometry)   # adds the values into field
    gather(positions, field, result, *geometry)    # overwrites result

with ``geometry = (*lower, *cell_size, *num_nodes, *periodic)``
(`BlockGrid.geometry`: ``ndim`` floats, ``ndim``
floats, ``ndim`` ints, ``ndim`` ints 0 or 1). Node ``k`` of axis ``d`` is at
``lower[d] + k * cell_size[d]``; on a periodic axis the last node neighbours the
first. ``positions`` is ``(ndim, N)``, ``values`` and ``result`` ``(ncomp, N)``,
``field`` ``num_nodes + (ncomp,)`` and float64; the marker arrays are float32 or
float64 (one element type per call; all NumPy arrays or all CuPy arrays). ``field``
is C-contiguous; the marker arrays are C-ordered but may have gaps between rows
(``storage[:, :n]``). A marker whose values are all zero (a dead
one left in storage) should deposit nothing and not read its position, which may
be non-finite. A `cunumpy.kernels.Kernel` made with ``from_folder`` fits:
it runs its CUDA version on CuPy arrays and its Pyccel or NumPy version on NumPy
ones. So does a plain Python function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import method

from patchwork.fields import _method_checks
from patchwork.fields._types import Array, BlockGrid
from patchwork.kernels.gather_forms_spline_1d import kernel as gather_forms_spline_1d
from patchwork.kernels.gather_forms_spline_2d import kernel as gather_forms_spline_2d
from patchwork.kernels.gather_forms_spline_3d import kernel as gather_forms_spline_3d
from patchwork.kernels.gather_linear_1d import kernel as gather_linear_1d
from patchwork.kernels.gather_linear_2d import kernel as gather_linear_2d
from patchwork.kernels.gather_linear_3d import kernel as gather_linear_3d
from patchwork.kernels.gather_quadratic_1d import kernel as gather_quadratic_1d
from patchwork.kernels.gather_quadratic_2d import kernel as gather_quadratic_2d
from patchwork.kernels.gather_quadratic_3d import kernel as gather_quadratic_3d
from patchwork.kernels.gather_spline_1d import kernel as gather_spline_1d
from patchwork.kernels.gather_spline_2d import kernel as gather_spline_2d
from patchwork.kernels.gather_spline_3d import kernel as gather_spline_3d
from patchwork.kernels.scatter_forms_spline_1d import kernel as scatter_forms_spline_1d
from patchwork.kernels.scatter_forms_spline_2d import kernel as scatter_forms_spline_2d
from patchwork.kernels.scatter_forms_spline_3d import kernel as scatter_forms_spline_3d
from patchwork.kernels.scatter_linear_1d import kernel as scatter_linear_1d
from patchwork.kernels.scatter_linear_1d.scatter_linear_1d_numpy import (
    scatter_linear_1d as scatter_linear_1d_numpy,
)
from patchwork.kernels.scatter_linear_2d import kernel as scatter_linear_2d
from patchwork.kernels.scatter_linear_3d import kernel as scatter_linear_3d
from patchwork.kernels.scatter_quadratic_1d import kernel as scatter_quadratic_1d
from patchwork.kernels.scatter_quadratic_2d import kernel as scatter_quadratic_2d
from patchwork.kernels.scatter_quadratic_3d import kernel as scatter_quadratic_3d
from patchwork.kernels.scatter_rows_2d import kernel as scatter_rows_2d
from patchwork.kernels.scatter_rows_3d import kernel as scatter_rows_3d
from patchwork.kernels.scatter_spline_1d import kernel as scatter_spline_1d
from patchwork.kernels.scatter_spline_2d import kernel as scatter_spline_2d
from patchwork.kernels.scatter_spline_3d import kernel as scatter_spline_3d

__all__ = ["CUBIC", "LINEAR", "QUADRATIC", "Weighting"]

#: Float values of a per-block grid that fit in CUDA shared memory (48 KiB, cunumpy's
#: default dynamic shared memory per block): the 2D and 3D float32 linear deposits
#: accumulate a block's grid in shared memory up to this size. Must match
#: ``PATCHWORK_SHARED_FLOAT_VALUES`` in the scatter_linear_2d/3d CUDA kernels.
SHARED_FLOAT_VALUES = 12288

KernelFunction = Callable[..., Any]


def _frozen(kernels: Mapping[int, KernelFunction], role: str) -> Mapping[int, Any]:
    """Return ``kernels`` as a read-only mapping, checking the dimensions."""
    for ndim in kernels:
        if ndim not in (1, 2, 3):
            raise ValueError(f"{role} kernels are for 1, 2 or 3 dimensions, got {ndim}")
    return MappingProxyType(dict(kernels))


def _check_clamps(weighting: Any, grid: BlockGrid) -> None:
    """Raise if ``grid`` has a clamped axis that ``weighting``'s kernels do not take."""
    if any(grid.clamped) and not weighting.clamps:
        raise ValueError(
            f"the {weighting.name} weighting does not take clamped axes; use "
            "patchwork.fields.splines(degree, clamped=True)"
        )


def _no_positions(positions: Array, result: Array) -> bool:
    """Whether a gather has no markers, as on a rank without any (Pyccel refuses empty arrays).

    Raises if ``result`` has room for markers then: it would keep its old values.
    """
    if positions.shape[-1] > 0:
        return False
    if result.shape[-1] > 0:
        raise ValueError(f"0 positions for a result of shape {result.shape}")
    return True


def _scatter_linear_1d(
    positions: Array,
    values: Array,
    field: Array,
    lower_x: float,
    cell_size_x: float,
    num_x: int,
    periodic_x: int,
) -> None:
    """LINEAR's 1D deposit: the compiled kernel, one component at a time.

    On the GPU each block deposits into a copy of the grid in shared memory when
    it fits, reusing it for about four markers per thread (fewer grid
    initializations and global atomics); otherwise the NumPy version runs on the
    CuPy arrays.
    """
    args = (lower_x, cell_size_x, num_x, periodic_x)
    gpu = xp.is_gpu(field)
    if gpu and not xp.cuda.shared_memory_fits(num_x):
        for component in range(field.shape[1]):
            scatter_linear_1d_numpy(
                positions[0], values[component], field[:, component], *args
            )
        return
    launch = {"n_threads": (positions.shape[1] + 3) // 4} if gpu else {}
    for component in range(field.shape[1]):
        with xp.kernels.kernel_output(
            field[:, component], like=field, dtype=float, strided=True
        ) as column:
            scatter_linear_1d(
                positions[0],
                values[component],
                column,
                *args,
                shared_mem=8 * num_x,
                **launch,
            )


def _same_element_type(positions: Array, values: Array) -> tuple[Array, Array]:
    """``positions`` and ``values`` as they are if of one element type, else float64 copies.

    The linear kernels take float32 or float64 markers, the same type for both arrays.
    """
    if positions.dtype == values.dtype:
        return positions, values
    return positions.astype(float), values.astype(float)


def _shared_memory_bytes(positions: Array, field: Array) -> int:
    """The shared memory (bytes) for a float32 CUDA deposit, 0 if it does not fit."""
    if positions.dtype != np.float32 or field.size > SHARED_FLOAT_VALUES:
        return 0
    return 4 * field.size


def _scatter_linear_2d(
    positions: Array, values: Array, field: Array, *geometry: float | int
) -> None:
    """LINEAR's 2D deposit: the compiled kernel on the grid.

    One component of a C-contiguous field on the host goes to ``scatter_rows_2d`` when its
    C++ version is built (the markers' rows contiguous, no periodic branch in the cell),
    or to its Metal version for float32 markers after ``cunumpy.kernels.use_metal()``
    (from ``MIN_MARKERS`` markers on, on grids of at most ``SHARED_NODES`` nodes);
    otherwise to ``scatter_linear_2d``. Float32 markers go to the kernels as they are
    (no float64 copy), and on the GPU a float32 grid that fits 48 KiB of shared memory
    accumulates a block's grid there; markers of two element types are copied to float64.
    """
    one_row = (
        type(field) is np.ndarray
        and type(positions) is np.ndarray
        and field.shape[-1] == 1
        and values.shape[0] == 1
        and field.flags.c_contiguous
    )
    if one_row and positions.dtype == np.float32 and xp.kernels.metal_in_use():
        from patchwork.kernels.scatter_rows_2d import scatter_rows_2d_metal

        # a launch costs more than the C++ deposit of fewer markers, and a grid beyond
        # the threadgroup memory takes atomics on the device, slow for crowded markers
        if (
            positions.shape[-1] >= scatter_rows_2d_metal.MIN_MARKERS
            and field.size <= scatter_rows_2d_metal.SHARED_NODES
        ):
            scatter_rows_2d_metal.scatter_rows_2d(
                *positions,
                values[0],  # pyright: ignore[reportCallIssue]
                field.reshape(-1),  # pyright: ignore[reportCallIssue]
                *geometry,
            )
            return
    positions, values = _same_element_type(positions, values)
    if one_row and scatter_rows_2d.selected() == "cpp":
        scatter_rows_2d(
            *(np.ascontiguousarray(row) for row in positions),
            np.ascontiguousarray(values[0]),
            field.reshape(-1),
            *geometry,
        )
        return
    scatter_linear_2d(
        positions,
        values,
        field,
        *geometry,
        shared_mem=_shared_memory_bytes(positions, field),
    )


def _rows(field: Array) -> Array:
    """``field`` ``(nx, ny, nz, ncomp)`` as the rows ``(nx * ny * nz, ncomp)`` of the 3D kernels."""
    if not field.flags.c_contiguous:
        raise ValueError("the linear 3D kernels need a C-contiguous field")
    return field.reshape(-1, field.shape[-1])  # a view


def _scatter_linear_3d(
    positions: Array, values: Array, field: Array, *geometry: float | int
) -> None:
    """LINEAR's 3D deposit: the compiled kernel on the grid's rows.

    One component on the host goes to ``scatter_rows_3d`` when its C++ version is built
    (about 2x faster on one core: the markers' rows are contiguous and the cell needs no
    periodic branch); otherwise to ``scatter_linear_3d``. Float32 markers go to both as
    they are (no float64 copy), and on the GPU a float32 grid that fits 48 KiB of shared
    memory accumulates a block's grid there; markers of two element types are copied to
    float64.
    """
    positions, values = _same_element_type(positions, values)
    rows = _rows(field)
    if (
        type(rows) is np.ndarray
        and type(positions) is np.ndarray
        and rows.shape[1] == 1
        and values.shape[0] == 1
        and scatter_rows_3d.selected() == "cpp"
    ):
        scatter_rows_3d(
            *(np.ascontiguousarray(row) for row in positions),
            np.ascontiguousarray(values[0]),
            rows.reshape(-1),
            *geometry,
        )
        return
    scatter_linear_3d(
        positions,
        values,
        rows,
        *geometry,
        shared_mem=_shared_memory_bytes(positions, rows),
    )


def _gather_linear_3d(
    positions: Array, field: Array, result: Array, *geometry: float | int
) -> None:
    """LINEAR's 3D gather: the compiled kernel on the grid's rows."""
    gather_linear_3d(positions, _rows(field), result, *geometry)


#: The deposits that take float32 markers (positions and values) as well as float64
#: ones, without a float64 copy: all built-in node weightings.
_FLOAT32_SCATTERS = frozenset(
    {
        _scatter_linear_1d,
        _scatter_linear_2d,
        _scatter_linear_3d,
        scatter_quadratic_1d,
        scatter_quadratic_2d,
        scatter_quadratic_3d,
        scatter_spline_1d,
        scatter_spline_2d,
        scatter_spline_3d,
        scatter_forms_spline_1d,
        scatter_forms_spline_2d,
        scatter_forms_spline_3d,
    }
)

#: The gathers that take float32 markers (positions and result) as well as float64 ones:
#: all built-in node weightings.
_FLOAT32_GATHERS = frozenset(
    {
        gather_linear_1d,
        gather_linear_2d,
        _gather_linear_3d,
        gather_quadratic_1d,
        gather_quadratic_2d,
        gather_quadratic_3d,
        gather_spline_1d,
        gather_spline_2d,
        gather_spline_3d,
        gather_forms_spline_1d,
        gather_forms_spline_2d,
        gather_forms_spline_3d,
    }
)


def _marker_dtype(kernel: Callable[..., None], positions: Array, other: Array) -> Any:
    """The element type of the marker arrays ``kernel`` gets: float32 or float64.

    Float32 for a kernel that takes float32 markers when ``positions`` and ``other``
    (the deposit's values, the gather's result) are both float32, so that neither is
    copied; float64 otherwise. The Metal 2D deposit computes in float32, so there
    float32 positions take float64 values to float32 too.
    """
    if getattr(positions, "dtype", None) != np.float32:
        return float
    base = getattr(kernel, "kernel", kernel)  # a _WithDegree wrapper, for CUBIC
    if (base in _FLOAT32_SCATTERS or base in _FLOAT32_GATHERS) and getattr(
        other, "dtype", None
    ) == np.float32:
        return np.float32
    if kernel is _scatter_linear_2d and xp.kernels.metal_in_use():
        return np.float32
    return float


@method(
    equations={
        r"adjoint": r"\sum_i q_i\, g(\mathbf x_i) = \sum_i q_i \sum_{\mathbf k} W_{\mathbf k}(\mathbf x_i)\, G_{\mathbf k} = \sum_{\mathbf k} G_{\mathbf k}\, \rho_{\mathbf k}",
        r"halo": r"n_{\mathrm{halo}} = \left\lfloor \frac{s + 1}{2} \right\rfloor \text{ for } s \text{ nodes per axis: 1 for LINEAR, 2 for QUADRATIC}",
    },
    assumptions=(
        "the gather computes the same nodes and weights as the scatter, with the same folds at bounded edges and wraps at periodic seams, so it is the transpose of the scatter",
        "a symmetric field solver, for the momentum to be kept (no self-force)",
        "a rank owns the markers from its first node up to the next rank's first node; a quadratic marker there reaches two nodes beyond its last owned node",
    ),
    references=(
        "[Birdsall and Langdon, Plasma Physics via Computer Simulation (1991), ch. 8](https://doi.org/10.1201/9781315275048)",
    ),
    components=(
        "patchwork.fields.weighting.Weighting.scatter_block",
        "patchwork.fields.weighting.Weighting.gather_block",
    ),
)
@dataclass(frozen=True, eq=False, repr=False)
class Weighting:
    """A deposit and its gather, for each number of dimensions they cover.

    ``scatter`` and ``gather`` map a number of dimensions (1, 2, 3) to a kernel
    with the arguments of the module's kernel convention; a weighting may cover
    some dimensions only. ``halo`` is the number of halo nodes a field split over
    ranks needs, so that every marker in a block's own cells deposits into and
    gathers from the stored block: for a stencil of ``s`` nodes per axis,
    ``(s + 1) // 2``. ``degree`` is the B-spline degree of the shape, for a
    weighting that is one (``None`` otherwise): the codes check it where a
    degree matters, such as the edge weighting that must go with it. ``clamps``
    says that its kernels take clamped axes (boundary code 2, `BlockGrid`
    ``clamped``): the spline kernels do, the linear and quadratic ones do not.

    Examples:
    --------
    >>> def scatter_2d(positions, values, field, *geometry): ...
    >>> def gather_2d(positions, field, result, *geometry): ...
    >>> mine = Weighting("mine", scatter={2: scatter_2d}, gather={2: gather_2d}, halo=2)
    """

    name: str
    scatter: Mapping[int, KernelFunction]
    gather: Mapping[int, KernelFunction]
    halo: int = 1
    degree: int | None = None
    clamps: bool = False

    def __post_init__(self) -> None:
        """Check the dimensions, the halo and the degree; freeze the kernel mappings."""
        if self.halo < 0:
            raise ValueError(f"halo must be >= 0, got {self.halo}")
        if self.degree is not None and self.degree < 0:
            raise ValueError(f"degree must be >= 0, got {self.degree}")
        object.__setattr__(self, "scatter", _frozen(self.scatter, "scatter"))
        object.__setattr__(self, "gather", _frozen(self.gather, "gather"))

    def _kernel(self, kernels: Mapping[int, KernelFunction], ndim: int, role: str):
        """Return the kernel for ``ndim`` dimensions, or raise naming the weighting."""
        try:
            return kernels[ndim]
        except KeyError:
            have = ", ".join(f"{n}D" for n in sorted(kernels)) or "none"
            raise ValueError(
                f"the {self.name} weighting has no {ndim}D {role} kernel (has {have})"
            ) from None

    def scatter_kernel(self, ndim: int) -> KernelFunction:
        """Return the scatter kernel for ``ndim`` dimensions."""
        return self._kernel(self.scatter, ndim, "scatter")

    def gather_kernel(self, ndim: int) -> KernelFunction:
        """Return the gather kernel for ``ndim`` dimensions."""
        return self._kernel(self.gather, ndim, "gather")

    @method(
        equations={
            r"deposit": r"\rho_{\mathbf k} \mathrel{+}= \sum_i W_{\mathbf k}(\mathbf x_i)\, q_i, \qquad W_{\mathbf k}(\mathbf x) = \prod_d w(r_d - k_d), \qquad r_d = \frac{x_d - x^{\mathrm{lo}}_d}{h_d}",
            r"linear_2d": r"W_{i,j} = (1 - f_x)(1 - f_y), \quad W_{i+1,j} = f_x (1 - f_y), \quad W_{i,j+1} = (1 - f_x) f_y, \quad W_{i+1,j+1} = f_x f_y",
            r"total": r"\sum_{\mathbf k} \rho_{\mathbf k} = \sum_i q_i",
        },
        assumptions=(
            r"no division by the cell volume: a density is the deposit divided by $\prod_d h_d$, by the caller",
            "a marker whose values are all zero is skipped before its position is read",
            "the total holds at bounded edges too, where the weights fold onto the edge nodes",
            "CPU threads deposit contiguous chunks of markers into buffers of their own, summed in thread order: no atomics, reproducible for a given thread count; CUDA uses atomic adds, Metal float32",
        ),
        references=(
            "[Birdsall and Langdon, Plasma Physics via Computer Simulation (1991), ch. 8](https://doi.org/10.1201/9781315275048)",
        ),
        components=(
            "patchwork.kernels.linear_cell.linear_cell",
            "patchwork.kernels.quadratic_cell.quadratic_cell",
        ),
        symbolic=_method_checks.scatter_rules,
    )
    def scatter_block(
        self, positions: Array, values: Array, field: Array, grid: BlockGrid
    ) -> None:
        """Deposit ``values`` at ``positions`` into the nodes of ``field``, a block on ``grid``.

        ``field`` is ``num_nodes + (ncomp,)``, on the CPU or the GPU; the markers
        are moved to its side, and a copy is made only where an array is not
        float64 (float32 markers stay float32 for every built-in weighting, whose
        kernels take them) or (for ``field``) not C-contiguous. A 1-D ``values`` is
        one component.
        """
        if (
            self is LINEAR
            and len(grid.periodic) == 1
            and not any(grid.clamped)
            and type(positions) is np.ndarray
            and type(values) is np.ndarray
            and type(field) is np.ndarray
            and (positions.dtype == np.float64 or positions.dtype == np.float32)
            and values.dtype == positions.dtype
            and field.dtype == np.float64
            and positions.ndim == 2
            and positions.shape[0] == 1
            and positions.shape[1] > 0
            and values.ndim == 2
            and values.shape[0] == 1
            and values.shape[1] == positions.shape[1]
            and field.ndim == 2
            and field.shape[-1] == 1
            and positions[0].flags.c_contiguous
            and values[0].flags.c_contiguous
            and field.flags.c_contiguous
        ):
            # the 1D host deposit of every step: call the resolved host kernel
            # directly, skipping the per-call conversions and dispatch
            run = scatter_linear_1d.resolve(
                positions[0], values[0], field[:, 0], *grid.geometry
            )
            run(positions[0], values[0], field[:, 0], *grid.geometry)
            return
        _check_clamps(self, grid)
        kernel = self.scatter_kernel(len(grid.periodic))
        # float32 markers stay float32 for a kernel that takes them (no copy), the
        # others get float64 copies; the field is float64 either way
        convert = partial(
            xp.kernels.as_kernel_array,
            like=field,
            dtype=_marker_dtype(kernel, positions, values),
            strided=True,
        )
        positions = convert(positions)
        if positions.shape[-1] == 0:  # no markers: nothing to deposit
            return
        values = convert(values).reshape(-1, positions.shape[-1])
        with xp.kernels.kernel_output(field, like=field, dtype=float) as buffer:
            kernel(positions, values, buffer, *grid.geometry)

    @method(
        equations={
            r"gather": r"g(\mathbf x_i) = \sum_{\mathbf k} W_{\mathbf k}(\mathbf x_i)\, G_{\mathbf k}, \qquad W_{\mathbf k}(\mathbf x) = \prod_d w(r_d - k_d)",
            r"quadratic_3d": r"W_{c_x, c_y, c_z} = \prod_d \left(\tfrac34 - \delta_d^2\right), \qquad \delta_d = r_d - c_d",
        },
        assumptions=(
            "overwrites the result; reads every position, also of markers whose values are zero",
            "the same nodes and weights as the scatter (its transpose)",
        ),
        references=(
            "[Birdsall and Langdon, Plasma Physics via Computer Simulation (1991), ch. 8](https://doi.org/10.1201/9781315275048)",
        ),
        components=(
            "patchwork.kernels.linear_cell.linear_cell",
            "patchwork.kernels.quadratic_cell.quadratic_cell",
        ),
        symbolic=_method_checks.gather_rules,
    )
    def gather_block(
        self, positions: Array, field: Array, result: Array, grid: BlockGrid
    ) -> None:
        """Interpolate ``field``, a block on ``grid``, at ``positions`` into ``result``.

        ``result`` is ``(ncomp, N)`` and may be on either side of ``field``; the
        kernel runs on the side of ``field``. Float32 ``positions`` and ``result`` go to
        the built-in kernels as they are, without float64 copies; the others get float64
        copies. ``field`` is float64. Without markers (``N = 0``) no kernel runs.
        """
        _check_clamps(self, grid)
        kernel = self.gather_kernel(len(grid.periodic))
        dtype = _marker_dtype(kernel, positions, result)
        positions = xp.kernels.as_kernel_array(
            positions, like=field, dtype=dtype, strided=True
        )
        if _no_positions(positions, result):
            return
        grid_values = xp.kernels.as_kernel_array(field, like=field, dtype=float)
        with xp.kernels.kernel_output(
            result, like=field, dtype=dtype, strided=True
        ) as out:
            kernel(positions, grid_values, out, *grid.geometry)

    def __repr__(self) -> str:
        """Name the weighting, its dimensions and its halo."""
        dims = sorted(set(self.scatter) | set(self.gather))
        degree = "" if self.degree is None else f", degree={self.degree}"
        return f"Weighting({self.name!r}, ndim={tuple(dims)}, halo={self.halo}{degree})"


#: Linear (cloud-in-cell) weights: each marker on the two nearest nodes of each
#: axis. On a bounded axis a marker outside the grid uses the edge cell, its
#: weight clamped to [0, 1]; on a periodic one it wraps.
LINEAR = Weighting(
    "linear",
    scatter={1: _scatter_linear_1d, 2: _scatter_linear_2d, 3: _scatter_linear_3d},
    gather={1: gather_linear_1d, 2: gather_linear_2d, 3: _gather_linear_3d},
    halo=1,
    degree=1,
)

#: Quadratic B-spline weights ("triangular-shaped cloud"): each marker on its
#: nearest node and the two around it, with weights ``(1/2 - d)^2 / 2``,
#: ``3/4 - d^2`` and ``(1/2 + d)^2 / 2`` for the offset ``d`` (in cells) from the
#: nearest node. Smoother than `LINEAR` (continuous first derivative, less
#: aliasing noise) for 3^ndim nodes per marker instead of 2^ndim. On a bounded
#: axis a position is clamped to the grid and a stencil node past the edge falls
#: on the edge node: the deposit keeps all the charge, the gather extrapolates flat.
QUADRATIC = Weighting(
    "quadratic",
    scatter={1: scatter_quadratic_1d, 2: scatter_quadratic_2d, 3: scatter_quadratic_3d},
    gather={1: gather_quadratic_1d, 2: gather_quadratic_2d, 3: gather_quadratic_3d},
    halo=2,
    degree=2,
)


@dataclass(frozen=True)
class _WithDegree:
    """A spline kernel with its degree appended: a kernel of the weighting convention."""

    kernel: KernelFunction
    degree: int

    def __call__(self, *arguments: Any) -> None:
        """Run the kernel with the weighting convention's arguments and the degree."""
        self.kernel(*arguments, self.degree)


#: Cubic B-spline weights: each marker on the four nodes around it along each axis
#: (the left node of its cell, one below and two above), with weights
#: ``(1 - d)^3 / 6``, ``(3 d^3 - 6 d^2 + 4) / 6``, ``(-3 d^3 + 3 d^2 + 3 d + 1) / 6`` and
#: ``d^3 / 6`` for the fraction ``d`` of the cell. Smoother than `QUADRATIC` (continuous
#: second derivative) for 4^ndim nodes per marker. On the spline kernels (degree 3),
#: with the fold of `QUADRATIC` at bounded edges; no Metal kernels yet.
CUBIC = Weighting(
    "cubic",
    scatter={
        1: _WithDegree(scatter_spline_1d, 3),
        2: _WithDegree(scatter_spline_2d, 3),
        3: _WithDegree(scatter_spline_3d, 3),
    },
    gather={
        1: _WithDegree(gather_spline_1d, 3),
        2: _WithDegree(gather_spline_2d, 3),
        3: _WithDegree(gather_spline_3d, 3),
    },
    halo=2,
    degree=3,
    clamps=True,
)
