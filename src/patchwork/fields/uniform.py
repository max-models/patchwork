"""Fields on a uniform grid: `UniformMesh`, and the storage of its fields, `UniformStorage`."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from maybempi import MPI
from methodcard import method
from mpiarray import DistributedArray
from mpiarray.grid import Grid

from patchwork.fields._types import Array, BlockGrid, Bounds

if TYPE_CHECKING:
    from mpiarray.domain_decomposition import DomainDecomposition
    from typing_extensions import Self

    from patchwork.fields.weighting import Weighting

__all__ = ["UniformMesh", "UniformStorage"]

# Bounds that differ by less than this part of the side length are equal: two grids of
# the same box may have been computed in different ways, or in single precision.
BOUNDS_RTOL = 1e-6


def _decomposition_of(grid: Grid) -> DomainDecomposition:
    """The domain decomposition of ``grid`` (mpiarray types it loosely)."""
    return cast("DomainDecomposition", grid.domain_decomposition_class)


class UniformMesh(Grid):
    """The nodes of a uniform grid, split over MPI ranks, for `Field`.

    ``num_gridpoints`` nodes (one count per axis, or one for all) span
    ``lower_bound`` to ``upper_bound`` on a bounded axis;
    on a periodic axis the last node neighbours the first, so there are
    ``num_gridpoints`` cells over the length. ``comm`` and ``domain_decomposition``
    split the grid axes over the ranks as `mpiarray.grid.Grid` does; each
    rank stores its block with ``num_ghost_points`` halo nodes on every side.
    Without ``comm`` every rank holds the whole grid.

    It is an `mpiarray.grid.Grid` (bounds, spacing, node coordinates, index ranges) that
    does not change: the fields on it are laid out on its blocks. It implements
    `patchwork.fields.mesh.Mesh`.

    Examples:
    --------
    >>> mesh = UniformMesh(2, (0, 0), (1, 1), num_gridpoints=33)
    >>> E, phi = Field(mesh, num_components=2), Field(mesh)
    """

    def __init__(
        self,
        ndim: int,
        lower_bound: Any,
        upper_bound: Any,
        num_gridpoints: Any,
        num_ghost_points: int = 0,
        comm: MPI.Comm | None = None,
        domain_decomposition: Any = None,
        periodic: Any = None,
    ) -> None:
        """Create the mesh; see the class docstring for the arguments."""
        if isinstance(num_gridpoints, (int, np.integer)):
            num_gridpoints = (int(num_gridpoints),) * ndim
        if isinstance(periodic, (bool, np.bool_)):
            periodic = (bool(periodic),) * ndim
        super().__init__(
            ndim=ndim,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            num_gridpoints=num_gridpoints,
            num_ghost_points=num_ghost_points,
            comm=comm,
            domain_decomposition=domain_decomposition,
            periodic=periodic,
        )
        self._layouts: dict[tuple[int, int], mpa.Layout] = {}
        self._block_grids: dict[tuple[bool, bool], BlockGrid] = {}

    @classmethod
    def on_grid(
        cls, grid: Grid, split: bool = True, num_ghost_points: int = 1
    ) -> UniformMesh:
        """Return the mesh of the nodes of ``grid``, split as ``grid`` is.

        On a spatially decomposed grid each rank holds its own nodes plus
        ``num_ghost_points`` halo nodes on every side (1 for `LINEAR`, 2 for
        `QUADRATIC`), which the deposit accumulates into and the interpolation
        reads from (`block_grid`); otherwise, or with ``split=False``, every rank
        holds the whole grid, without halo nodes.
        """
        decomposition = _decomposition_of(grid)
        distributed = (
            split
            and not decomposition.replicated
            and math.prod(decomposition.proc_sizes) > 1
        )
        mesh = cls(
            ndim=grid.ndim,
            lower_bound=grid.lower_bound,
            upper_bound=grid.upper_bound,
            num_gridpoints=grid.num_gridpoints,
            comm=grid.comm if distributed else None,
            num_ghost_points=num_ghost_points if distributed else 0,
            domain_decomposition=decomposition.decompose if distributed else None,
            periodic=grid.periodic,
        )
        # the blocks of the grid, also where they are not the even split
        cuts = decomposition.node_cuts(tuple(grid.num_gridpoints))
        return mesh._cut(cuts) if distributed else mesh

    @property
    def num_ghost_points(self) -> int:
        """The number of halo nodes on each side of a rank's block."""
        return self._num_ghost_points

    @property
    def distributed(self) -> bool:
        """Whether the ranks hold different parts of the grid."""
        return bool(self.layout(1).distributed)

    @property
    def node_cuts(self) -> tuple[tuple[int, ...] | None, ...]:
        """Where the ranks' blocks start and end along each axis, None where not split."""
        return _decomposition_of(self).node_cuts(tuple(self.num_gridpoints))

    def _cut(self, cuts: Any) -> UniformMesh:
        """Set the blocks of a new mesh, before it has layouts, and return it."""
        if cuts != self.node_cuts:
            Grid.set_node_cuts(self, cuts)
        return self

    def with_node_cuts(self, cuts: Any) -> UniformMesh:
        """Return this mesh with blocks cut at ``cuts`` (``None``: the even split).

        ``cuts`` are per axis ``None`` or the node indices ``(0, c1, ..., n)``
        where the blocks start and end (mpiarray's
        ``DomainDecomposition.set_node_cuts``, e.g. from ``balanced_node_cuts``).
        Every rank passes the same cuts.
        """
        return type(self)(
            ndim=self.ndim,
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            num_gridpoints=self.num_gridpoints,
            num_ghost_points=self.num_ghost_points,
            comm=self.comm,
            domain_decomposition=list(_decomposition_of(self).decompose),
            periodic=self.periodic,
        )._cut(cuts)

    def set_node_cuts(self, cuts: Any) -> None:
        """Raise: the fields on the mesh are laid out on its blocks."""
        raise TypeError(
            "a UniformMesh does not change, since the fields on it are laid out on its "
            "blocks: move a field with field.set_node_cuts(cuts), or take "
            "mesh.with_node_cuts(cuts)"
        )

    def layout(self, num_components: int, halo: int | None = None) -> mpa.Layout:
        """Return the layout of a ``num_gridpoints + (num_components,)`` array.

        The grid axes are split over the process grid and carry ``halo`` halo
        nodes (default: `num_ghost_points`); the component axis stays on every rank.
        """
        halo = self.num_ghost_points if halo is None else halo
        key = (num_components, halo)
        if key not in self._layouts:
            self._layouts[key] = _decomposition_of(self).layout(
                (*self.num_gridpoints, num_components),
                halo=(halo,) * self.ndim + (0,),
                periodic=(*self.periodic, False),
            )
        return self._layouts[key]

    def _make_block_grid(self, cpu: bool, inside_domain: bool) -> BlockGrid:
        """Compute `block_grid`."""
        ndim = self.ndim
        layout = self.layout(1)
        halo = layout.halo[:ndim]
        flags = self.periodic
        first, last = [], []  # the stored nodes the grid starts and ends with
        for axis in range(ndim):
            start = layout.index_bounds[axis][0]
            owned = layout.local_shape[axis]
            h = halo[axis]
            # the halo nodes beyond a bounded edge of the domain are outside it
            trim = inside_domain and not flags[axis]
            low = h if trim and start == 0 else 0
            high = h if trim and start + owned == self.num_gridpoints[axis] else 0
            first.append(low)
            last.append(owned + 2 * h - high)
        spacing = np.asarray(xp.to_numpy(self.grid_spacing), dtype=float)
        start = np.array(
            [
                bounds[0] - h + low
                for bounds, h, low in zip(
                    layout.index_bounds[:ndim], halo, first, strict=True
                )
            ],
            dtype=float,
        )
        num_gridpoints = np.array(
            [stop - low for low, stop in zip(first, last, strict=True)], dtype=int
        )
        lower = np.asarray(xp.to_numpy(self.bounds.lower_bound), dtype=float)
        lower = lower + start * spacing
        upper = lower + (num_gridpoints - 1) * spacing
        periodic = tuple(
            bool(flag) and h == 0 for flag, h in zip(flags, halo, strict=True)
        )
        convert = np.asarray if cpu else xp.asarray
        return BlockGrid(
            bounds=Bounds(lower_bound=convert(lower), upper_bound=convert(upper)),
            grid_spacing=convert(spacing),
            num_gridpoints=num_gridpoints if cpu else xp.asarray(num_gridpoints),
            periodic=periodic,
            geometry=(
                *(float(v) for v in lower),
                *(float(v) for v in spacing),
                *(int(n) for n in num_gridpoints),
                *(int(flag) for flag in periodic),
            ),
            index=tuple(
                slice(low, stop) for low, stop in zip(first, last, strict=True)
            ),
        )

    @method(
        equations={
            r"nodes": r"x_{d,k} = x^{\mathrm{lo}}_d + k\, h_d, \qquad h_d = \frac{x^{\mathrm{hi}}_d - x^{\mathrm{lo}}_d}{N_d - 1} \text{ (bounded)}, \quad h_d = \frac{x^{\mathrm{hi}}_d - x^{\mathrm{lo}}_d}{N_d} \text{ (periodic)}",
            r"lower": r"x^{\mathrm{lo}}_{\mathrm{block},d} = x^{\mathrm{lo}}_d + (s_d - n_h + \ell_d)\, h_d, \qquad \ell_d = n_h \text{ at a bounded lower domain edge}, \ 0 \text{ otherwise}",
            r"count": r"N_{\mathrm{block},d} = n_d + 2 n_h - n_h\,[\text{bounded lower edge}] - n_h\,[\text{bounded upper edge}]",
            r"periodic": r"\mathrm{periodic}_{\mathrm{block},d} = \mathrm{periodic}_d \wedge (n_h = 0)",
        },
        assumptions=(
            "$s_d$ the first owned global node, $n_d$ the owned nodes, $n_h$ the halo width; the edge terms only with `inside_domain` (the grid of `scatter` and `gather`)",
            r"on a periodic axis the last node is one spacing before $x^{\mathrm{hi}}_d$ and neighbours node 0 (mpiarray's `Grid`)",
            r"with halo nodes the kernels see a bounded block, and the halos hold the wrapped-around nodes: on a split periodic axis the markers must already lie in $[x^{\mathrm{lo}}, x^{\mathrm{hi}})$",
            "a split field needs at least `weighting.halo` halo nodes",
        ),
    )
    def block_grid(self, cpu: bool = False, inside_domain: bool = False) -> BlockGrid:
        """The grid of this rank's stored block (halo nodes included), for the kernels.

        Under a spatial decomposition the kernels deposit into and interpolate
        from `Field.local_with_halos`, a block of the global grid that starts
        ``halo`` nodes before the block's first node. They see it as a grid of
        its own: its lower bound is that node, its node count the stored extent.
        A periodic axis is periodic for the kernels only without halo nodes; with
        them the halo nodes hold the wrapped-around nodes (`Field.fill_halos`,
        `Field.exchange_halos`). ``cpu`` returns host arrays, for the NumPy and
        Pyccel kernels. Cached.

        With ``inside_domain`` the grid leaves out the halo nodes beyond a bounded
        edge of the domain, which no exchange fills or collects: the kernels then
        clamp there as on an unsplit field, and a stencil wider than a cell
        neither deposits into nor reads from nodes outside the domain. This is the
        grid of `Field.scatter` and `Field.gather`. ``local_with_halos[grid.index]``
        is the part of the stored block it describes; without ``inside_domain``
        that is all of it.
        """
        key = (cpu, inside_domain)
        grid = self._block_grids.get(key)
        if grid is None:
            grid = self._block_grids[key] = self._make_block_grid(cpu, inside_domain)
        return grid

    # For `Field` --------------------------------------------------------------#

    def create_storage(
        self, num_components: int, dtype: Any, name: str | None = None
    ) -> UniformStorage:
        """Return zeros on the nodes, ``num_components`` values on each."""
        if name is not None:
            raise ValueError(
                f"a UniformMesh keeps no fields by name, got name={name!r}: only an "
                "AMRHierarchy does, to move them in a regrid"
            )
        layout = self.layout(num_components)
        return UniformStorage(self, mpa.zeros(dtype=dtype, layout=layout))

    def node_volumes(self, dtype: Any) -> UniformStorage:
        """Return the volume each node collects in a deposit, the halo nodes filled."""
        volumes = self.create_storage(1, dtype)
        local = xp.ones(volumes.array.local.shape[:-1], dtype=dtype)
        for axis in range(self.ndim):
            start, stop = self.proc_index_bounds[axis]
            factor = np.full(stop - start, float(self.grid_spacing[axis]))
            if not self.periodic[axis]:
                nodes = np.arange(start, stop)
                last = int(self.num_gridpoints[axis]) - 1
                factor[(nodes == 0) | (nodes == last)] *= 0.5
            shape = [1] * self.ndim
            shape[axis] = stop - start
            local = local * xp.asarray(factor).reshape(shape)
        volumes.array.local[..., 0] = local
        volumes.fill_halos()
        return volumes

    def mismatch(self, other: Any) -> str | None:
        """Say how ``other`` differs from this mesh, or None if fields of the two combine.

        Equal grids combine, whether or not they are the same object: the same box,
        nodes and periodic axes, split over the same ranks with the same halo width.
        """
        if other is self:
            return None
        if not isinstance(other, UniformMesh):
            return f"UniformMesh and {type(other).__name__}"
        if self.ndim != other.ndim:
            return f"ndim {self.ndim} and {other.ndim}"
        for name in ("lower_bound", "upper_bound"):
            mine, theirs = getattr(self, name), getattr(other, name)
            if any(
                abs(a - b) > BOUNDS_RTOL * abs(length)
                for a, b, length in zip(mine, theirs, self.sidelengths, strict=True)
            ):
                return f"{name} {mine} and {theirs}"
        for name, label in (
            ("periodic", "periodic axes"),
            ("num_gridpoints", "node counts, so the spacing:"),
            ("num_ghost_points", "halo width num_ghost_points"),
        ):
            mine, theirs = getattr(self, name), getattr(other, name)
            if mine != theirs:
                return f"{label} {mine} and {theirs}"
        mine, theirs = self.layout(1), other.layout(1)
        if mine == theirs:
            return None
        if mine.bounds != theirs.bounds:
            return f"split over the ranks, node cuts {mine.bounds[:-1]} and {theirs.bounds[:-1]}"
        return "split over the ranks: the communicators are not the same"


class UniformStorage:
    """The values of a field on a `UniformMesh`: an `mpiarray.DistributedArray`.

    Its shape is ``num_gridpoints + (num_components,)``; `values` is the stored block,
    halo nodes included. It implements `patchwork.fields.mesh.FieldStorage`, whose
    docstrings describe the methods.
    """

    __slots__ = ("array", "mesh")

    def __init__(self, mesh: UniformMesh, array: DistributedArray) -> None:
        """Hold ``array``, which has a layout of ``mesh``."""
        self.mesh = mesh
        self.array = array

    @property
    def values(self) -> Array:
        """This rank's stored block, halo nodes included."""
        return self.array.local_with_halos

    @property
    def name(self) -> None:
        """None: the mesh keeps no fields."""
        return None

    @property
    def block(self) -> DistributedArray:
        """The distributed array: every rank holds one block of the grid."""
        return self.array

    def on_patch(self, patch: Any) -> DistributedArray:
        """Raise: a uniform grid has no patches."""
        raise TypeError(
            "a field on a UniformMesh has no patches: field.local is this rank's block"
        )

    def export(self, path: Any) -> None:
        """Write the NetCDF file of `patchwork.Field.export`."""
        from patchwork.fields.evaluate import export_field
        from patchwork.fields.field import Field

        export_field(Field._of(self), path)

    def current(self) -> Self:
        """Return this storage: the mesh does not change."""
        return self

    def mismatch(self, other: Any) -> str | None:
        """Say how the mesh of ``other`` differs; see `UniformMesh.mismatch`."""
        return None if other.mesh is self.mesh else self.mesh.mismatch(other.mesh)

    def like(self, *, num_components: int, dtype: Any) -> Self:
        """Return zeros on the same mesh."""
        layout = self.mesh.layout(num_components)
        return type(self)(self.mesh, mpa.zeros(dtype=dtype, layout=layout))

    def with_values(self, values: Array) -> Self:
        """Return a storage holding the stored block ``values``, halo nodes included."""
        layout = self.mesh.layout(int(values.shape[-1]))
        return type(self)(self.mesh, DistributedArray(layout, values))

    def _operand(self, operand: Any) -> Any:
        """Return an operand as `DistributedArray` takes it."""
        if isinstance(operand, UniformStorage):
            count = self.array.shape[-1]
            if operand.array.shape[-1] == count:
                return operand.array
            block = operand.values  # one component, for each of this field's
            block = xp.broadcast_to(block, (*block.shape[:-1], count))
            return DistributedArray(operand.mesh.layout(count), block)
        if xp.isscalar(operand):
            return operand
        operand = xp.asarray(operand)
        if (
            self.array.shape[-1] == 1
            and operand.shape == self.array.shape[:-1]
            and operand.ndim > 0
        ):
            return operand[..., None]  # the nodes of a scalar field
        return operand

    def elementwise(self, op: Callable[..., Any], *operands: Any) -> Any:
        """Return ``op(*operands)``, with zeros in the halo nodes."""
        result = op(*(self._operand(operand) for operand in operands))
        if isinstance(result, tuple):
            return tuple(type(self)(self.mesh, item) for item in result)
        return type(self)(self.mesh, result)

    def update(self, op: Callable[..., Any], operand: Any) -> None:
        """Write ``op(values, operand)`` into the stored block, halo nodes included."""
        other = self.array._coerce_other_data(self._operand(operand))
        op(self.values, other, out=self.values)

    def copy(self) -> Self:
        """Return a storage with a copy of the values, halo nodes included."""
        return type(self)(self.mesh, self.array.copy())

    def astype(self, dtype: Any, copy: bool = True) -> Self:
        """Return a storage with the values converted to ``dtype``."""
        return type(self)(self.mesh, self.array.astype(dtype, copy=copy))

    # Markers ------------------------------------------------------------------#

    def _check_halo(self, weighting: Weighting) -> None:
        """Raise if the grid is split with fewer halo nodes than ``weighting`` needs."""
        mesh = self.mesh
        if mesh.num_ghost_points < weighting.halo and mesh.distributed:
            raise ValueError(
                f"the {weighting.name} weighting needs num_ghost_points >= "
                f"{weighting.halo} on a field split over ranks, this one has "
                f"{mesh.num_ghost_points}"
            )

    def gather(self, positions: Array, weighting: Weighting) -> Array:
        """Interpolate at the marker positions, on the device if both are there."""
        self._check_halo(weighting)
        stored = self.values
        shape = (stored.shape[-1], positions.shape[1])
        if xp.is_gpu(positions) and xp.is_gpu(stored):
            # no copies of the markers or the field
            import cupy  # pyright: ignore[reportMissingImports]  # the GPU extra

            grid = self.mesh.block_grid(inside_domain=True)
            result = cupy.zeros(shape)
            weighting.gather_block(positions, stored[grid.index], result, grid)
            return result
        grid = self.mesh.block_grid(cpu=True, inside_domain=True)
        result_cpu = np.zeros(shape, dtype=float)
        weighting.gather_block(
            xp.to_numpy(positions), xp.to_numpy(stored)[grid.index], result_cpu, grid
        )
        return xp.asarray(result_cpu)

    def scatter(self, positions: Array, values: Array, weighting: Weighting) -> None:
        """Add the marker values to the stored block, on the device if both are there."""
        self._check_halo(weighting)
        data = self.values
        if xp.is_gpu(positions) and xp.is_gpu(data):
            # no copies of the markers or the field
            grid = self.mesh.block_grid(inside_domain=True)
            weighting.scatter_block(positions, values, data[grid.index], grid)
            return
        grid = self.mesh.block_grid(cpu=True, inside_domain=True)
        data_cpu = xp.to_numpy(data)
        weighting.scatter_block(
            xp.to_numpy(positions), xp.to_numpy(values), data_cpu[grid.index], grid
        )
        if data_cpu is not data:
            data[...] = xp.asarray(data_cpu)

    def fill_halos(self) -> None:
        """Fill the halo nodes from the neighbouring ranks (``update_halos``)."""
        self.array.update_halos()

    def accumulate_halos(self) -> None:
        """Add the halo nodes to their owners and clear them."""
        self.array.accumulate_halos()

    # Reductions, derivatives and volumes --------------------------------------#

    def reduce(self, name: str, axis: Any, component: int | None) -> Any:
        """Reduce the array over all ranks; gathered as an array for an ``axis``."""
        data = self.array
        if component is not None:
            one = self.values[..., component : component + 1]
            data = DistributedArray(self.mesh.layout(1), one)
        result = getattr(data, name)(axis=axis)
        return result.gather() if isinstance(result, DistributedArray) else result

    def node_volumes(self) -> Self:
        """Return `UniformMesh.node_volumes` in this field's dtype."""
        return type(self)(self.mesh, self.mesh.node_volumes(self.array.dtype).array)

    def gradient(self) -> Self:
        """Return the central differences of a scalar, with zeros in the halo nodes.

        They run on a copy of the rank's own nodes with one halo node, filled by one
        exchange: the halos of this storage are neither read nor changed. The differences
        are those of `numpy.gradient`, so they do not depend on the split.
        """
        mesh = self.mesh
        dtype = self.array.dtype
        if dtype.kind not in "fc":
            dtype = np.dtype(float)
        work = mpa.zeros(dtype=dtype, layout=mesh.layout(1, halo=1))
        work.local[...] = self.array.local
        work.update_halos()
        result = mesh.create_storage(mesh.ndim, dtype)
        padded = work.local_with_halos[..., 0]
        for axis in range(mesh.ndim):
            spacing = float(mesh.grid_spacing[axis])

            def nodes(
                shift: int, own: slice | int = slice(None), axis: int = axis
            ) -> Array:
                """The rank's own nodes, those along ``axis`` moved by ``shift``."""
                index = [slice(1, -1)] * padded.ndim
                index[axis] = slice(1 + shift, padded.shape[axis] - 1 + shift)
                block = padded[tuple(index)]
                return block[(slice(None),) * axis + (own,)]

            out = result.array.local[..., axis]
            out[...] = (nodes(1) - nodes(-1)) / (2.0 * spacing)
            if mesh.periodic[axis]:
                continue
            start, stop = mesh.proc_index_bounds[axis]
            at = (slice(None),) * axis
            if start == 0:
                out[(*at, 0)] = (nodes(1, 0) - nodes(0, 0)) / spacing
            if stop == mesh.num_gridpoints[axis]:
                out[(*at, -1)] = (nodes(0, -1) - nodes(-1, -1)) / spacing
        return type(self)(mesh, result.array)
