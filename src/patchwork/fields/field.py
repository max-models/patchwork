"""A field on the nodes of a mesh, split over MPI ranks, with gather and scatter.

`Field` has a mesh (`Field.mesh`), which several fields share, and the values on its nodes.
On a `patchwork.AMRHierarchy` they are the arrays of its patches (`Field.on_patch`).
On a `patchwork.UniformMesh` they are an `mpiarray.DistributedArray` of shape
``num_gridpoints + (num_components,)``: the grid axes are split over the ranks' process
grid with ``num_ghost_points`` halo nodes, the component axis is never split. On both:

- `Field.gather` interpolates the field at marker positions and
  `Field.scatter` deposits marker values onto the nodes, both with a
  `Weighting` (linear cloud-in-cell by default, or
  quadratic, or one of your own) through compiled kernels (Pyccel on the CPU, CUDA
  for CuPy arrays, a NumPy fallback);
- elementwise arithmetic and NumPy ufuncs return new fields; ``sum``, ``min``, ...
  reduce over all ranks;
- `Field.evaluate` returns the field, or a line or plane of it, as an
  `xarray.DataArray`, and `Field.plot` draws it with plasma-plots.

Positions are component-major, ``(ndim, N)``, and per-marker values ``(ncomp, N)``,
as the kernels take them.
"""

from __future__ import annotations

import functools
import operator
from typing import TYPE_CHECKING, Any, Literal

import cunumpy as xp
import mpiarray as mpa
import numpy as np
import scope_profiler as sp
from maybempi import MPI
from methodcard import method
from mpiarray import DistributedArray
from mpiarray.grid import Grid

from patchwork._profiling import PROFILE_TAGS
from patchwork.fields import _method_checks
from patchwork.fields._types import Array, BlockGrid, IndexLike, PathLikeStr
from patchwork.fields.mesh import FieldStorage, Mesh
from patchwork.fields.splines import Splines
from patchwork.fields.uniform import UniformMesh, UniformStorage
from patchwork.fields.weighting import LINEAR, Weighting

if TYPE_CHECKING:
    import xarray as xr
    from simgeometry.shapes import Shape
    from typing_extensions import Self

    from patchwork.mesh.hierarchy import Patch

__all__ = ["BlockGrid", "Field"]


def _marker_dtype(array: Array) -> type:
    """float32 for a float32 marker array, which the kernels take as it is; else float.

    The weightings convert the markers again for a kernel without a float32 instance.
    """
    return np.float32 if getattr(array, "dtype", None) == np.float32 else float


class Field:
    """Values on the nodes of a mesh, split over MPI ranks as the mesh is.

    ``mesh`` is a `patchwork.UniformMesh`, a `patchwork.AMRHierarchy` or another
    `patchwork.fields.mesh.Mesh`. A
    field refers to it and does not change it, so fields share one mesh; everything about
    the grid (bounds, spacing, node coordinates, index ranges, communicator) is there.
    `on_grid` and `from_array` make a uniform mesh too.

    Fields combine when their meshes are the same object, or equal uniform grids; otherwise
    the error names the difference. A field with one component broadcasts over the
    components of another.

    On a hierarchy the operators, ufuncs, `cross`, `dot` and `magnitude` act on the nodes of
    all patches of the rank at once. The halo nodes of a result mean nothing until
    `fill_halos`. With a ``name`` the field is registered on the hierarchy, as with
    `patchwork.AMRHierarchy.allocate_field`, and `patchwork.AMRHierarchy.field` returns it:
    ``regrid`` moves it to the new hierarchy, and it gets the patches that ``add_patch``
    adds. A field without a name, as every result of an operation, is temporary: it stays
    on the patches it was made on, and raises ``RuntimeError`` once a patch was added.
    `gather`, `scatter`, the reductions, `gradient`, `evaluate` and `export` work on all
    patches too. What needs the whole grid as one array (`set_field_data`, `to_numpy`,
    `smooth`, ...) raises ``NotImplementedError`` there. The methods of the hierarchy
    take `storage`.

    Examples:
    --------
    >>> mesh = UniformMesh(2, (0, 0), (1, 1), num_gridpoints=33)
    >>> phi = Field(mesh)
    >>> phi.set_field_data(np.zeros((33, 33)))
    >>> values = phi.gather(np.array([[0.5], [0.25]]))  # (1, 1)

    >>> mesh = AMRHierarchy(base_shape=(32, 32))
    >>> mesh.add_patch(level=1, box=((16, 48), (16, 48)))
    >>> E, B = (Field(mesh, 3, name=name) for name in "EB")
    >>> drift = E.cross(B)
    """

    __array_priority__ = 1000

    def __init__(
        self,
        mesh: Mesh,
        num_components: int = 1,
        dtype: type = float,
        name: str | None = None,
    ) -> None:
        """Create a zero field on ``mesh``, registered there if it has a ``name``."""
        if not isinstance(mesh, Mesh):
            raise TypeError(
                f"a Field needs a mesh such as UniformMesh, got {type(mesh).__name__}; "
                "Field.on_grid makes one of an mpiarray Grid"
            )
        if num_components < 1:
            raise ValueError(f"num_components must be >= 1, got {num_components}")
        self._storage = mesh.create_storage(num_components, xp.dtype(dtype), name)

    @classmethod
    def _of(cls, storage: FieldStorage) -> Self:
        """The field that holds ``storage``."""
        field = cls.__new__(cls)
        field._storage = storage
        return field

    @property
    def _storage(self) -> FieldStorage:
        """The values on the mesh as it is now."""
        return self._held.current()

    @_storage.setter
    def _storage(self, storage: FieldStorage) -> None:
        self._held = storage
        # a hierarchy's storage does not keep it alive, as the hierarchy keeps storages
        self._mesh = storage.mesh

    @property
    def storage(self) -> FieldStorage:
        """The values as the mesh stores them.

        The methods of an `AMRHierarchy` take it instead of a field's name, for a
        field that has none too: ``mesh.interpolate(x, y, field.storage)``.
        """
        return self._storage

    @property
    def _uniform(self) -> UniformStorage:
        """The storage, for what only a uniform grid has."""
        storage = self._storage
        if not isinstance(storage, UniformStorage):
            raise NotImplementedError(
                f"only for a field on a UniformMesh, not on {type(self.mesh).__name__}"
            )
        return storage

    def set_node_cuts(self, cuts: Any) -> None:
        """Move this field to blocks cut at ``cuts`` (``None``: the even split); collective.

        The field gets a new mesh, `UniformMesh.with_node_cuts`; other fields on the old
        one stay there, and combine with this one again when they are cut alike.
        The values move to the ranks of their new
        blocks (``DistributedArray.redistribute``); the halos are filled again
        (`fill_halos`). Every rank passes the same cuts. A field that every
        rank holds whole does not change.
        """
        storage = self._uniform
        if not self.distributed:
            return
        mesh = storage.mesh.with_node_cuts(cuts)
        layout = mesh.layout(self.num_components)
        self._storage = UniformStorage(mesh, storage.array.redistribute(layout))
        self.fill_halos()

    # Construction ------------------------------------------------------------#

    @classmethod
    def on_grid(
        cls,
        grid: Grid,
        num_components: int = 1,
        split: bool = True,
        num_ghost_points: int = 1,
    ) -> Self:
        """Return a zero field on the nodes of ``grid``, split as ``grid`` is.

        On a spatially decomposed grid each rank holds its own nodes plus
        ``num_ghost_points`` halo nodes on every side (1 for `LINEAR`, 2 for
        `QUADRATIC`), which the deposit accumulates into and the interpolation
        reads from (`UniformMesh.block_grid`); otherwise, or with ``split=False``, every rank
        holds the whole grid.
        """
        mesh = UniformMesh.on_grid(grid, split=split, num_ghost_points=num_ghost_points)
        return cls(mesh, num_components=num_components)

    @classmethod
    def from_array(
        cls,
        data: Array,
        lower_bound: tuple,
        upper_bound: tuple,
        comm: MPI.Comm | None = None,
        num_ghost_points: int = 0,
        domain_decomposition: Any = None,
        periodic: bool | tuple[bool, ...] | None = None,
        dtype: type | None = None,
    ) -> Self:
        """Create a field from global scalar (``num_gridpoints``) or component-last data.

        Its mesh is a `UniformMesh` with the nodes of ``data``.
        """
        data = xp.asarray(data, dtype=dtype)
        if data.ndim == 0:
            raise ValueError("Field.from_array requires at least one spatial axis")

        ndim = len(lower_bound)
        if data.ndim == ndim:
            num_gridpoints = data.shape
            num_components = 1
            field_data = data[..., None]
        elif data.ndim == ndim + 1:
            num_gridpoints = data.shape[:-1]
            num_components = data.shape[-1]
            field_data = data
        else:
            raise ValueError(
                f"Expected data with {ndim} or {ndim + 1} dimensions, got {data.ndim}",
            )

        mesh = UniformMesh(
            ndim=ndim,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            num_gridpoints=num_gridpoints,
            num_ghost_points=num_ghost_points,
            comm=comm,
            domain_decomposition=domain_decomposition,
            periodic=periodic,
        )
        field = cls(mesh, num_components, field_data.dtype)  # pyright: ignore[reportArgumentType]
        field.set_field_data(field_data)
        return field

    def _like(self, num_components: int | None = None, dtype: Any = None) -> Self:
        """A zero field of this type on the same mesh."""
        return self._of(
            self._storage.like(
                num_components=(
                    self.num_components if num_components is None else num_components
                ),
                dtype=self.dtype if dtype is None else dtype,
            )
        )

    def copy(self, copy_data: bool = True) -> Self:
        """Return a field on the same mesh, with a copy of the data (or zeros)."""
        return self._of(self._storage.copy()) if copy_data else self._like()

    def astype(self, dtype: type, copy: bool = True) -> Self:
        """Return a field with data converted to ``dtype``."""
        return self._of(self._storage.astype(dtype, copy=copy))

    @property
    def distributed(self) -> bool:
        """Whether the ranks hold different parts of the grid."""
        return self._uniform.mesh.distributed

    # Setting and getting data ------------------------------------------------#

    @staticmethod
    def _fill(array: DistributedArray, data: Array | float) -> None:
        """Set every node from a global array or scalar and zero the halos."""
        stored = array.local_with_halos.shape
        if not xp.isscalar(data) and array.local.shape == stored == data.shape:  # pyright: ignore[reportAttributeAccessIssue]
            # the whole array, without halo nodes, on this rank: a plain copy (a small
            # block with its halo nodes can have the shape of the whole array too)
            array.local_with_halos[...] = data
            return
        array[...] = data
        array.clear_halos()

    def set_field_data(
        self, data: Array | float | DistributedArray, component: int | None = None
    ) -> None:
        """Set the field from a scalar, a global array or a distributed array.

        - a scalar sets every stored node (of one ``component``, or all);
        - a global array of the field's shape ``num_gridpoints + (ncomp,)``, or of
          ``num_gridpoints`` for one ``component`` (or a scalar field): each rank
          copies its own nodes and the halos are zeroed;
        - a `DistributedArray` with the same split (the field's
          shape, or the grid's for one ``component``) is copied block by block,
          halo nodes included, without communication;
        - an array of the stored block's shape (`local_with_halos`) is copied as is.

        A field on a hierarchy takes a scalar only; `on_patch` gives the arrays to fill.
        """
        if component is not None and not 0 <= component < self.num_components:
            raise IndexError(
                f"component {component} is out of range for a field with "
                f"{self.num_components} components"
            )
        if xp.isscalar(data):
            values = self._storage.values
            if component is None:
                values[...] = data
            else:
                values[..., component] = data
            return
        num_gridpoints = self._uniform.mesh.num_gridpoints
        if isinstance(data, DistributedArray):
            target = self.local_with_halos
            if component is not None:
                target = target[..., component]
            if data.local_with_halos.shape != target.shape:
                raise ValueError(
                    f"Expected a stored block of shape {target.shape}, "
                    f"got {data.local_with_halos.shape}"
                )
            target[...] = data.local_with_halos
            return
        data = xp.asarray(data, dtype=self.dtype)

        if component is None and data.shape == self.field_data.shape:
            self._fill(self.field_data, data)
            return

        if (
            component is None
            and self.num_components == 1
            and data.shape == num_gridpoints
        ):
            component = 0

        if component is not None and data.shape == num_gridpoints:
            stored = self.local_with_halos
            own = self.field_data.local.shape[:-1]
            if own == stored.shape[:-1] == data.shape:
                # the whole grid, without halo nodes, on this rank: a plain copy
                stored[..., component] = data
                return
            # each rank writes its own nodes; halos are zeroed as with ``_fill``
            self.field_data[..., component] = data
            self.field_data.clear_halos()
            return

        target = (
            self.local_with_halos
            if component is None
            else self.local_with_halos[..., component]
        )
        if target.shape != data.shape:
            raise ValueError(
                f"Expected data of shape {self.field_data.shape} (global), "
                f"{num_gridpoints} (one component) or {target.shape} (stored "
                f"block), got {data.shape}"
            )
        target[...] = data

    def get_field_data(
        self,
        coordinate: tuple[int, ...] | int | None = None,
        component: int | None = None,
        gathered: bool = False,
    ) -> Array:
        """Return the stored block (or the gathered field), optionally one node or component.

        ``coordinate`` indexes the stored block (halo nodes included), or the global
        field with ``gathered=True``; gathering is collective.
        """
        if isinstance(coordinate, int):
            coordinate = (coordinate,)
        source = self.to_ndarray() if gathered else self.local_with_halos
        if coordinate is not None:
            if len(coordinate) != self.ndim:
                raise ValueError(
                    f"coordinate needs {self.ndim} indices, got {len(coordinate)}"
                )
            data = source[coordinate]
        else:
            data = source
        if component is not None:
            return data[..., component]
        return data

    def _check_index(self, index: tuple, component: int) -> None:
        if len(index) != self.ndim:
            raise ValueError(f"index needs {self.ndim} entries, got {len(index)}")
        if not 0 <= component < self.num_components:
            raise IndexError(f"invalid component {component}")

    def set_value(self, index: IndexLike, value: float, component: int = 0) -> None:
        """Set the node at global ``index``; ranks that do not own it do nothing."""
        if isinstance(index, int):
            index = (index,)
        self._check_index(index, component)  # pyright: ignore[reportArgumentType]
        mesh = self._uniform.mesh
        local_index = []
        for d in range(self.ndim):
            lower, upper = mesh.proc_index_bounds[d]
            if not lower <= index[d] < upper:  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
                return
            local_index.append(index[d] - lower + mesh.num_ghost_points)  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
        self.local_with_halos[tuple(local_index) + (component,)] = value

    def get_value(self, index: IndexLike, component: int = 0) -> Any:
        """Return the node at global ``index`` on every rank (an ``allreduce``: collective)."""
        if isinstance(index, int):
            index = (index,)
        self._check_index(index, component)  # pyright: ignore[reportArgumentType]
        mesh = self._uniform.mesh
        owns = True
        local_index = []
        for d in range(self.ndim):
            low, high = mesh.proc_index_bounds[d]
            if not low <= index[d] < high:  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
                owns = False
                break
            local_index.append(index[d] - low + mesh.num_ghost_points)  # pyright: ignore[reportIndexIssue, reportOperatorIssue]
        value = (
            self.local_with_halos[tuple(local_index) + (component,)] if owns else 0.0
        )
        if mesh.mpi_size > 1:
            # only the owner contributes a value
            value = mesh.comm.allreduce(value, op=MPI.SUM)  # pyright: ignore[reportOptionalMemberAccess]
        return value

    def set_inside(self, shape: Shape, value: float, component: int = 0) -> None:
        """Set the stored nodes inside ``shape`` (a simgeometry shape) to ``value``.

        Every rank sets its own block, halo nodes included, from the shape's
        vectorised ``contains_points``; no communication.
        """
        if not 0 <= component < self.num_components:
            raise IndexError(f"invalid component {component}")
        grid = self._uniform.mesh.block_grid(cpu=True)
        lower = grid.bounds.lower_bound
        axes = [
            lower[d] + grid.grid_spacing[d] * np.arange(grid.num_gridpoints[d])
            for d in range(self.ndim)
        ]
        mesh = np.meshgrid(*axes, indexing="ij")
        points = np.stack([m.ravel() for m in mesh])
        inside = np.asarray(xp.to_numpy(shape.contains_points(points)), dtype=bool)
        mask = xp.asarray(inside.reshape(tuple(grid.num_gridpoints)))
        self.local_with_halos[..., component][mask] = self.dtype.type(value)

    def to_ndarray(self) -> Array:
        """Return the global field data, ``num_gridpoints + (ncomp,)`` (collective)."""
        return self._uniform.array.gather()

    def to_numpy(self) -> np.ndarray:
        """Return the gathered field data as a ``numpy.ndarray`` (collective)."""
        return self._uniform.array.to_numpy()

    def to_cupy(self) -> Array:
        """Return the gathered field data on the active cunumpy backend (collective)."""
        return xp.asarray(self.to_ndarray())

    @property
    def local(self) -> Array:
        """This rank's nodes, without halo nodes: a writable view.

        On a hierarchy with one patch on every rank; `on_patch` on any other.
        """
        return self.field_data.local

    @property
    def local_with_halos(self) -> Array:
        """This rank's stored block, halo nodes included: a writable view.

        This is the array the kernels read and write, on the grid of
        `UniformMesh.block_grid`. On a hierarchy as `local`.
        """
        return self.field_data.local_with_halos

    def on_patch(self, patch: Patch) -> DistributedArray:
        """Return the array on one ``patch`` of the hierarchy, components last.

        A view, on a rank that holds the patch: write its own points with
        ``field.on_patch(patch).local[...] = values``, then call `fill_halos` before
        `gather`, which does not see that the array has changed.
        """
        return self._storage.on_patch(patch)

    def node_volumes(self) -> Self:
        """Return the volume each node collects in a deposit, as a one-component field.

        A node collects one cell, ``prod(grid_spacing)``, and on a bounded axis
        the first and last node half of it (the cell reaches beyond the domain
        on one side). A deposit divided by it is a density whose sum times the
        volumes is the total deposited. The halo nodes are filled from the
        neighbouring ranks; those beyond a bounded domain edge stay zero.

        On a hierarchy a node collects its share of each leaf cell around it, the finest
        cells there are (`patchwork.mesh.node_fields.node_volumes`); in r–z of their rings.
        """
        return self._of(self._storage.node_volumes())

    def component(self, component: int) -> DistributedArray:
        """Return one component as a distributed array sharing this field's storage."""
        if not 0 <= component < self.num_components:
            raise IndexError(f"invalid component {component}")
        storage = self._uniform
        return DistributedArray(
            storage.mesh.layout(1), storage.values[..., component : component + 1]
        )

    # Halos -------------------------------------------------------------------#

    @method(
        equations={
            r"update": r"G^{\mathrm{halo,lo}} \leftarrow G^{\mathrm{interior,hi}}_{\text{left}}, \qquad G^{\mathrm{halo,hi}} \leftarrow G^{\mathrm{interior,lo}}_{\text{right}} \qquad \text{axis by axis}",
        },
        assumptions=(
            "the halo and interior layers along an axis span the whole storage along the others, halos included, so the corner halos are filled too",
            "one block along a periodic axis: copied locally; at a wall the halos are left unchanged",
            "collective; before a gather near the edge of a block",
        ),
    )
    def fill_halos(self) -> None:
        """Fill the halo nodes from the neighbouring ranks (``update_halos``).

        On a hierarchy from the other patches and the level below
        (`patchwork.AMRHierarchy.exchange_halos`).
        """
        self._storage.fill_halos()

    @method(
        equations={
            r"accumulate": r"\rho^{\mathrm{interior,lo}} \mathrel{+}= \rho^{\mathrm{halo,hi}}_{\text{left}}, \qquad \rho^{\mathrm{interior,hi}} \mathrel{+}= \rho^{\mathrm{halo,lo}}_{\text{right}}, \qquad \rho^{\mathrm{halo}} \leftarrow 0 \qquad \text{axis by axis}",
        },
        assumptions=(
            "a value in a corner halo reaches the diagonal neighbour in two steps, so the result equals the serial deposit",
            "one block along a periodic axis: added locally; at a wall the halo values are dropped (with `inside_domain` nothing was deposited there)",
            "collective; after a deposit",
        ),
    )
    def exchange_halos(self) -> None:
        """Add the halo nodes to their owners on the neighbouring ranks and clear them.

        Call it after a deposit (`scatter`) into a distributed field, and into any field
        on a hierarchy, where it also adds up the copies of a node in several patches;
        without a deposit since the last call it does nothing there.
        """
        self._storage.accumulate_halos()

    # Reductions and filters --------------------------------------------------#

    def _reduce(self, name: str, axis: Any, component: int | None) -> Any:
        if component is not None and not 0 <= component < self.num_components:
            raise IndexError(f"invalid component {component}")
        return self._storage.reduce(name, axis, component)

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        component: int | None = None,
    ) -> Any:
        """Sum the field over all ranks, optionally for one component (collective).

        On a hierarchy every distinct node counts once, with the value of the finest patch
        that holds it, whatever the size of its cells: an integral is
        ``(field * field.node_volumes()).sum()``. This holds in r–z too. ``axis`` can then
        only name all axes of the mesh, ``(0, 1)`` in 2D, for a value per component. The
        same for `mean`, `min` and `max`.
        """
        return self._reduce("sum", axis, component)

    def mean(
        self,
        axis: int | tuple[int, ...] | None = None,
        component: int | None = None,
    ) -> Any:
        """Return the mean over all ranks, optionally for one component; see `sum`."""
        return self._reduce("mean", axis, component)

    def min(
        self,
        axis: int | tuple[int, ...] | None = None,
        component: int | None = None,
    ) -> Any:
        """Return the minimum over all ranks, optionally for one component; see `sum`."""
        return self._reduce("min", axis, component)

    def max(
        self,
        axis: int | tuple[int, ...] | None = None,
        component: int | None = None,
    ) -> Any:
        """Return the maximum over all ranks, optionally for one component; see `sum`."""
        return self._reduce("max", axis, component)

    @staticmethod
    def _resolve_smoothing_kernel(
        filter_name: Literal["binomial", "gaussian", "uniform"],
    ) -> Array:
        """Return a normalized 1-D kernel for separable smoothing."""
        kernels = {
            "binomial": xp.asarray([1.0, 2.0, 1.0], dtype=float),
            "gaussian": xp.asarray([1.0, 4.0, 6.0, 4.0, 1.0], dtype=float),
            "uniform": xp.asarray([1.0, 1.0, 1.0], dtype=float),
        }
        if filter_name not in kernels:
            raise ValueError(
                f"Unsupported smoothing filter {filter_name!r}. "
                "Expected one of: 'binomial', 'gaussian', 'uniform'.",
            )
        kernel = kernels[filter_name]
        return kernel / xp.sum(kernel)

    @staticmethod
    def _convolve_axis(
        data: Array,
        kernel: Array,
        axis: int,
        periodic: bool,
    ) -> Array:
        """Apply a 1-D convolution along one axis, preserving the input shape."""
        radius = int(kernel.size // 2)
        if radius == 0:
            return data.copy()

        pad_width = [(0, 0)] * data.ndim
        pad_width[axis] = (radius, radius)
        pad_mode = "wrap" if periodic else "constant"
        padded = xp.pad(data, pad_width=pad_width, mode=pad_mode)

        filtered = xp.zeros_like(data, dtype=float)
        for offset, weight in enumerate(kernel):
            slices = [slice(None)] * data.ndim
            slices[axis] = slice(offset, offset + data.shape[axis])
            filtered += weight * padded[tuple(slices)]
        return filtered

    @method(
        equations={
            r"filter": r"G^{\mathrm{new}}_k = \sum_{m=-R}^{R} a_m\, G_{k+m}, \qquad a^{\mathrm{binomial}} = \tfrac14 [1, 2, 1], \quad a^{\mathrm{gaussian}} = \tfrac1{16} [1, 4, 6, 4, 1], \quad a^{\mathrm{uniform}} = \tfrac13 [1, 1, 1]",
            r"boundary": r"G_k = 0 \text{ outside a bounded axis}, \qquad G_{k+N} = G_k \text{ on a periodic axis}",
        },
        assumptions=(
            "separable: the one-dimensional filter along each axis in turn, `passes` times",
            "the sum is kept on a periodic axis, not near a bounded edge",
            "under MPI with halos of width $R$ when every block is at least $R$ nodes wide (the same result as on the gathered field), gathered otherwise",
        ),
        symbolic=_method_checks.smoothing_rules,
    )
    @sp.profile("patchwork.Field.smooth", tags=PROFILE_TAGS)
    def smooth(
        self,
        filter_name: Literal["binomial", "gaussian", "uniform"] = "binomial",
        passes: int = 1,
        component: int | None = None,
        in_place: bool = True,
    ) -> Self:
        """Smooth the field with a separable low-pass filter.

        Smoothing is applied independently per component and per axis. For
        periodic axes, values wrap around. For non-periodic axes, out-of-domain
        values are treated as zero. Under MPI it exchanges halos of the filter's
        width when every rank's block is at least that wide, and gathers otherwise.
        """
        if passes < 1:
            raise ValueError("passes must be >= 1")
        if component is not None and not (0 <= component < self.num_components):
            raise ValueError(
                f"component must be in [0, {self.num_components - 1}], got {component}",
            )

        target = self if in_place else self.copy()
        kernel = self._resolve_smoothing_kernel(filter_name=filter_name)
        periodic = target._uniform.mesh.periodic
        comp_indices = (
            [component] if component is not None else list(range(target.num_components))
        )

        radius = int(kernel.size // 2)
        if target._can_smooth_with_halos(radius):
            target._smooth_with_halos(kernel, passes, comp_indices)
            return target

        gathered = target.to_ndarray()
        for comp in comp_indices:
            smoothed = xp.asarray(gathered[..., comp], dtype=float)
            for _ in range(passes):
                for axis in range(target.ndim):
                    smoothed = target._convolve_axis(
                        smoothed,
                        kernel=kernel,
                        axis=axis,
                        periodic=periodic[axis],
                    )
            gathered[..., comp] = smoothed

        self._fill(target.field_data, gathered.astype(target.dtype, copy=False))
        return target

    def _can_smooth_with_halos(self, radius: int) -> bool:
        """Return whether smoothing can run on each rank's block plus halos.

        That needs a distributed field and every rank's block at least
        ``radius`` nodes wide, so one neighbour supplies each halo. All ranks
        reach the same answer without communicating.
        """
        layout = self.field_data.layout
        if radius == 0 or not layout.distributed:
            return False
        return all(
            min(layout.local_shape_of(rank)[axis] for rank in range(layout.size))
            >= radius
            for axis in range(self.ndim)
        )

    def _smooth_with_halos(
        self,
        kernel: Array,
        passes: int,
        comp_indices: list[int],
    ) -> None:
        """Smooth in place, exchanging only halos of width ``kernel.size // 2``.

        Gives the same result as smoothing the gathered array: filled halos
        wrap on periodic axes and stay zero at physical boundaries.
        """
        field_data = self.field_data
        radius = int(kernel.size // 2)
        work = mpa.zeros(
            dtype=float,
            layout=self._uniform.mesh.layout(self.num_components, halo=radius),
        )
        work.local[...] = field_data.local
        interior = work.layout.interior
        for _ in range(passes):
            for axis in range(self.ndim):
                work.update_halos(axis)
                # the full extent (with halos) along ``axis``, the interior elsewhere
                padded_index = list(interior)
                padded_index[axis] = slice(None)
                padded = work.local_with_halos[tuple(padded_index)]
                num_cells = padded.shape[axis] - 2 * radius
                filtered = xp.zeros_like(work.local)
                for offset, weight in enumerate(kernel):
                    window = [slice(None)] * padded.ndim
                    window[axis] = slice(offset, offset + num_cells)
                    filtered += weight * padded[tuple(window)]
                work.local[...] = filtered

        for comp in comp_indices:
            field_data.local[..., comp] = work.local[..., comp]
        field_data.clear_halos()

    def smooth_binomial(
        self, passes: int = 1, component: int | None = None, in_place: bool = True
    ) -> Self:
        """Smooth the field with the 3-point binomial kernel ``[1, 2, 1] / 4``."""
        return self.smooth("binomial", passes, component, in_place)

    def smooth_gaussian(
        self, passes: int = 1, component: int | None = None, in_place: bool = True
    ) -> Self:
        """Smooth the field with the 5-point Gaussian-like kernel ``[1, 4, 6, 4, 1] / 16``."""
        return self.smooth("gaussian", passes, component, in_place)

    def smooth_uniform(
        self, passes: int = 1, component: int | None = None, in_place: bool = True
    ) -> Self:
        """Smooth the field with a 3-point moving-average kernel."""
        return self.smooth("uniform", passes, component, in_place)

    # Derivatives -------------------------------------------------------------#

    @method(
        equations={
            r"central": r"(\partial_d G)_k = \frac{G_{k+1} - G_{k-1}}{2 h_d}, \qquad G_{-1} = G_{N-1},\ G_N = G_0 \text{ on a periodic axis}",
            r"ends": r"(\partial_d G)_0 = \frac{G_1 - G_0}{h_d}, \qquad (\partial_d G)_{N-1} = \frac{G_{N-1} - G_{N-2}}{h_d} \quad \text{(bounded axis)}",
        },
        order=2,
        assumptions=(
            "a scalar field; second order inside and across a periodic seam, first order at the ends of a bounded axis (`numpy.gradient`, `edge_order=1`)",
            "the order is checked on a periodic axis; on a hierarchy see `patchwork.mesh.node_fields.NodeGradient`",
            "a split field exchanges one layer of halo nodes; the result does not depend on the split",
        ),
        symbolic=_method_checks.gradient_rules,
        problem=_method_checks.gradient_problem,
    )
    @sp.profile("patchwork.Field.gradient", tags=PROFILE_TAGS)
    def gradient(self) -> Self:
        """Return the gradient of a scalar field: a field with ``ndim`` components.

        Second-order central differences inside the domain and across a periodic
        seam, first-order one-sided differences at the ends of a bounded axis (as
        `numpy.gradient`). A split field exchanges one layer of halo nodes (collective),
        whatever its halo width; its own halo nodes are neither read nor changed, and
        those of the result are zero. The result does not depend on the split.

        On a hierarchy the differences are taken in every patch, whose halo at a
        coarse-fine edge comes from quadratic interpolation of the level below, and a node
        has the difference of its finest patch (`patchwork.mesh.node_fields.NodeGradient`).
        In r–z the components are along r and z. Not for mapped hierarchies.
        """
        if self.num_components != 1:
            raise ValueError(
                f"gradient() needs a scalar field, this one has {self.num_components} "
                "components"
            )
        return self._of(self._storage.gradient())

    # Evaluation and plotting -------------------------------------------------#

    def evaluate(
        self,
        x: Any = None,
        y: Any = None,
        z: Any = None,
        component: int | None = None,
        name: str | None = None,
        units: str | None = None,
        r: Any = None,
    ) -> xr.DataArray:
        """Evaluate the field as an ``xarray.DataArray`` with ``x``, ``y``, ``z`` dims.

        Each axis takes a scalar, a list, a one-dimensional array or a ``range``
        in physical coordinates. A scalar fixes that axis and drops its dimension
        (it stays as a scalar coordinate); a sequence becomes a dimension, and
        several sequences form their tensor-product mesh. An omitted axis keeps
        the grid nodes, so ``field.evaluate()`` is the field data itself, without
        interpolation. For scattered points, pass ``xarray.DataArray`` coordinates
        that share a dimension, e.g. ``dims="points"``. Values between nodes are
        interpolated linearly; periodic axes wrap around. Coordinates outside the
        domain raise ``ValueError``.

        A field with several components has a ``component`` dimension, unless one
        is chosen with ``component=``; a single-component field has none.
        ``name`` and ``units`` label the result (``units`` goes to
        ``attrs["units"]``, which plots show on the axis or colorbar).

        Under MPI this gathers the global field, so call it on every rank.

        On a hierarchy the values are those of `gather`, each from the finest patch at the
        point, the same array on every rank. An omitted axis has the nodes of the finest
        level over the whole domain, so give coordinates for a deep hierarchy. The axes of
        an r–z hierarchy are ``r`` and ``z``. Points where the hierarchy has no patch are
        NaN. Not for mapped hierarchies.

        Examples:
        --------
        >>> phi.evaluate()  # (x, y) on the grid nodes
        >>> phi.evaluate(y=0.0)  # a line profile along x
        >>> phi.evaluate(x=np.linspace(0, 1, 200), y=[0.25, 0.5])
        >>> E.evaluate(z=0.1, component=0)
        """
        from patchwork.fields.evaluate import evaluate_field

        return evaluate_field(
            self,
            {"r": r, "x": x, "y": y, "z": z},
            component=component,
            name=name,
            units=units,
        )

    def plot(
        self,
        ax: Any = None,
        x: Any = None,
        y: Any = None,
        z: Any = None,
        component: int | None = None,
        name: str | None = None,
        units: str | None = None,
        r: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Plot the field with plasma-plots and return its ``PlotResult``.

        ``x``, ``y``, ``z``, ``r``, ``component``, ``name`` and ``units`` are as in
        `evaluate`. A one-dimensional result is drawn as a line, a
        two-dimensional one as a colour map. A 3D field with no axis fixed is
        shown on its ``z`` midplane. Other keyword arguments (``cmap``, ``vmin``,
        ``title``, ``backend``, ...) go to ``plasma_plots``. Needs the ``plot``
        extra. `patchwork.plot_patches` draws a registered field patch by patch, with the
        outlines of the patches.

        Under MPI, call it on every rank: the field is gathered everywhere.

        Examples:
        --------
        >>> phi.plot()
        >>> phi.plot(y=0.5)  # line profile
        >>> E.plot(ax=ax, component=1, cmap="RdBu_r", symmetric=True)
        """
        from patchwork.fields.evaluate import plot_field

        return plot_field(
            self,
            {"r": r, "x": x, "y": y, "z": z},
            component=component,
            name=name,
            units=units,
            ax=ax,
            **kwargs,
        )

    # Gather and scatter ------------------------------------------------------#

    def _marker_positions(self, positions: Array | float) -> Array:
        """Return ``positions`` as a ``(ndim, N)`` float array (float32 kept).

        A float (1-D fields) or a 1-D array of length ``ndim`` is one point; a
        1-D array is otherwise ``N`` points of a 1-D field.
        """
        if isinstance(positions, float):
            if self.ndim != 1:
                raise ValueError(
                    f"a float is one point of a 1D field, not {self.ndim}D"
                )
            return xp.array([[positions]], dtype=float)

        if isinstance(positions, (list, tuple, np.ndarray)) or xp.is_gpu(positions):
            positions = xp.asarray(positions, dtype=_marker_dtype(positions))  # pyright: ignore[reportArgumentType]
            if positions.ndim == 1:
                if self.ndim == 1:
                    return positions.reshape((1, -1))  # (1, N)
                if positions.shape[0] != self.ndim:
                    raise ValueError(
                        f"Expected {self.ndim} coordinates, got {positions.shape[0]}"
                    )
                return positions.reshape((self.ndim, 1))  # one point
            if positions.ndim == 2:
                if positions.shape[0] != self.ndim:
                    raise ValueError(
                        f"Expected positions with shape ({self.ndim}, N), "
                        f"got {positions.shape}"
                    )
                return positions
            raise ValueError(f"Unsupported shape: {positions.shape}")

        raise TypeError(
            "Unsupported format for positions: "
            f"type={type(positions)}, "
            f"shape={getattr(positions, 'shape', 'N/A')}",
        )

    def _marker_values(self, values: Array | float, num_positions: int) -> Array:
        """Return ``values`` as a ``(num_components, N)`` float array (float32 kept).

        A number is the same value for every marker and component; a 1-D array is
        ``N`` values of a scalar field, or the components of one marker.
        """
        if isinstance(values, (float, int)):
            return xp.full((self.num_components, num_positions), values, dtype=float)
        if not (isinstance(values, (list, tuple, np.ndarray)) or xp.is_gpu(values)):
            raise TypeError(
                "Unsupported format for values: "
                f"type={type(values)}, "
                f"shape={getattr(values, 'shape', 'N/A')}",
            )
        values = xp.asarray(values, dtype=_marker_dtype(values))
        if values.ndim == 1:
            if values.shape[0] == num_positions:
                values = values.reshape((1, num_positions))
            elif num_positions == 1 and values.shape[0] == self.num_components:
                values = values.reshape((self.num_components, 1))
            else:
                raise ValueError(
                    f"Expected {num_positions} values (or {self.num_components} "
                    f"components of one marker), got {values.shape}"
                )
        elif values.ndim != 2 or values.shape[1] != num_positions:
            raise ValueError(
                f"Expected values with shape ({self.num_components}, {num_positions}), "
                f"got {values.shape}"
            )
        if values.shape[0] != self.num_components:
            raise ValueError(
                f"Expected {self.num_components} components, got {values.shape[0]}"
            )
        return values

    @staticmethod
    def _weighting(weighting: Weighting | Splines) -> Weighting:
        """The weighting on the nodes, of a `Splines` too."""
        return weighting.nodes if isinstance(weighting, Splines) else weighting

    @sp.profile("patchwork.Field.gather", tags=PROFILE_TAGS)
    def gather(
        self, positions: Array | float, weighting: Weighting | Splines = LINEAR
    ) -> Array:
        """Interpolate the field at marker positions with ``weighting``.

        ``positions`` has shape ``(ndim, N)`` (or is one point as a 1-D array of
        length ``ndim``); the result has shape ``(num_components, N)``. With the
        built-in weightings a position outside the grid uses its edge nodes; on a
        periodic axis without halos it wraps around. Under MPI each rank
        interpolates from its own block, so its markers must lie in it, and the
        halo nodes must be filled (`fill_halos`) for markers near its edge.

        On a hierarchy (`patchwork.AMRHierarchy.interpolate`, collective) each marker reads
        the finest patch that holds it, and must be on the rank that
        ``mesh.owner(*positions, field.storage)`` gives. Cells are half open: on an edge
        between two patches it is the patch that starts there, on the upper wall of the
        domain the last cell. On a periodic axis a position is wrapped into the domain;
        outside the domain the result is zero. The halo nodes are filled first if an
        operation has changed the field since they were. A weighting of degree 2 or more
        needs a halo of 2 nodes (`patchwork.AMRHierarchy.allocate_field`), and folds its
        stencil onto the edge nodes of the marker's patch where it would reach past them.
        """
        return self._storage.gather(
            self._marker_positions(positions), self._weighting(weighting)
        )

    @sp.profile("patchwork.Field.scatter", tags=PROFILE_TAGS)
    def scatter(
        self,
        positions: Array | float,
        values: Array | float,
        weighting: Weighting | Splines = LINEAR,
    ) -> None:
        """Add marker values to the nodes with ``weighting`` (linear by default).

        ``positions`` has shape ``(ndim, N)`` and ``values`` ``(ncomp, N)``; a 1-D
        ``values`` of length ``N`` is one component, a number is the same value
        for every marker. The values are added to the stored block, halo nodes
        included; under MPI call `exchange_halos` afterwards. A marker with
        a zero value contributes nothing, whatever its position.

        On a hierarchy (`patchwork.AMRHierarchy.deposit`, collective) a marker deposits in
        the finest patch that holds it, with the ranks, edges and weightings of `gather`,
        and nothing outside the domain. The total is kept for every degree. The copies of
        a node in several patches have parts of its value until `exchange_halos`, on one
        rank too, so call it before the hierarchy is saved or regridded as well:
        `gather`, `fill_halos`, `gradient` and the reductions call it first, the
        operators raise ``RuntimeError``.
        """
        if not (
            type(positions) is np.ndarray
            and type(values) is np.ndarray
            and positions.ndim == 2
            and values.ndim == 2
            and positions.shape[0] == self.ndim
            and values.shape[0] == self.num_components
            and values.shape[1] == positions.shape[1]
            and positions.dtype == np.float64
            and values.dtype == np.float64
        ):
            # not the deposit of every step: marker arrays to check and convert
            positions = self._marker_positions(positions)
            values = self._marker_values(values, positions.shape[1])
        self._storage.scatter(positions, values, self._weighting(weighting))

    @method(
        equations={
            r"density": r"n_{\mathbf k} \mathrel{+}= \frac{1}{V_{\mathbf k}} \sum_i W_{\mathbf k}(\mathbf x_i)\, q_i",
            r"volume": r"V_{\mathbf k} = \prod_d h_d \cdot \prod_{d\ \text{bounded}} \left(1 - \tfrac12 [k_d = 0] - \tfrac12 [k_d = N_d - 1]\right)",
            r"total": r"\sum_{\mathbf k} V_{\mathbf k}\, n_{\mathbf k} = \sum_i q_i",
        },
        assumptions=(
            "the weighting $W$ of `scatter`, linear by default; each value is one component, e.g. $w$, $w v_x$, $w v_x v_y$ for the velocity moments",
            "a bounded boundary node collects half a cell, so its deposit is divided by half the volume",
            "on a split field each rank passes the markers of its own block; the halos are exchanged here (collective)",
        ),
        components=("patchwork.fields.weighting.Weighting.scatter_block",),
        symbolic=_method_checks.density_rules,
    )
    @sp.profile("patchwork.Field.deposit_density", tags=PROFILE_TAGS)
    def deposit_density(
        self,
        positions: Array | float,
        values: Array | float,
        weighting: Weighting | Splines = LINEAR,
    ) -> None:
        """Add the density of the marker ``values`` to the nodes: a deposit over the node volumes.

        Scatters ``values`` (``(ncomp, N)``, or ``(N,)`` for one component) into
        a zero field like this one, exchanges its halos on a split field, divides
        it by `node_volumes` and adds it to this field's nodes; the halo nodes are
        left as they are. With a velocity moment per component (``w``,
        ``w v_x``, ...) this gives ``n``, ``n u_x``, ... Collective on a split
        field. With markers spread over the ranks of a replicated field, sum the
        result over the ranks.

        On a hierarchy (collective) every copy of a node gets its density. The volumes are
        those of the linear weights. A higher degree folds its stencil at the edge of a
        patch, so there a uniform cloud does not get a uniform density: up to 16 %
        too much for degree 2 and 33 % for degree 3 at the corner of a finer patch.
        The total is exact.
        """
        deposit = self._like()
        deposit.scatter(positions, values, weighting)
        deposit.exchange_halos()
        density = deposit / self.node_volumes()  # zero in the halo nodes
        self._storage.update(xp.add, density._storage)

    # Arithmetic --------------------------------------------------------------#

    def _check_field_compatibility(self, other: Field, components: bool = True) -> None:
        """Raise unless ``other`` is a field on the same mesh, or an equal one.

        With ``components=False`` the component counts may differ.
        """
        if not isinstance(other, Field):
            raise TypeError(f"expected a Field, got {type(other).__name__}")
        difference = self._storage.mismatch(other._storage)
        if difference is not None:
            raise ValueError(f"the fields do not lie on the same nodes: {difference}")
        if components and self.num_components != other.num_components:
            raise ValueError(
                f"the fields need the same number of components, not "
                f"{self.num_components} and {other.num_components}"
            )

    def _elementwise(self, op: Any, *operands: Any) -> Any:
        """Apply ``op`` to fields, scalars and arrays; the result is a field, or several.

        A scalar field (one component) broadcasts over the components of a vector
        field, on either side; the result takes the type and the mesh of the first
        field with the most components.
        """
        fields = [item for item in operands if isinstance(item, Field)]
        template = max(fields, key=lambda field: field.num_components)
        count = template.num_components
        for field in fields:
            template._check_field_compatibility(field, components=False)
            if field.num_components not in (1, count):
                raise ValueError(
                    f"cannot combine fields with {field.num_components} and {count} "
                    "components; one of them may have one"
                )
        result = template._storage.elementwise(
            op,
            *(item._storage if isinstance(item, Field) else item for item in operands),
        )
        if isinstance(result, tuple):
            return tuple(template._of(item) for item in result)
        return template._of(result)

    def _binary(self, other: Any, op: Any, reflected: bool = False) -> Self:
        """Apply an elementwise binary operation; ``reflected`` swaps the operands."""
        operands = (other, self) if reflected else (self, other)
        return self._elementwise(op, *operands)

    def _binary_iop(self, other: Any, op: Any) -> Self:
        """Apply an in-place elementwise operation, halo nodes included."""
        if isinstance(other, Field):
            self._check_field_compatibility(other, components=False)
            if other.num_components not in (1, self.num_components):
                raise ValueError(
                    f"cannot update a field with {self.num_components} components "
                    f"by one with {other.num_components}"
                )
            other = other._storage
        self._storage.update(op, other)
        return self

    def cross(self, other: Self) -> Self:
        """Return the pointwise cross product of two 3-component fields."""
        self._check_field_compatibility(other, components=False)
        if self.num_components != 3 or other.num_components != 3:
            raise ValueError(
                "the cross product needs fields with 3 components, not "
                f"{self.num_components} and {other.num_components}"
            )
        mine, theirs = self._storage.values, other._storage.values
        return self._of(self._storage.with_values(xp.cross(mine, theirs)))

    def _sum_components(self, values: Array) -> Self:
        """A scalar field with the sum over the components of ``values``, in their dtype."""
        total = xp.sum(values, axis=-1, keepdims=True).astype(values.dtype, copy=False)
        return self._of(self._storage.with_values(total))

    def dot(self, other: Self) -> Self:
        """Return the pointwise dot product as a scalar field."""
        self._check_field_compatibility(other)
        product = self._storage.values * other._storage.values
        return self._sum_components(product)

    def magnitude(self) -> Self:
        """Return the pointwise vector magnitude as a scalar field."""
        values = self._storage.values
        total = self._sum_components(values * values)._storage
        return self._of(total.with_values(xp.sqrt(total.values)))

    # I/O ---------------------------------------------------------------------#

    def export(self, file_path: PathLikeStr) -> None:
        """Write the field to a NetCDF file (``.nc``), through xarray.

        The file holds the node values (``x``, ``y``, ``z`` and, for several
        components, ``component``), the bounds and the periodic flags; the split
        over ranks is not stored. Collective under MPI: rank 0 writes.

        On a hierarchy it is an HDF5 file (``.h5``) with the patches and this one field,
        under its name or as ``"field"``, that `patchwork.AMRHierarchy.load` reads too.
        Fields that belong together go in one file with `patchwork.AMRHierarchy.save`.
        """
        self._storage.export(file_path)

    @classmethod
    def load(
        cls,
        file_path: PathLikeStr,
        comm: MPI.Comm | None = None,
        num_ghost_points: int = 0,
        domain_decomposition: Any = None,
    ) -> Self:
        """Read a field written by `export`, split as the arguments say.

        A field on a hierarchy comes with a new hierarchy as its ``mesh``, on any number of
        ranks, where it is registered under its name in the file. ``num_ghost_points`` and
        ``domain_decomposition`` are for a uniform grid.
        """
        from patchwork.mesh.output import is_hierarchy

        if is_hierarchy(file_path):
            if num_ghost_points or domain_decomposition is not None:
                raise ValueError(
                    f"{file_path} holds a field on an AMRHierarchy, which takes neither "
                    "num_ghost_points nor domain_decomposition"
                )
            from patchwork.mesh.hierarchy import AMRHierarchy

            mesh = AMRHierarchy.load(file_path, comm=comm)
            if len(mesh.field_names) != 1:
                raise ValueError(
                    f"{file_path} holds the fields {mesh.field_names}, not one: use "
                    "AMRHierarchy.load(path).field(name)"
                )
            return cls._of(mesh.field(mesh.field_names[0]).storage)
        import xarray as xr

        with xr.open_dataarray(file_path) as array:
            array = array.load()
        data = np.asarray(array.values)
        num_components = int(array.attrs["num_components"])
        if num_components == 1 and "component" in array.dims:
            data = data[..., 0]
        periodic = tuple(bool(flag) for flag in np.atleast_1d(array.attrs["periodic"]))
        return cls.from_array(
            data,
            lower_bound=tuple(
                float(v) for v in np.atleast_1d(array.attrs["lower_bound"])
            ),
            upper_bound=tuple(
                float(v) for v in np.atleast_1d(array.attrs["upper_bound"])
            ),
            comm=comm,
            num_ghost_points=num_ghost_points,
            domain_decomposition=domain_decomposition,
            periodic=periodic if any(periodic) else None,
        )

    # Properties --------------------------------------------------------------#

    @property
    def mesh(self) -> Any:
        """The mesh the field lives on, shared with other fields."""
        return self._mesh

    @property
    def name(self) -> str | None:
        """The name under which the mesh keeps the field, None for a temporary one."""
        return self._held.name

    @property
    def ndim(self) -> int:
        """Return the number of axes of the mesh."""
        return self._mesh.ndim

    @property
    def dtype(self) -> Any:
        """Return the data type."""
        return self._storage.values.dtype

    @property
    def num_components(self) -> int:
        """Return the number of field components."""
        return int(self._storage.values.shape[-1])

    @property
    def field_data(self) -> DistributedArray:
        """Return the distributed array holding the field.

        On a hierarchy that of the patch, where every rank holds one.
        """
        return self._storage.block

    # Python protocols --------------------------------------------------------#

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Array:
        """Return the gathered field data for NumPy interoperability."""
        array = self.to_ndarray()
        if dtype is not None:
            return array.astype(dtype, copy=False if copy is None else copy)
        if copy:
            return array.copy()
        return array

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any):
        """Apply NumPy/CuPy ufuncs elementwise to field data."""
        if method != "__call__":
            return NotImplemented
        if kwargs.pop("out", None) is not None:
            return NotImplemented

        op = functools.partial(ufunc, **kwargs) if kwargs else ufunc
        return self._elementwise(op, *inputs)

    def __getitem__(self, index: IndexLike) -> Any:
        """Return global node values (``field_data[index]``)."""
        return self._uniform.array[index]

    def __setitem__(self, index: IndexLike, value: Any) -> None:
        """Set global node values (``field_data[index] = value``)."""
        self._uniform.array[index] = value

    def __add__(self, other: Any) -> Self:
        """Return the element-wise sum with a scalar, an array or a compatible field."""
        return self._binary(other, operator.add)

    def __radd__(self, other: Any) -> Self:
        """Return the reflected element-wise sum."""
        return self._binary(other, operator.add, reflected=True)

    def __iadd__(self, other: Any) -> Self:
        """Add to this field in place."""
        return self._binary_iop(other, xp.add)

    def __sub__(self, other: Any) -> Self:
        """Return the element-wise difference."""
        return self._binary(other, operator.sub)

    def __rsub__(self, other: Any) -> Self:
        """Return the reflected element-wise difference."""
        return self._binary(other, operator.sub, reflected=True)

    def __isub__(self, other: Any) -> Self:
        """Subtract from this field in place."""
        return self._binary_iop(other, xp.subtract)

    def __mul__(self, other: Any) -> Self:
        """Return the element-wise product."""
        return self._binary(other, operator.mul)

    def __rmul__(self, other: Any) -> Self:
        """Return the reflected element-wise product."""
        return self._binary(other, operator.mul, reflected=True)

    def __imul__(self, other: Any) -> Self:
        """Multiply this field in place."""
        return self._binary_iop(other, xp.multiply)

    def __truediv__(self, other: Any) -> Self:
        """Return the element-wise quotient."""
        return self._binary(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> Self:
        """Return the reflected element-wise quotient."""
        return self._binary(other, operator.truediv, reflected=True)

    def __itruediv__(self, other: Any) -> Self:
        """Divide this field in place."""
        return self._binary_iop(other, xp.divide)

    def __pow__(self, other: Any) -> Self:
        """Raise this field elementwise."""
        return self._binary(other, operator.pow)

    def __rpow__(self, other: Any) -> Self:
        """Raise values elementwise with reflected operands."""
        return self._binary(other, operator.pow, reflected=True)

    def __neg__(self) -> Self:
        """Return a field with all components negated."""
        return self._elementwise(operator.neg, self)

    def __abs__(self) -> Self:
        """Return absolute field values."""
        return self._elementwise(operator.abs, self)

    def __lt__(self, other: Any) -> Self:
        """Compare field data elementwise."""
        return self._binary(other, operator.lt)

    def __le__(self, other: Any) -> Self:
        """Compare field data elementwise."""
        return self._binary(other, operator.le)

    def __eq__(self, other: object) -> Self:  # type: ignore[override]
        """Compare field data elementwise."""
        return self._binary(other, operator.eq)

    def __ne__(self, other: object) -> Self:  # type: ignore[override]
        """Compare field data elementwise."""
        return self._binary(other, operator.ne)

    def __gt__(self, other: Any) -> Self:
        """Compare field data elementwise."""
        return self._binary(other, operator.gt)

    def __ge__(self, other: Any) -> Self:
        """Compare field data elementwise."""
        return self._binary(other, operator.ge)

    __hash__ = None  # type: ignore[assignment]  # mutable, compared elementwise

    def __repr__(self) -> str:
        """Return the developer-facing string representation."""
        mesh = self.mesh
        if not isinstance(mesh, UniformMesh):
            return f"{type(self).__name__}({self._held!r})"
        return (
            f"{type(self).__name__}(ndim={self.ndim}, "
            f"num_gridpoints={mesh.num_gridpoints}, "
            f"num_components={self.num_components}, "
            f"lower_bound={tuple(float(v) for v in mesh.lower_bound)}, "
            f"upper_bound={tuple(float(v) for v in mesh.upper_bound)}, "
            f"distributed={self.distributed})"
        )

    def __str__(self) -> str:
        """Return a summary of the field and this rank's block."""
        if not isinstance(self.mesh, UniformMesh):
            return repr(self)
        return (
            f"{self!r}\n"
            f"rank {self.mesh.mpi_rank}: stored block {self.local_with_halos.shape}, "
            f"index bounds {self.mesh.proc_index_bounds}"
        )
