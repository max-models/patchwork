"""What a `Field` needs from a mesh: the interfaces `Mesh` and `FieldStorage`.

A `Field` refers to a mesh and holds its values in a storage which the mesh creates.
`Field` itself has the algebra (operators, ufuncs, ``cross``, ``dot``, ``magnitude``) and
the checks of the marker arrays, and asks the mesh and the storage for everything that
depends on how the nodes are stored. `patchwork.UniformMesh` and its `UniformStorage`
(`patchwork.fields.uniform`) are the uniform grid, `patchwork.AMRHierarchy` and its
`HierarchyStorage` (`patchwork.mesh.schedules`) the patches of a refined one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from patchwork.fields._types import Array

if TYPE_CHECKING:
    from mpiarray import DistributedArray
    from typing_extensions import Self

    from patchwork.fields.weighting import Weighting

__all__ = ["FieldStorage", "Mesh"]


@runtime_checkable
class Mesh(Protocol):
    """The nodes that fields live on, as `Field` sees them.

    Many fields share one mesh: a field refers to it and never changes it. What moves the
    nodes to other ranks or refines them makes a new mesh; the one exception is
    `patchwork.AMRHierarchy.add_patch`, see `FieldStorage.current`.
    """

    @property
    def ndim(self) -> int:
        """The number of axes: a marker position has this many coordinates."""
        ...

    def create_storage(
        self, num_components: int, dtype: Any, name: str | None = None
    ) -> FieldStorage:
        """Return zeros on the nodes, ``num_components`` values on each.

        With a ``name`` the mesh keeps the field under it; a mesh that keeps no fields
        raises ``ValueError``.
        """
        ...


class FieldStorage(Protocol):
    """The values of one field on this rank's part of a mesh.

    Every method that returns a storage returns one on the same mesh.
    """

    @property
    def mesh(self) -> Mesh:
        """The mesh the values live on."""
        ...

    @property
    def name(self) -> str | None:
        """The name under which the mesh keeps the field, None for any other."""
        ...

    def current(self) -> Self:
        """Return the storage for the mesh as it is now: this one, if that never changes.

        `Field` asks for it before each use. Where nodes were added to the mesh, a field
        that the mesh keeps has a new storage with them, and any other raises
        ``RuntimeError``.
        """
        ...

    def mismatch(self, other: Any) -> str | None:
        """Say how the nodes of the storage ``other`` differ, or None if the two combine.

        None means that the `values` of the two line up node by node, on every rank.
        Otherwise the text names the first difference and both values. It is decided
        without communication.
        """
        ...

    def like(self, *, num_components: int, dtype: Any) -> Self:
        """Return zeros on the same nodes, stored the same way."""
        ...

    @property
    def values(self) -> Array:
        """All stored values of this rank in one array: a writable view, no copy.

        The components are the last axis. The axes before it are the mesh's own business;
        they are the same for all storages of a mesh, so pointwise operations run on whole
        arrays. Halo nodes, where a mesh has them, are part of the array.
        """
        ...

    def with_values(self, values: Array) -> Self:
        """Return a storage holding ``values``, which it does not copy.

        ``values`` has the shape of `values` up to the last axis, which may have another
        length (``dot`` makes one component of three). It holds a value for the halo nodes
        too, computed from those of the operands.
        """
        ...

    def elementwise(self, op: Callable[..., Any], *operands: Any) -> Any:
        """Return ``op(*operands)`` as a new storage (a tuple of them for ``np.modf``, ...).

        ``op`` is an operator or a ufunc. The operands are storages on the same nodes with
        as many components or one, which broadcasts; scalars; or arrays, of one value per
        component or, on a uniform grid, that broadcast against the whole mesh's values.
        The halo nodes of the result are not valid: fill them before a `gather`.
        """
        ...

    def update(self, op: Callable[..., Any], operand: Any) -> None:
        """Write ``op(values, operand)`` into `values`; the operands as in `elementwise`."""
        ...

    def copy(self) -> Self:
        """Return a storage with a copy of the values."""
        ...

    def astype(self, dtype: Any, copy: bool = True) -> Self:
        """Return a storage with the values converted, or this one's if ``copy`` is not set."""
        ...

    def gather(self, positions: Array, weighting: Weighting) -> Array:
        """Interpolate at this rank's markers: ``(ndim, N)`` to ``(num_components, N)``.

        A storage that knows when its halo nodes are not valid fills them first; otherwise
        they must be filled for markers near the edge of the rank's part.
        """
        ...

    def scatter(self, positions: Array, values: Array, weighting: Weighting) -> None:
        """Add this rank's marker ``values``, ``(num_components, N)``, to the nodes.

        What belongs to a neighbour stays in the halo nodes until `accumulate_halos`.
        """
        ...

    def fill_halos(self) -> None:
        """Set the halo nodes to the values of their owners (collective)."""
        ...

    def accumulate_halos(self) -> None:
        """Complete the deposits of `scatter` (collective): every node has its whole value.

        A second call has nothing to add and changes nothing.
        """
        ...

    def gradient(self) -> Self:
        """Return the gradient of one component: ``ndim`` components (collective)."""
        ...

    def node_volumes(self) -> Self:
        """Return the volume each node collects in a deposit, as one component.

        A deposit divided by it is a density. The halo nodes are filled (collective).
        """
        ...

    def reduce(self, name: str, axis: Any, component: int | None) -> Any:
        """Return ``"sum"``, ``"mean"``, ``"min"`` or ``"max"`` over all ranks (collective).

        Over the distinct nodes of the mesh and all components, or one. ``axis`` as in
        NumPy, where the nodes form an array; all axes of the mesh together give a value
        per component on every mesh.
        """
        ...

    @property
    def block(self) -> DistributedArray:
        """The array of the one block that this rank holds: a view with its halo nodes.

        ``RuntimeError`` where the ranks hold several blocks, or none: `on_patch` then.
        """
        ...

    def on_patch(self, patch: Any) -> DistributedArray:
        """Return the array on one ``patch`` of the mesh, a view with its halo nodes.

        ``TypeError`` on a mesh without patches.
        """
        ...

    def export(self, path: Any) -> None:
        """Write the field with its mesh to a file for `Field.load` (collective)."""
        ...
