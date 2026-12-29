"""What a `Field` needs from a mesh: the interfaces `Mesh` and `FieldStorage`.

A `Field` refers to a mesh and holds its values in a storage which the mesh creates.
`Field` itself has the algebra (operators, ufuncs, ``cross``, ``dot``, ``magnitude``) and
the checks of the marker arrays, and asks the mesh and the storage for everything that
depends on how the nodes are stored. `patchwork.fields.uniform` has the uniform grid.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from patchwork.fields._types import Array

if TYPE_CHECKING:
    from typing_extensions import Self

    from patchwork.fields.weighting import Weighting

__all__ = ["FieldStorage", "Mesh"]


@runtime_checkable
class Mesh(Protocol):
    """The nodes that fields live on, as `Field` sees them.

    Many fields share one mesh: a field refers to it and never changes it. What moves the
    nodes to other ranks or refines them makes a new mesh.
    """

    @property
    def ndim(self) -> int:
        """The number of axes: a marker position has this many coordinates."""
        ...

    def create_storage(self, num_components: int, dtype: Any) -> FieldStorage:
        """Return zeros on the nodes, ``num_components`` values on each."""
        ...

    def node_volumes(self, dtype: Any) -> FieldStorage:
        """Return the volume each node collects in a deposit, as one component.

        A deposit divided by it is a density. The halo nodes are filled (collective).
        """
        ...

    def mismatch(self, other: Any) -> str | None:
        """Say how ``other`` differs from this mesh, or None if fields of the two combine.

        None means that the `FieldStorage.values` of the two line up node by node, on
        every rank. Otherwise the text names the first difference and both values. It is
        decided without communication; `Field` asks only when the two are not one object.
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
        length (``dot`` makes one component of three), and may be a read-only broadcast as
        an operand of `elementwise`. It holds a value for the halo nodes too, computed from
        those of the operands.
        """
        ...

    def elementwise(self, op: Callable[..., Any], *operands: Any) -> Any:
        """Return ``op(*operands)`` as a new storage (a tuple of them for ``np.modf``, ...).

        ``op`` is an operator or a ufunc. The operands are storages like this one (same mesh
        and components), scalars, or arrays that broadcast against the whole mesh's values.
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

        The halo nodes must be filled for markers near the edge of the rank's part.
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
        """Add the halo nodes to their owners and clear them (collective)."""
        ...

    def gradient(self) -> Self:
        """Return the gradient of one component: ``ndim`` components (collective)."""
        ...
