"""Schedules as index arrays: the fields of a rank in one flat array, and where every point is.

The halo exchange and the restriction (`patchwork.mesh.halos`) take their geometry
from the compiled ``mesh_schedules`` kernel as rows of points, each point a patch
and its index in the patch's *storage box* (its own points and the halo, in C
order). This module turns those rows into what a rank executes:

- `flat_field`: the storage of every patch of a field that the rank holds, one
  after the other in one flat array (each patch's array then lives there, see
  `mpiarray.DistributedArray.use_storage`), so that a schedule is a few gathers and
  scatters over all patches at once instead of a loop over them. A field with
  components has them next to each other at every point: the rows count points, and
  `component_rows` turns them into the indices of the values (`HierarchyStorage`);
- `Placement`: for points of patches, the rank that holds them and their index in
  that rank's flat array;
- `geometry`: the kernel's rows for a field.

Moving values between ranks is `mpiarray.IndexPlan`.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from math import prod
from typing import TYPE_CHECKING, Any, TypeAlias

import cunumpy as xp
import mpiarray as mpa
import numpy as np
from maybempi import MPI

from patchwork.kernels import fast_restrict as _fast_restrict
from patchwork.kernels import fast_restrict_plan as _fast_restrict_plan
from patchwork.kernels import fast_schedule_sizes as _fast_schedule_sizes
from patchwork.kernels import fast_schedules as _fast_schedules
from patchwork.kernels import mesh_schedules as _mesh_schedules
from patchwork.mesh.hierarchy import staggering

# Load the compiled kernels once, at module import, not at the first halo.
try:
    _mesh_schedules.kernel.selected()
    _fast_schedules.kernel.selected()
    _fast_restrict.kernel.selected()
    _fast_schedule_sizes.kernel.selected()
    _size_out = np.zeros(6, dtype=np.int64)
    _warm_ratios = np.array([[1, 1, 1], [2, 2, 2]], dtype=np.int64)
    _fast_schedule_sizes.kernel(
        1,
        np.array([0], dtype=np.int64),
        np.array([0, 2, 0, 1, 0, 1], dtype=np.int64),
        _warm_ratios,
        np.zeros(3, dtype=np.int64),
        1,
        1,
        0,
        _size_out,
    )
    if _fast_schedules.kernel.selected() == "cpp":
        for _dim in (1, 2, 3):
            _levels = np.array([0, 1, 1], dtype=np.int64)
            _base = np.array([2, 2, 2][:_dim] + [1] * (3 - _dim), dtype=np.int64)
            _box = np.array([[0, 2], [0, 2], [0, 1]], dtype=np.int64).reshape(-1)
            _boxf1 = np.array([[0, 2], [0, 2], [0, 1]], dtype=np.int64).reshape(-1)
            _boxf2 = np.array([[2, 4], [0, 2], [0, 1]], dtype=np.int64).reshape(-1)
            if _dim == 3:
                _box = np.array([[0, 2]] * 3, dtype=np.int64).reshape(-1)
                _boxf1 = np.array([[0, 2]] * 3, dtype=np.int64).reshape(-1)
                _boxf2 = np.array([[2, 4], [0, 2], [0, 2]], dtype=np.int64).reshape(-1)
            _boxes = np.concatenate([_box, _boxf1, _boxf2])
            _node = np.zeros(3, dtype=np.int64)
            _off = np.array([0, 20000, 40000], dtype=np.int64)
            _ranks = np.zeros(3, dtype=np.int64)
            _counts = np.zeros(5, dtype=np.int64)
            _cols = 2**_dim
            _cap = 500
            _fast_schedules.kernel(
                _dim,
                _levels,
                _boxes,
                _warm_ratios,
                _base,
                _node,
                1,
                1,
                _off,
                _off,
                _ranks,
                0,
                0,
                _cap,
                _cap,
                _cap * _cols,
                _cap,
                _cols,
                2**_dim,
                _counts,
                np.empty(_cap * 4, dtype=np.int64),
                np.empty(_cap * 2, dtype=np.int64),
                np.empty(_cap * _cols, dtype=np.int64),
                np.empty(_cap * _cols, dtype=np.float64),
                np.empty(_cap * _cols * 2, dtype=np.int64),
                np.empty(_cap * 3, dtype=np.int64),
                np.empty(_cap * 2**_dim * 2, dtype=np.int64),
            )
except Exception:  # noqa: BLE001 -- no compiled kernel: the NumPy/Python fallback runs
    pass

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import EllipsisType

    from mpiarray import DistributedArray

    from patchwork.fields.splines import Splines
    from patchwork.fields.weighting import Weighting
    from patchwork.mesh.hierarchy import AMRHierarchy, Patch

# A pre-faulted workspace for the first fast schedule build, so the measured
# first call does not pay page faults on its output arrays.
_SCHEDULE_POOL_INT: np.ndarray | None = None
_SCHEDULE_POOL_FLOAT: np.ndarray | None = None
try:
    _SCHEDULE_POOL_INT = np.empty(600_000, dtype=np.int64)
    _SCHEDULE_POOL_FLOAT = np.empty(200_000, dtype=np.float64)
    # Touch every page now: calloc/empty pages on a fresh process otherwise
    # fault during the first schedule build, which the target measures.
    _SCHEDULE_POOL_INT.fill(1)
    _SCHEDULE_POOL_INT.fill(0)
    _SCHEDULE_POOL_FLOAT.fill(1.0)
    _SCHEDULE_POOL_FLOAT.fill(0.0)
except Exception:  # noqa: BLE001
    _SCHEDULE_POOL_INT = None
    _SCHEDULE_POOL_FLOAT = None
_NO_SIZES = np.zeros(6, dtype=np.int64)


def checked_components(count: Any) -> None:
    """Raise ``ValueError`` unless ``count`` is None or an integer of at least 1."""
    if count is None:
        return
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError(
            f"num_components must be None or an integer >= 1, got {count!r}"
        )


def _hashable(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _geometry_of(spec: dict[str, Any]) -> tuple:
    return (spec["centering"], _hashable(spec["halo"]), _hashable(spec["split"]))


def _axes(split: Any, ndim: int) -> tuple[int, ...]:
    """The option ``split`` of a field as the sorted axes."""
    if split is None:
        return ()
    axes = (split,) if np.ndim(split) == 0 else split
    return tuple(sorted(int(axis) % ndim for axis in axes))


def field_layout(
    hierarchy: AMRHierarchy, spec: dict[str, Any], patch: Patch, *, points: bool = False
) -> mpa.Layout:
    """The layout of a field with the options ``spec`` on a ``patch`` this rank holds.

    The components are a last axis that is never split and has no halo; with ``points``
    the layout is that of the points alone, as of a scalar field. Kept per shape, ranks
    and options. Not collective.
    """
    count = None if points else spec.get("num_components")
    key = (*_geometry_of(spec), count, patch.shape, patch.ranks)
    found = hierarchy._point_layouts.get(key)
    if found is None:
        nodal = staggering(spec["centering"], hierarchy.ndim)
        shape = tuple(n + on for n, on in zip(patch.shape, nodal, strict=True))
        found = mpa.Layout(
            shape, comm=patch.comm, split=spec["split"], halo=spec["halo"]
        )
        if count is not None:
            found = mpa.Layout(
                (*shape, int(count)),
                comm=patch.comm,
                # as resolved for the points: an axis counted from the end is one of theirs
                split=found.split or None,
                halo=(*found.halo, 0),
            )
        hierarchy._point_layouts[key] = found
    return found


def _reduced(name: str, values: np.ndarray) -> Any:
    """``np.sum``, ``np.min`` or ``np.max`` of one rank's values, none included."""
    if values.size or name == "sum":
        return getattr(np, name)(values)
    kind = values.dtype.kind  # what leaves the results of the other ranks as they are
    if kind == "b":
        return np.bool_(name == "min")
    if kind in "iu":
        limits = np.iinfo(values.dtype)
        return values.dtype.type(limits.max if name == "min" else limits.min)
    return values.dtype.type(np.inf if name == "min" else -np.inf)


def _over_ranks(name: str, local: np.ndarray, comm: Any) -> np.ndarray:
    """The reductions ``local`` of the ranks combined, the same on all."""
    if comm.Get_size() == 1:
        return local
    kind = local.dtype
    values = (
        local.astype(np.int8) if kind.kind == "b" else local
    )  # MPI has no min of a bool
    found = np.empty_like(values)
    comm.Allreduce(
        values, found, op={"sum": MPI.SUM, "min": MPI.MIN, "max": MPI.MAX}[name]
    )
    return found.astype(kind)


class HierarchyStorage:
    """The values of a field on this rank: one flat array over all its patches.

    `AMRHierarchy.storage` gives that of a registered field, `like` makes one of the same
    points that is registered nowhere, for an intermediate result. Every operation of
    `AMRHierarchy` that takes the name of a field takes a storage instead. It implements
    `patchwork.fields.mesh.FieldStorage`, whose docstrings describe the methods that
    `patchwork.Field` uses.

    ``data`` is the flat 1D array (NumPy or CuPy); ``offsets[p]`` is the first *point* of
    patch ``p`` (numbered as `AMRHierarchy.patches`) in it, ``-1`` where this rank does not
    hold the patch. A patch's points are its own and its halo, in C order. A field with
    components has them one after the other at every point, so a value is at
    ``point * components + component``; `values` is ``data`` with the components on an axis
    of their own, of length 1 for a scalar field. ``spec`` are the options of `AMRHierarchy.allocate_field`, ``name`` the
    field's name, None for an unregistered one.

    A registered field's storage is made again when a patch is added: an operation given
    the old one takes the present one of that name. An unregistered one is of no use then,
    and raises ``RuntimeError``.

    ``stale_halos`` says that the points have changed since `AMRHierarchy.exchange_halos`
    last filled the halos: by a method of the hierarchy or of `patchwork.Field`, which every
    rank calls, so that it is the same on all. A write into the arrays is not seen.
    ``open_deposit`` says that the copies of a node, in several patches or halos, hold parts
    of its value since `AMRHierarchy.deposit`, until they are added up.
    """

    __slots__ = (
        "__weakref__",
        "_arrays",
        "_mesh",
        "components",
        "data",
        "name",
        "offsets",
        "open_deposit",
        "spec",
        "stale_halos",
    )

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        spec: dict[str, Any],
        data: Any,
        offsets: np.ndarray,
        name: str | None = None,
    ) -> None:
        """Wrap ``data``; see the class docstring."""
        # weak: the hierarchy keeps the storages of its fields
        self._mesh = weakref.ref(hierarchy)
        self.spec = spec
        self.data = data
        self.offsets = offsets
        self.name = name
        #: the values per point: 1 for a scalar field and for ``num_components=1``
        self.components = int(spec.get("num_components") or 1)
        self._arrays: dict[int, DistributedArray] | None = None
        self.stale_halos = True
        self.open_deposit = False

    @property
    def mesh(self) -> AMRHierarchy:
        """The hierarchy whose patches the values are on."""
        found = self._mesh()
        if found is None:
            raise RuntimeError("the hierarchy of this field no longer exists")
        return found

    @property
    def num_components(self) -> int | None:
        """The length of the component axis, or None for a scalar field, which has none."""
        return self.spec.get("num_components")

    @property
    def points(self) -> int:
        """The points of the field on this rank, halos included: 0 without a patch."""
        if not (self.offsets >= 0).any():
            return 0
        return int(self.data.size) // self.components

    @property
    def values(self) -> Any:
        """A view of every value on this rank, halos included: ``(points, components)``."""
        held = self.data[: self.points * self.components]
        return held.reshape(-1, self.components)

    def like(
        self,
        data: Any = None,
        *,
        num_components: int | None | EllipsisType = ...,
        dtype: Any = None,
    ) -> HierarchyStorage:
        """An unregistered storage on the same points, zero or with ``data``.

        ``data`` has the shape of `values`; it is used as it is, not copied, where it is
        contiguous. Its type is that of the new field unless ``dtype`` is given.
        ``num_components`` is by default this field's. A conservative field gives an
        ordinary one. Not collective, no loop over the patches.
        """
        count = self.num_components if num_components is ... else num_components
        checked_components(count)
        points = self.points
        shape = (points, count or 1)
        zero = data is None
        if data is None:
            kind = self.data.dtype if dtype is None else np.dtype(dtype)
            data = xp.zeros(max(points, 1) * (count or 1), dtype=kind)
        else:
            if tuple(data.shape) != shape:
                raise ValueError(
                    f"the values of this field have shape {shape}, got {tuple(data.shape)}"
                )
            if dtype is not None:
                data = data.astype(dtype, copy=False)
            if points:
                data = xp.get_array_module(data).ascontiguousarray(data).reshape(-1)
            else:  # never empty, as the storage of a registered field
                data = xp.zeros(count or 1, dtype=data.dtype)
        spec = {
            **self.spec,
            "dtype": data.dtype,
            "conservative": False,
            "num_components": count,
            "units": None,
            "long_name": None,
        }
        made = HierarchyStorage(self.mesh, spec, data, self.offsets)
        made.stale_halos = not zero
        return made

    def component(self, number: int) -> HierarchyStorage:
        """A copy of one component as an unregistered scalar storage."""
        return self.like(
            self.data[number :: self.components][: self.points, None].copy(),
            num_components=None,
        )

    def set_component(self, number: int, values: HierarchyStorage) -> None:
        """Write a scalar storage on the same points into one component."""
        self.data[number :: self.components] = values.data

    def array(self, patch: Patch) -> DistributedArray:
        """The field on one ``patch`` this rank holds, as a view: `Patch.field` by storage."""
        hierarchy = self.current().mesh
        numbers = hierarchy._shared_schedule(
            "numbers", None, lambda: {id(p): n for n, p in enumerate(hierarchy.patches)}
        )
        if id(patch) not in numbers:
            raise ValueError(
                f"the level-{patch.level} patch {patch.box} is not one of the field's "
                "hierarchy (after a regrid take those of the new one)"
            )
        if self.name is not None:
            return patch.field(self.name)
        if self._arrays is None:
            self._arrays = {}
            for number, one in enumerate(hierarchy.patches):
                if one.is_local:
                    layout = field_layout(hierarchy, self.spec, one)
                    shape = tuple(
                        hi - lo + 2 * h
                        for (lo, hi), h in zip(
                            layout.index_bounds, layout.halo, strict=True
                        )
                    )
                    start = int(self.offsets[number]) * self.components
                    view = self.data[start : start + prod(shape)].reshape(shape)
                    self._arrays[id(one)] = mpa.DistributedArray(layout, view)
        try:
            return self._arrays[id(patch)]
        except KeyError:
            raise RuntimeError(
                f"this rank holds no part of the level-{patch.level} patch {patch.box}: "
                f"it is on ranks {patch.ranks} (see AMRHierarchy.local_patches)"
            ) from None

    # What `patchwork.Field` asks: `patchwork.fields.mesh.FieldStorage` ----------------#

    def current(self) -> HierarchyStorage:
        """The storage with the patches of now; ``RuntimeError`` if it has none."""
        return flat_field(self.mesh, self)

    def _check_deposit(self) -> None:
        """Raise if the values are the parts of a deposit, which no pointwise operation takes."""
        if self.open_deposit:
            raise RuntimeError(
                "the deposit into this field is not complete, so its nodes have parts of "
                "their values: call exchange_halos first"
            )

    def mismatch(self, other: Any) -> str | None:
        """Say how the points of ``other`` differ from these, or None if they are the same."""
        if not isinstance(other, HierarchyStorage):
            return f"AMRHierarchy and {type(other.mesh).__name__}"
        self._check_deposit()
        other._check_deposit()
        if other.mesh is not self.mesh:
            name = self.name or other.name or "name"
            return (
                "two hierarchies. regrid returns a new one and moves the registered fields "
                f"to it: continue with new.field({name!r})"
            )
        if self.spec["centering"] != other.spec["centering"]:
            return (
                f"centering {self.spec['centering']!r} and {other.spec['centering']!r}"
            )
        ndim = self.mesh.ndim
        if self.spec["halo"] != other.spec["halo"]:
            return f"halo widths {self.spec['halo']} and {other.spec['halo']}"
        split = _axes(self.spec["split"], ndim)
        if split != (theirs := _axes(other.spec["split"], ndim)):
            return f"split along the axes {split} and {theirs}"
        return None

    def with_values(self, values: Any) -> HierarchyStorage:
        """An unregistered storage holding ``values``; its halos are stale."""
        self._check_deposit()
        count = values.shape[-1] if values.ndim else 0
        same = count == self.components
        scalar = self.num_components if same else None
        return self.like(values, num_components=scalar if count == 1 else count)

    def _operand(self, operand: Any) -> Any:
        """An operand as an array that broadcasts against `values`."""
        if isinstance(operand, HierarchyStorage):
            operand._check_deposit()
            return operand.values
        if xp.isscalar(operand):
            return operand
        array = xp.get_array_module(self.data).asarray(operand)
        if array.ndim > 1 or array.size not in (1, self.components):
            raise ValueError(
                f"an array of shape {array.shape} does not fit a field with "
                f"{self.components} components on a hierarchy: it takes a number or one "
                "value per component (use field.on_patch for the points)"
            )
        return array

    def _settle_errors(self, op: Any, arrays: list[Any], result: Any) -> None:
        """Report the floating-point errors of the patches' own points, and only those.

        The halo points of ``result`` that are not finite are set to zero.
        """
        halo = halo_points(self.mesh, self)
        inside = False
        for one in result if isinstance(result, tuple) else (result,):
            if one.dtype.kind not in "fc":
                inside = True  # an integer or a bool does not show the error
                one[halo] = 0
                continue
            values = one[halo]
            values[~np.isfinite(values)] = 0.0
            one[halo] = values
            with np.errstate(all="ignore"):  # faster than to look at every value
                inside = inside or not np.isfinite(np.sum(one))
        if inside:  # again without the halos, for NumPy to warn or raise as it is told
            own = np.ones(self.points, dtype=bool)
            own[halo] = False
            op(*(a[own] if np.ndim(a) == 2 else a for a in arrays))

    def elementwise(self, op: Callable[..., Any], *operands: Any) -> Any:
        """Return ``op(*operands)``, computed on the flat arrays: no loop over patches.

        The halo points take part, since leaving them out costs more than the operation.
        Their values mean nothing, but on the host a division by one that was never filled
        gives neither a warning nor an infinite value.
        """
        arrays = [self._operand(operand) for operand in operands]
        errors: list[str] = []
        with np.errstate(
            divide="call",
            over="call",
            invalid="call",
            call=lambda kind, flag: errors.append(kind),
        ):
            result = op(*arrays)
        if errors:
            self._settle_errors(op, arrays, result)
        if isinstance(result, tuple):
            return tuple(self.with_values(item) for item in result)
        return self.with_values(result)

    def update(self, op: Callable[..., Any], operand: Any) -> None:
        """Write ``op(values, operand)`` into `values`; the halos are stale then."""
        self._check_deposit()
        values = self.values
        if op in (xp.add, xp.subtract, xp.multiply):  # no error from an unfilled halo
            op(values, self._operand(operand), out=values)
        else:
            result = self.elementwise(op, self, operand).values
            xp.get_array_module(values).copyto(values, result, casting="same_kind")
        self.stale_halos = True

    def copy(self) -> HierarchyStorage:
        """An unregistered storage with a copy of the values, halos included."""
        made = self.like(self.values.copy())
        made.stale_halos = self.stale_halos
        made.open_deposit = self.open_deposit
        return made

    def astype(self, dtype: Any, copy: bool = True) -> HierarchyStorage:
        """The values converted to ``dtype``; this storage itself if nothing is to do."""
        if not copy and self.data.dtype == np.dtype(dtype):
            return self
        made = self.like(self.values.astype(dtype))
        made.stale_halos = self.stale_halos
        made.open_deposit = self.open_deposit
        return made

    def on_patch(self, patch: Patch) -> DistributedArray:
        """`array` with the components on a last axis, of length 1 for a scalar field."""
        array = self.array(patch)
        if self.num_components is not None:
            return array
        layout = field_layout(self.mesh, {**self.spec, "num_components": 1}, patch)
        return mpa.DistributedArray(layout, array.local_with_halos[..., None])

    @property
    def block(self) -> DistributedArray:
        """The array of this rank's patch, where every rank holds one."""
        mesh = self.mesh
        size = mesh.comm.Get_size()
        patches = mesh.patches
        held = [r for p in patches for r in p.ranks] if len(patches) <= size else []
        if sorted(held) != list(range(size)):
            raise RuntimeError(
                f"this needs one patch on every rank, and the hierarchy has {len(patches)} "
                f"patches on {size} ranks: use field.on_patch(patch)"
            )
        return self.on_patch(mesh.local_patches[0])

    def _finish_deposit(self) -> None:
        """Bring a deposit that was left in the copies of the nodes together (collective)."""
        if self.open_deposit:
            self.accumulate_halos()

    def fill_halos(self) -> None:
        """`AMRHierarchy.exchange_halos` (collective)."""
        self._finish_deposit()
        self.mesh.exchange_halos(self.name or self)

    def accumulate_halos(self) -> None:
        """Complete a deposit (collective): `AMRHierarchy.accumulate_halos`, for all copies.

        Afterwards every copy of a node has its whole value, not only the owner. Without a
        deposit since the last call there is nothing to add, and nothing is done.
        """
        if not self.open_deposit:
            return
        from patchwork.mesh.node_fields import node_copies

        self.mesh.accumulate_halos(self.name or self)
        node_copies(self).spread(self)

    def _splines(self, weighting: Weighting) -> Splines:
        """The `patchwork.Splines` with the nodes of ``weighting``: a built-in one if it is."""
        from patchwork.fields.splines import SPLINES, Splines

        for built in SPLINES.values():
            if built.nodes is weighting:
                return built
        # the degree is only a label here: the weighting runs its own kernels
        return Splines(weighting.degree, weighting)  # pyright: ignore[reportArgumentType]

    def _coordinates(self, positions: Any) -> Any:
        """The marker positions on the side, host or device, where the values are."""
        if xp.is_gpu(self.data) == xp.is_gpu(positions):
            return positions
        return xp.to_cupy(positions) if xp.is_gpu(self.data) else xp.to_numpy(positions)

    def gather(self, positions: Any, weighting: Weighting) -> Any:
        """`AMRHierarchy.interpolate` (collective); fills the halos first if they are stale."""
        shape = self._splines(weighting)
        self._finish_deposit()
        if self.stale_halos:
            self.fill_halos()
        field = self.name or self
        found = self.mesh.interpolate(
            *self._coordinates(positions), name=field, splines=shape
        )
        return found[None] if self.num_components is None else found

    def scatter(self, positions: Any, values: Any, weighting: Weighting) -> None:
        """`AMRHierarchy.deposit` on top of the present values (collective)."""
        shape = self._splines(weighting)
        self.mesh._shape(self, shape, "scatter")  # raises before anything has changed
        if not self.open_deposit:
            from patchwork.mesh.node_fields import node_copies

            # the copies of a node are added up later: only one may have its value
            node_copies(self).keep_owners(self)
            self.open_deposit = True
        charge = self._coordinates(values)
        self.mesh.deposit(
            *self._coordinates(positions),
            charge[0] if self.num_components is None else charge,
            name=self.name or self,
            reset=False,
            splines=shape,
        )

    def reduce(self, name: str, axis: Any, component: int | None) -> Any:
        """``"sum"``, ``"mean"``, ``"min"`` or ``"max"`` over the distinct nodes (collective).

        A node counts once, with the value on the finest patch. ``axis`` may name all axes
        of the mesh together: then the result has a value per component.
        """
        from patchwork.mesh.node_fields import node_copies

        ndim = self.mesh.ndim
        if axis is not None:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            if sorted(axes) != list(range(ndim)):
                raise NotImplementedError(
                    f"{name} over axis={axis!r}: the nodes of an AMRHierarchy form no "
                    f"array, so it takes all its axes together, {tuple(range(ndim))}, or "
                    "none"
                )
        self._finish_deposit()
        copies = node_copies(self)
        columns = range(self.components) if component is None else [component]
        parts = [copies.owners(self, c) for c in columns]
        kind = "sum" if name == "mean" else name
        local = np.stack([_reduced(kind, xp.to_numpy(part)) for part in parts])
        total = _over_ranks(kind, local, self.mesh.comm)
        if axis is None:
            total = getattr(np, kind)(total)
        elif component is not None:
            total = total[0]
        if name == "mean":
            count = copies.num_nodes * (len(columns) if axis is None else 1)
            total = total / count
        return total

    def gradient(self) -> HierarchyStorage:
        """The central differences of a scalar: `patchwork.mesh.node_fields.NodeGradient`."""
        from patchwork.mesh.node_fields import node_gradient

        self._finish_deposit()
        return node_gradient(self)

    def node_volumes(self) -> HierarchyStorage:
        """A copy of `patchwork.mesh.node_fields.node_volumes` in this field's dtype."""
        from patchwork.mesh.node_fields import node_volumes

        dtype = self.data.dtype if self.data.dtype.kind in "fc" else float
        return node_volumes(self).astype(dtype)

    def export(self, path: Any) -> None:
        """Write the field and its hierarchy to an HDF5 file (collective)."""
        from patchwork.mesh.output import save

        self._finish_deposit()
        save(self.mesh, path, fields={self.name or "field": self})

    def __repr__(self) -> str:
        """The name, the points on this rank and the options of the field."""
        name = "unregistered" if self.name is None else repr(self.name)
        return (
            f"HierarchyStorage({name}, points={self.points}, "
            f"num_components={self.num_components}, centering={self.spec['centering']!r})"
        )


#: What the operations of `AMRHierarchy` take as a field: its name or its storage.
FieldLike: TypeAlias = "str | HierarchyStorage"


def flat_field(hierarchy: AMRHierarchy, name: FieldLike) -> HierarchyStorage:
    """The storage of field ``name`` on this rank, made on first use and kept.

    Moves the storage of every patch this rank holds into it (the arrays stay the
    same objects); made again after `AMRHierarchy.add_patch`. Not collective. A storage
    is checked instead: the present one if it is of a registered field.
    """
    if isinstance(name, HierarchyStorage):
        if name.mesh is not hierarchy:
            raise ValueError("the field is on another hierarchy")
        if name.name is None:
            if name.offsets.size != len(hierarchy.patches):
                raise RuntimeError(
                    "this field was made before a patch was added to its hierarchy: make "
                    "it again, or give a field that has to stay a name"
                )
            return name
        name = name.name
    found = hierarchy._flats.get(name)
    if found is not None:
        return found
    spec = field_spec(hierarchy, name)
    count = int(spec.get("num_components") or 1)
    patches = hierarchy.patches
    offsets = np.full(len(patches), -1, dtype=np.int64)
    arrays: list[tuple[int, Any, tuple[int, ...], int]] = []
    total = 0
    for number, patch in enumerate(patches):
        if patch.is_local:
            array = patch.field(name)
            shape = array.local_with_halos.shape
            size = prod(shape)
            offsets[number] = total // count
            arrays.append((total, array, shape, size))
            total += size
    data = xp.zeros(max(total, count), dtype=spec["dtype"])
    # Touch the zeroed buffer now: a lazy calloc'd array faults its pages in
    # the first schedule execution instead of here, where the field is made.
    data.fill(0)
    for start, array, shape, size in arrays:
        array.use_storage(data[start : start + size].reshape(shape))
    found = HierarchyStorage(hierarchy, spec, data, offsets, name)
    hierarchy._flats[name] = found
    return found


def node_storage(
    hierarchy: AMRHierarchy, num_components: int, dtype: Any
) -> HierarchyStorage:
    """An unregistered storage of zeros on the nodes, with the default halo and split.

    One component gives a scalar field, without an axis for it. Not collective.
    """
    checked_components(num_components)
    count = int(num_components)
    spec = {
        "dtype": np.dtype(dtype),
        "halo": 1,
        "split": 0,
        "centering": "node",
        "conservative": False,
        "num_components": None if count == 1 else count,
        "units": None,
        "long_name": None,
    }

    def places() -> tuple[np.ndarray, int]:
        offsets = np.full(len(hierarchy.patches), -1, dtype=np.int64)
        total = 0
        for number, patch in enumerate(hierarchy.patches):
            if patch.is_local:
                offsets[number] = total
                layout = field_layout(hierarchy, spec, patch, points=True)
                total += prod(layout.storage_shape)
        return offsets, total

    offsets, total = hierarchy._shared_schedule("places", _geometry_of(spec), places)
    data = xp.zeros(max(total, 1) * count, dtype=spec["dtype"])
    made = HierarchyStorage(hierarchy, spec, data, offsets)
    made.stale_halos = False
    return made


def halo_points(hierarchy: AMRHierarchy, name: FieldLike) -> np.ndarray:
    """The numbers of a field's halo points on this rank, those outside the domain too."""

    def build() -> np.ndarray:
        spec = field_spec(hierarchy, name)
        masks = [np.zeros(0, dtype=bool)]
        for patch in hierarchy.local_patches:
            layout = field_layout(hierarchy, spec, patch, points=True)
            mask = np.ones(layout.storage_shape, dtype=bool)
            mask[layout.interior] = False
            masks.append(mask.reshape(-1))
        return np.flatnonzero(np.concatenate(masks))

    return hierarchy._shared_schedule(
        "halo points", geometry_key(hierarchy, name), build
    )


def field_spec(hierarchy: AMRHierarchy, name: FieldLike) -> dict[str, Any]:
    """The options of a field given by name or storage (`AMRHierarchy.allocate_field`)."""
    if isinstance(name, HierarchyStorage):
        return flat_field(hierarchy, name).spec
    try:
        return hierarchy._field_specs[name]
    except KeyError as exc:
        raise KeyError(f"hierarchy has no field {name!r}") from exc


def point_layout(hierarchy: AMRHierarchy, field: FieldLike, patch: Patch) -> mpa.Layout:
    """The layout of the points of ``field`` on a ``patch`` this rank holds."""
    spec = field_spec(hierarchy, field)
    if isinstance(field, str) and spec.get("num_components") is None:
        return patch.field(field).layout
    return field_layout(hierarchy, spec, patch, points=True)


def _padded(values: tuple, fill: int) -> np.ndarray:
    return np.array(tuple(values) + (fill,) * (3 - len(values)), dtype=np.int64)


def _patch_meta(hierarchy: AMRHierarchy) -> tuple:
    """The hierarchy's patches, boxes, levels, first ranks, shared and whole flag.

    Rebuilt after a patch is added (`AMRHierarchy._patch_meta` is cleared then);
    the arrays are read-only inputs for the schedules.
    """
    patches = hierarchy.patches
    meta = getattr(hierarchy, "_patch_meta", None)
    if meta is not None and meta[0] is patches:
        return meta
    count = len(patches)
    ndim = hierarchy.ndim
    boxes = np.zeros((count, 3, 2), dtype=np.int64)
    boxes[:, :, 1] = 1
    levels = np.empty(count, dtype=np.int64)
    first_ranks = np.empty(count, dtype=np.int64)
    shared: list[int] = []
    base_cells = 0
    for number, patch in enumerate(patches):
        box = patch.box
        for k in range(ndim):
            lo, hi = box[k]
            boxes[number, k, 0] = lo
            boxes[number, k, 1] = hi
        level = patch.level
        levels[number] = level
        ranks = patch.ranks
        first_ranks[number] = ranks[0]
        if len(ranks) > 1:
            shared.append(number)
        if level == 0:
            cells = 1
            for k in range(ndim):
                cells *= box[k][1] - box[k][0]
            base_cells += cells
    whole = base_cells == int(np.prod(hierarchy.base_shape))
    meta = (patches, boxes, levels, first_ranks, shared, whole)
    hierarchy._patch_meta = meta
    return meta


def _empty_geometry(columns: int, samples: int) -> dict[str, np.ndarray]:
    """The geometry of a call that asks for neither halos nor restriction."""
    return {
        "same": np.empty((0, 4), dtype=np.int64),
        "interp_target": np.empty((0, 2), dtype=np.int64),
        "interp_slots": np.empty((0, columns), dtype=np.int64),
        "interp_weights": np.empty((0, columns)),
        "slots": np.empty((0, 3), dtype=np.int64),
        "restrict_target": np.empty((0, 3), dtype=np.int64),
        "restrict_samples": np.empty((0, samples), dtype=np.int64),
        "storage_shapes": np.ones((0, 3), dtype=np.int64),
    }


def _select_geometry(
    full: dict[str, np.ndarray],
    halos: bool,
    restriction: bool,
    columns: int,
    samples: int,
) -> dict[str, np.ndarray]:
    """The rows of ``full`` for the bits a caller asked for (others empty)."""
    result: dict[str, np.ndarray] = {}
    empty = _empty_geometry(columns, samples)
    for key in ("same", "interp_target", "interp_slots", "interp_weights", "slots"):
        result[key] = full[key] if halos else empty[key]
    for key in ("restrict_target", "restrict_samples"):
        result[key] = full[key] if restriction else empty[key]
    result["storage_shapes"] = full["storage_shapes"]
    return result


def sample_count(hierarchy: AMRHierarchy, nodal: Sequence[bool], level: int) -> int:
    """How many points of ``level`` a point below them is the mean of (`Restriction`)."""
    return prod(
        ratio
        for ratio, on_nodes in zip(hierarchy.level_ratio(level), nodal, strict=True)
        if not on_nodes
    )


def geometry(
    hierarchy: AMRHierarchy,
    centering: str,
    width: int,
    *,
    source_width: int = 0,
    halos: bool = False,
    restriction: bool = False,
    quadratic: bool = False,
    level: int | None = None,
) -> dict[str, np.ndarray]:
    """The rows of the ``mesh_schedules`` kernel for a field of ``centering`` and halo ``width``.

    See ``patchwork/kernels/mesh_schedules/mesh_schedules_pyccel.py`` for what they
    are. ``source_width`` is the halo of the field interpolated from. Returns the
    used rows of ``same``, ``interp_target``, ``interp_slots``, ``interp_weights``,
    ``slots``, ``restrict_target`` and ``restrict_samples``, and ``patches``: the
    patches as the kernel numbers them.
    """
    ndim = hierarchy.ndim
    nodal = staggering(centering, ndim)
    columns = (3 if quadratic else 2) ** ndim
    # the most fine points of a coarse one: a level with fewer leaves the last columns
    per_level = [
        sample_count(hierarchy, nodal, fine)
        for fine in range(1, max(hierarchy.max_level, 1) + 1)
    ]
    samples = max(per_level)
    if not halos and not restriction:
        return _empty_geometry(columns, samples)
    key = (
        centering,
        int(width),
        int(source_width),
        bool(quadratic),
        None if level is None else int(level),
        hierarchy.periodic,
        hierarchy.base_shape,
        hierarchy.refinement_ratio,
        ndim,
    )
    cache = getattr(hierarchy, "_geometries", None)
    if cache is None:
        cache = {}
        hierarchy._geometries = cache
    found = cache.get(key)
    if found is not None:
        return _select_geometry(found, halos, restriction, columns, samples)

    patches, boxes, levels, _, _, _ = _patch_meta(hierarchy)
    own = boxes[:, :, 1] - boxes[:, :, 0] + _padded(nodal, 0)
    store = own + np.where(np.arange(3) < ndim, 2 * width, 0)
    chosen = np.ones(len(patches), dtype=bool) if level is None else levels == level
    halo_points = int(np.sum((np.prod(store, axis=1) - np.prod(own, axis=1))[chosen]))
    nodal_axes = sum(nodal)
    # row l: the ratio of level l to the one below (level 0 has none), three axes
    ratios = np.ones((int(levels.max(initial=0)) + 1, 3), dtype=np.int64)
    for fine in range(1, ratios.shape[0]):
        ratios[fine, :ndim] = hierarchy.level_ratio(fine)
    under = (
        np.prod(boxes[:, :, 1] - boxes[:, :, 0], axis=1)
        // (np.prod(ratios, axis=1)[levels])
    )
    restricted = int(np.sum(under[levels > 0])) * 2 ** (nodal_axes + 1) + 1
    capacity = [halo_points, halo_points, halo_points * columns, restricted]
    arguments = (
        3,
        ndim,
        levels,
        boxes,
        ratios,
        _padded(hierarchy.base_shape, 1),
        _padded(tuple(int(p) for p in hierarchy.periodic), 0),
        _padded(tuple(int(n) for n in nodal), 0),
        int(width),
        int(source_width),
        int(quadratic),
        -1 if level is None else int(level),
    )
    kernel = _mesh_schedules.kernel
    while True:
        counts = np.zeros(4, dtype=np.int64)
        outputs = {
            "same": np.empty((max(capacity[0], 1), 4), dtype=np.int64),
            "interp_target": np.empty((max(capacity[1], 1), 2), dtype=np.int64),
            "interp_slots": np.empty((max(capacity[1], 1), columns), dtype=np.int64),
            "interp_weights": np.empty((max(capacity[1], 1), columns)),
            "slots": np.empty((max(capacity[2], 1), 3), dtype=np.int64),
            "restrict_target": np.empty((max(capacity[3], 1), 3), dtype=np.int64),
            "restrict_samples": np.empty(
                (max(capacity[3], 1), samples), dtype=np.int64
            ),
        }
        if min(per_level) < samples:
            # the columns that a level with fewer samples leaves
            outputs["restrict_samples"].fill(-1)
        kernel(*arguments, counts, *outputs.values())
        if all(int(c) <= max(k, 1) for c, k in zip(counts, capacity, strict=True)):
            break
        capacity = [int(c) for c in counts]  # too small an estimate: once more
    used = dict(
        zip(("same", "interp", "slots", "restrict"), counts.tolist(), strict=True)
    )
    result = {
        "same": outputs["same"][: used["same"]].copy(),
        "interp_target": outputs["interp_target"][: used["interp"]].copy(),
        "interp_slots": outputs["interp_slots"][: used["interp"]].copy(),
        "interp_weights": outputs["interp_weights"][: used["interp"]].copy(),
        "slots": outputs["slots"][: used["slots"]].copy(),
        "restrict_target": outputs["restrict_target"][: used["restrict"]].copy(),
        "restrict_samples": outputs["restrict_samples"][: used["restrict"]].copy(),
    }
    result["storage_shapes"] = store
    cache[key] = result
    return _select_geometry(result, halos, restriction, columns, samples)


class Placement:
    """Where the points of a field's patches are: the rank, and the index in its flat array.

    A point is a patch (numbered as `AMRHierarchy.patches`) and its index in the
    patch's storage box. A patch on one rank stores that box as it is. A patch
    split over several ranks has one block per rank (`mpiarray.Layout`): a point
    is read from the block that owns it, and written on the rank whose block,
    extended by the halo at the patch's walls, holds it (the halos between the
    blocks are `DistributedArray.update_halos`'s); a patch replicated on its ranks
    is read from its first and written on all. Collective over the hierarchy's
    communicator if a patch is on several ranks (one ``allgather`` of the blocks).
    """

    def __init__(self, hierarchy: AMRHierarchy, name: FieldLike) -> None:
        """Find the blocks of the field's patches."""
        spec = field_spec(hierarchy, name)
        _, boxes, _, first_ranks, shared, _ = _patch_meta(hierarchy)
        patches = hierarchy.patches
        self.rank = hierarchy.comm.Get_rank()
        self.halo = int(spec["halo"])
        ndim = hierarchy.ndim
        nodal = np.asarray(staggering(spec["centering"], ndim), dtype=np.int64)
        self.shapes = boxes[:, :ndim, 1] - boxes[:, :ndim, 0] + nodal
        self.offsets = flat_field(hierarchy, name).offsets
        self.first_rank = first_ranks
        self.shared = shared
        self.all_local = bool(np.all(self.offsets >= 0))
        # the blocks of the shared patches: (rank, replicated, index bounds), per patch
        self.blocks: dict[int, list[tuple[int, bool, int, np.ndarray]]] = {}
        if self.shared:
            mine = []
            for number in self.shared:
                patch = patches[number]
                if patch.is_local:
                    layout = point_layout(hierarchy, name, patch)
                    mine.append(
                        (
                            number,
                            self.rank,
                            not layout.distributed,
                            layout.rank,
                            tuple(layout.index_bounds),
                        )
                    )
            for found in hierarchy.comm.allgather(mine):
                for number, rank, replicated, order, bounds in found:
                    self.blocks.setdefault(number, []).append(
                        (rank, replicated, order, np.array(bounds, dtype=np.int64))
                    )

    def stored(self, patch: np.ndarray, index: np.ndarray) -> np.ndarray:
        """The indices in the storage boxes of own points, numbered among these in C order."""
        h = self.halo
        if not h or not patch.size:
            return index
        shapes = self.shapes
        found, stride, rest = np.zeros_like(index), 1, index
        for axis in range(shapes.shape[1] - 1, 0, -1):
            extent = shapes[patch, axis]
            above = rest // extent
            found += (rest - above * extent + h) * stride
            rest, stride = above, stride * (extent + 2 * h)
        return found + (rest + h) * stride

    def _flat(
        self, number: int, rank: int, point: np.ndarray, bounds: np.ndarray | None
    ) -> np.ndarray:
        """The flat indices on ``rank`` of global points of a shared patch (0 elsewhere)."""
        if rank != self.rank:
            return np.zeros(point.shape[1], dtype=np.int64)
        h = self.halo
        shape = self.shapes[number]
        start = np.zeros(len(shape), dtype=np.int64) if bounds is None else bounds[:, 0]
        extent = shape if bounds is None else bounds[:, 1] - bounds[:, 0]
        local = point - start[:, None] + h
        return self.offsets[number] + np.ravel_multi_index(
            tuple(local), tuple(extent + 2 * h)
        )

    def locate(
        self, patch: np.ndarray, index: np.ndarray, *, write: bool
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The ranks and flat indices of points ``(patch, index)``.

        Returns ``(row, rank, flat)``: for every place a point is read from (one)
        or written to (one, or every rank of a replicated patch), the number of
        the point in the input, the rank and the index in that rank's flat array
        (valid on this rank, 0 for the others); in the order of the points, so
        that reading gives one entry per point in the input's order.
        """
        patch = np.asarray(patch, dtype=np.int64)
        index = np.asarray(index, dtype=np.int64)
        if not patch.size:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, empty
        rows = np.arange(patch.size, dtype=np.int64)
        rank = self.first_rank[patch]
        offset = self.offsets[patch]
        if self.all_local:
            flat = offset + index
        else:
            flat = np.where(offset >= 0, offset + index, 0)
        if not self.shared:
            return rows, rank, flat
        shared = np.isin(patch, self.shared)
        alone = ~shared
        found = [(rows[alone], rank[alone], flat[alone])]
        h = self.halo
        # the points of the shared patches, sorted by patch
        together = np.flatnonzero(shared)
        together = together[np.argsort(patch[together], kind="stable")]
        numbers, first = np.unique(patch[together], return_index=True)
        for number, chosen in zip(
            numbers.tolist(), np.split(together, first[1:]), strict=False
        ):
            shape = self.shapes[number]
            point = np.stack(
                np.unravel_index(index[chosen], tuple(shape + 2 * h)), axis=0
            )
            point -= h  # global indices in the patch, the halo beyond its range
            blocks = self.blocks[number]
            if blocks[0][1]:  # replicated: read from the first rank, written on all
                ordered = sorted(blocks, key=lambda block: block[2])
                targets = ordered if write else ordered[:1]
                for block_rank, _, _, _ in targets:
                    found.append(
                        (
                            chosen,
                            np.full(chosen.size, block_rank),
                            self._flat(number, block_rank, point, None),
                        )
                    )
                continue
            for block_rank, _, _, bounds in blocks:
                inside = np.ones(chosen.size, dtype=bool)
                for axis, (start, end) in enumerate(bounds):
                    lower = start - h if write and start == 0 else start
                    upper = end + h if write and end == shape[axis] else end
                    inside &= (point[axis] >= lower) & (point[axis] < upper)
                if inside.any():
                    found.append(
                        (
                            chosen[inside],
                            np.full(int(inside.sum()), block_rank),
                            self._flat(number, block_rank, point[:, inside], bounds),
                        )
                    )
        row, rank, flat = (np.concatenate(parts) for parts in zip(*found, strict=True))
        order = np.argsort(row, kind="stable")  # in the order of the points
        return row[order], rank[order], flat[order]


def geometry_key(hierarchy: AMRHierarchy, name: FieldLike) -> tuple:
    """What the places of a field's points depend on: its centering, halo and split."""
    return _geometry_of(field_spec(hierarchy, name))


def component_rows(
    components: int, scaled: tuple[Any, ...], repeated: tuple[Any, ...] = ()
) -> tuple[Any, ...]:
    """Rows of points as rows of values: every row ``components`` times, one per component.

    The indices ``scaled`` become those of the values, the columns ``repeated`` are
    repeated. The components of a point stay next to each other.
    """
    if components == 1:
        return (*scaled, *repeated)
    each = np.arange(components)
    return (
        *((np.asarray(i)[:, None] * components + each).reshape(-1) for i in scaled),
        *(np.repeat(np.asarray(column), components) for column in repeated),
    )


def placement(hierarchy: AMRHierarchy, name: FieldLike) -> Placement:
    """The placement of field ``name``'s points, cached on the hierarchy per geometry.

    Fields with the same centering, halo and split share one `Placement`: their
    patches have the same local block shapes and flat-array offsets. Cleared with
    the other schedules when a patch is added.
    """
    key = geometry_key(hierarchy, name)
    cache = getattr(hierarchy, "_placements", None)
    if cache is None:
        cache = {}
        hierarchy._placements = cache
    found = cache.get(key)
    if found is None:
        found = Placement(hierarchy, name)
        cache[key] = found
    return found


def fast_capable(hierarchy: AMRHierarchy) -> bool:
    """Whether the whole-domain one-rank-per-patch fast schedule applies."""
    signature = (
        hierarchy.periodic,
        hierarchy.base_shape,
        hierarchy.refinement_ratio,
        len(hierarchy._patches),
    )
    cached = getattr(hierarchy, "_fast_capable_flag", None)
    if cached is not None and cached[0] == signature:
        return cached[1]
    result = True
    if (
        any(hierarchy.periodic)
        or hierarchy.cylindrical
        or hierarchy.mapped
        or hierarchy.graded
    ):
        result = False
    else:
        _, _, _, _, shared, whole = _patch_meta(hierarchy)
        result = not shared and whole
    hierarchy._fast_capable_flag = (signature, result)
    return result


def ratio_table(hierarchy: AMRHierarchy, top: int | None = None) -> np.ndarray:
    """The ratios of ``hierarchy`` as a ``(levels, 3)`` table, row 0 unused."""
    if top is None:
        top = hierarchy.max_level
    ndim = hierarchy.ndim
    ratios = np.ones((max(int(top), 0) + 1, 3), dtype=np.int64)
    for fine in range(1, ratios.shape[0]):
        ratios[fine, :ndim] = hierarchy.level_ratio(fine)
    return ratios


def fast_fingerprint(hierarchy: AMRHierarchy) -> tuple:
    """The hierarchy signature the fast schedule caches depend on."""
    return (
        hierarchy.periodic,
        hierarchy.base_shape,
        hierarchy.refinement_ratio,
        len(hierarchy._patches),
    )


def fast_geometry(
    hierarchy: AMRHierarchy,
    name: FieldLike,
    below: FieldLike | None = None,
) -> dict[str, np.ndarray]:
    """Halo and restriction rows with final ranks and flat indices, by C++ if available."""
    spec = field_spec(hierarchy, name)
    below = name if below is None else below
    source = field_spec(hierarchy, below)
    width = int(spec["halo"])
    source_width = int(source["halo"])
    key = (
        fast_fingerprint(hierarchy),
        spec["centering"],
        width,
        source["centering"],
        source_width,
        str(np.dtype(spec["dtype"])),
        xp.get_backend(),
    )
    cache = getattr(hierarchy, "_fast_geometries", None)
    if cache is None:
        cache = {}
        hierarchy._fast_geometries = cache
    found = cache.get(key)
    if found is not None:
        return found
    if _fast_schedules.kernel.selected() != "cpp":
        raise LookupError("the fast schedules kernel is unavailable")
    patches, boxes, levels_per_patch, first_ranks, _, _ = _patch_meta(hierarchy)
    ndim = hierarchy.ndim
    ratios = ratio_table(hierarchy, int(levels_per_patch.max(initial=0)))
    nodal_tuple = staggering(spec["centering"], ndim)
    source_nodal_tuple = (
        nodal_tuple if below == name else staggering(source["centering"], ndim)
    )
    if source_nodal_tuple != nodal_tuple:
        raise ValueError("fields of different centerings cannot share halo geometry")
    nodal_padded = _padded(nodal_tuple, 0)
    columns = 2**ndim
    samples = max(
        (
            sample_count(hierarchy, nodal_tuple, fine)
            for fine in range(1, ratios.shape[0])
        ),
        default=1,
    )
    field_flat = flat_field(hierarchy, name)
    offsets = field_flat.offsets
    source_offsets = flat_field(hierarchy, below).offsets
    boxes_flat = boxes.reshape(-1)
    base_shape = _padded(hierarchy.base_shape, 1)
    single = hierarchy.comm.Get_size() == 1
    sizes = _NO_SIZES.copy()
    _fast_schedule_sizes.kernel.resolve()(
        ndim,
        levels_per_patch,
        boxes_flat,
        ratios,
        nodal_padded,
        width,
        source_width,
        int(single),
        sizes,
    )
    halo_points = int(sizes[0])
    restricted = int(sizes[1])
    same_capacity = max(halo_points, 1)
    interp_capacity = max(halo_points // 4, 1)
    slot_capacity = max(interp_capacity, 1)
    restrict_capacity = max(restricted, 1)
    kernel = _fast_schedules.kernel.resolve()
    direct_restrict = (
        single
        and str(np.dtype(spec["dtype"])) == "float64"
        and xp.get_backend() == "numpy"
        and not xp.is_gpu(field_flat.data)
        and _fast_restrict.kernel.selected() == "cpp"
        and _fast_restrict_plan.kernel.selected() == "cpp"
    )
    same_width = 2 if single else 4
    target_width = 1 if single else 2
    slot_width = 1 if single else 3
    restrict_width = 2 if single else 3
    sample_width = 1 if single else 2
    global _SCHEDULE_POOL_INT, _SCHEDULE_POOL_FLOAT
    pool_int, pool_float = _SCHEDULE_POOL_INT, _SCHEDULE_POOL_FLOAT
    _SCHEDULE_POOL_INT = _SCHEDULE_POOL_FLOAT = None
    int_pos = 0
    float_pos = 0

    def take_int(n: int) -> np.ndarray:
        nonlocal int_pos
        if pool_int is not None and int_pos + n <= pool_int.size:
            result = pool_int[int_pos : int_pos + n]
            int_pos += n
            return result
        return np.empty(n, dtype=np.int64)

    def take_float(n: int) -> np.ndarray:
        nonlocal float_pos
        if pool_float is not None and float_pos + n <= pool_float.size:
            result = pool_float[float_pos : float_pos + n]
            float_pos += n
            return result
        return np.empty(n, dtype=np.float64)

    while True:
        counts = np.zeros(5, dtype=np.int64)
        same = take_int(same_capacity * same_width)
        interp_target = take_int(interp_capacity * target_width)
        interp_slots = take_int(interp_capacity * columns)
        interp_weights = take_float(interp_capacity * columns)
        slots = take_int(slot_capacity * slot_width)
        restrict_target = take_int(restrict_capacity * restrict_width)
        restrict_samples = take_int(restrict_capacity * samples * sample_width)
        kernel(
            ndim,
            levels_per_patch,
            boxes_flat,
            ratios,
            base_shape,
            nodal_padded,
            width,
            source_width,
            offsets,
            source_offsets,
            first_ranks,
            int(single),
            int(direct_restrict),
            same_capacity,
            interp_capacity,
            slot_capacity,
            restrict_capacity,
            columns,
            samples,
            counts,
            same,
            interp_target,
            interp_slots,
            interp_weights,
            slots,
            restrict_target,
            restrict_samples,
        )
        same_n, interp_n, slot_n, restrict_n = (int(c) for c in counts[:4])
        if (
            same_n <= same_capacity
            and interp_n <= interp_capacity
            and slot_n <= slot_capacity
            and restrict_n <= restrict_capacity
        ):
            break
        same_capacity = max(same_n, same_capacity)
        interp_capacity = max(interp_n, interp_capacity)
        slot_capacity = max(slot_n, slot_capacity)
        restrict_capacity = max(restrict_n, restrict_capacity)
    compact = bool(counts[4])
    result: dict[str, Any] = {
        "single": single,
        "compact": compact,
    }
    if compact:
        result["interp_slots"] = interp_slots[:interp_n]
        result["interp_weights"] = interp_weights[: interp_n * ndim].reshape(
            interp_n, ndim
        )
        result["interp_strides"] = sizes[3 : 3 + ndim].copy()
    else:
        result["interp_slots"] = interp_slots[: interp_n * columns].reshape(
            interp_n, columns
        )
        result["interp_weights"] = interp_weights[: interp_n * columns].reshape(
            interp_n, columns
        )
    if single:
        result["same_target"] = same[:same_n]
        result["same_source"] = same[same_capacity : same_capacity + same_n]
        result["interp_target"] = interp_target[:interp_n]
        result["slots"] = slots[:slot_n]
        result["restrict_target"] = restrict_target[: restrict_n * 2].reshape(
            restrict_n, 2
        )
        result["restrict_sample_flat"] = restrict_samples[
            : restrict_n * samples
        ].reshape(restrict_n, samples)
    else:
        result["same"] = same[: same_n * 4].reshape(same_n, 4)
        result["interp_target"] = interp_target[: interp_n * 2].reshape(interp_n, 2)
        result["slots"] = slots[: slot_n * 3].reshape(slot_n, 3)
        result["restrict_target"] = restrict_target[: restrict_n * 3].reshape(
            restrict_n, 3
        )
        result["restrict_sample_rank"] = restrict_samples[
            : restrict_n * samples * 2
        ].reshape(restrict_n, samples, 2)[:, :, 0]
        result["restrict_sample_flat"] = restrict_samples[
            : restrict_n * samples * 2
        ].reshape(restrict_n, samples, 2)[:, :, 1]
    if restrict_n:
        # levels of different ratios take fewer fine points than the widest: repeat
        # the first sample in the columns they leave, which weight zero cancels
        levels_here = result["restrict_target"][:, -1]
        flat_samples = result["restrict_sample_flat"]
        rank_samples = result.get("restrict_sample_rank")
        for level in np.unique(levels_here).tolist():
            used = sample_count(hierarchy, nodal_tuple, int(level))
            if used >= samples:
                continue
            rows = np.flatnonzero(levels_here == level)
            flat_samples[rows, used:] = flat_samples[rows, :1]
            if rank_samples is not None:
                rank_samples[rows, used:] = rank_samples[rows, :1]
    cache[key] = result
    return result


def field_key(hierarchy: AMRHierarchy, name: FieldLike) -> tuple:
    """What a field's schedules depend on, not its name or values."""
    spec = field_spec(hierarchy, name)
    return (
        *_geometry_of(spec),
        str(np.dtype(spec["dtype"])),
        spec.get("num_components"),
    )
