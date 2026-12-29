"""Layout signatures and cache checks for reusable solver setup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from patchwork.spaces.moves import NodeChange, PatchMove


@dataclass
class LevelChange:
    """How the unknowns and rows of a system follow from those of the one it replaces.

    Attributes:
        unknowns: For every old unknown its new number, -1 if it is gone.
        source: For every new unknown its old number, -1 if it is new.
        rows: Whether each row of the new matrix is new or changed.
    """

    unknowns: np.ndarray
    source: np.ndarray
    rows: np.ndarray


@dataclass
class SystemChange(LevelChange):
    """The change of a reduced system after some patches moved.

    A backend that takes it (``setup_moved``) may keep what the unchanged rows
    of the old system's solver gave.

    Attributes:
        nodes: The change of the nodes.
    """

    nodes: NodeChange


@dataclass
class CellSystemChange(LevelChange):
    """The change of a `CellSystem` after some patches moved, as `SystemChange`.

    Attributes:
        move: The patches that came and went.
    """

    move: PatchMove


def _array_signature(value: Any) -> tuple | None:
    """A hashable signature of an array's shape, dtype and values."""
    if value is None:
        return None
    array = np.asarray(value)
    return (tuple(int(n) for n in array.shape), array.dtype.str, array.tobytes())


def _value_signature(value: Any) -> Any:
    """A hashable signature of a map's configuration, including nested state."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, complex):
        return ("complex", value.real, value.imag)
    if isinstance(value, np.generic):
        return _value_signature(value.item())
    if isinstance(value, np.ndarray):
        return _array_signature(value)
    if isinstance(value, (list, tuple)):
        return tuple(_value_signature(item) for item in value)
    if isinstance(value, dict):
        return tuple(
            sorted((str(key), _value_signature(item)) for key, item in value.items())
        )
    if callable(value):
        return ("callable", type(value).__module__, type(value).__qualname__, id(value))
    if hasattr(value, "__dict__"):
        return (
            type(value).__module__,
            type(value).__qualname__,
            tuple(
                sorted(
                    (key, _value_signature(item)) for key, item in vars(value).items()
                )
            ),
        )
    return (type(value).__module__, type(value).__qualname__, repr(value))


def hierarchy_layout(hierarchy: Any) -> tuple:
    """A signature of everything a solver's numbering and sparsity depend on.

    Bounds, periodic axes, refinement ratio, geometry, graded axes, map (type,
    identity and parameters) and the ordered patches with their levels, boxes
    and ranks. A solver keeps the signature it was built with; any change of
    the hierarchy invalidates its cached numbering and sparsity.
    """
    axis_nodes = getattr(hierarchy, "axis_nodes", None)
    nodes = (
        tuple(_array_signature(nodes) for nodes in axis_nodes)
        if axis_nodes is not None
        else None
    )
    mapping = getattr(hierarchy, "map", None)
    mapped = bool(getattr(hierarchy, "mapped", False))
    # Private attributes are caches (lookup grids, search trees, device copies),
    # not configuration: only the public attributes define the layout.
    public = (
        {key: value for key, value in vars(mapping).items() if not key.startswith("_")}
        if hasattr(mapping, "__dict__")
        else None
    )
    map_signature = (
        (
            type(mapping).__module__,
            type(mapping).__qualname__,
            id(mapping),
            _value_signature(public),
        )
        if mapped and mapping is not None
        else None
    )
    # a patch's box and ranks are tuples of integers already
    patches = tuple(
        [(patch.level, patch.box, patch.ranks) for patch in hierarchy.patches]
    )
    return (
        tuple(int(n) for n in hierarchy.base_shape),
        hierarchy.refinement_ratio,
        tuple((float(lo), float(hi)) for lo, hi in hierarchy.bounds),
        tuple(bool(flag) for flag in hierarchy.periodic),
        str(getattr(hierarchy, "geometry", "cartesian")),
        bool(getattr(hierarchy, "graded", False)),
        nodes,
        mapped,
        map_signature,
        patches,
    )


def copy_cycle(cycle: Any) -> None:
    """Give a V-cycle its own level list, compiled arguments and device cache."""
    from copy import copy  # noqa: PLC0415

    from patchwork.solvers.backends import DeviceOperators  # noqa: PLC0415

    levels = getattr(cycle, "levels", None)
    if levels is not None:
        cycle.levels = [copy(level) for level in levels]
    compiled = getattr(cycle, "_compiled", None)
    if isinstance(compiled, dict):
        cycle._compiled = dict(compiled)
    if hasattr(cycle, "_device"):
        cycle._device = DeviceOperators()
    if hasattr(cycle, "_device_cycle"):
        cycle._device_cycle = (
            None  # its work vectors and coarsest solve are the owner's
        )


def copy_solver(solver: Any) -> Any:
    """A copy of a backend solver with its own mutable containers.

    The arrays and matrices of a solver are read-only for a same-layout
    rebuild, but its V-cycle, level list and compiled/device caches are
    replaced on a later update: each rebuilt solver gets its own.
    """
    from copy import copy  # noqa: PLC0415

    copied = getattr(solver, "copied", None)
    if callable(copied):
        return copied()
    new = copy(solver)
    if hasattr(new, "vcycle"):
        new.vcycle = copy(new.vcycle)
        copy_cycle(new.vcycle)
    else:
        copy_cycle(new)
    if hasattr(new, "history"):
        new.history = new.history.copied()
    return new


def require_layout(hierarchy: Any, expected: tuple, what: str) -> None:
    """Raise if ``hierarchy`` no longer has the layout a solver was built with."""
    if hierarchy_layout(hierarchy) != expected:
        raise ValueError(
            f"the hierarchy changed since this {what} was built (patches, levels, "
            "bounds, periodic axes, metric or map): build a new solver on the "
            "new hierarchy"
        )


def coefficient_shape_key(coefficient: Any, edge_coefficient: Any = None) -> tuple:
    """The shapes of the coefficient arguments, to invalidate a backend on a change."""
    shapes = []
    for value in (coefficient, edge_coefficient):
        if value is None:
            shapes.append(None)
        else:
            array = np.asarray(value)
            shapes.append(tuple(int(n) for n in array.shape))
    return tuple(shapes)


def require_scalars(kept: dict[str, Any], options: dict[str, Any]) -> None:
    """Raise if an array among the ``kept`` arguments is not given again in ``options``.

    An array has one value per cell, edge or node of the layout it was made for; on
    another layout of the same size it would be applied to the wrong places.
    """
    for name, value in kept.items():
        if name not in options and value is not None and np.ndim(value) > 0:
            raise ValueError(
                f"the {name} array belongs to the old layout: pass {name} again "
                "to rebuild on a changed layout"
            )
