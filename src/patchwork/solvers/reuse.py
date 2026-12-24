"""Layout signatures and cache checks for reusable solver setup."""

from __future__ import annotations

from typing import Any

import numpy as np


def _array_signature(value: Any) -> tuple | None:
    """A hashable signature of an array's shape, dtype and values."""
    if value is None:
        return None
    array = np.asarray(value)
    return (tuple(int(n) for n in array.shape), array.dtype.str, array.tobytes())


def hierarchy_layout(hierarchy: Any) -> tuple:
    """A signature of everything a solver's numbering and sparsity depend on.

    Bounds, periodic axes, refinement ratio, geometry, graded axes, map and the
    ordered patches with their levels, boxes and ranks. A solver keeps the
    signature it was built with; any change of the hierarchy invalidates its
    cached numbering and sparsity.
    """
    axis_nodes = getattr(hierarchy, "axis_nodes", None)
    nodes = (
        tuple(_array_signature(nodes) for nodes in axis_nodes)
        if axis_nodes is not None
        else None
    )
    mapping = getattr(hierarchy, "map", None)
    mapped = bool(getattr(hierarchy, "mapped", False))
    map_signature = (
        (type(mapping).__name__, id(mapping))
        if mapped and mapping is not None
        else None
    )
    patches = tuple(
        (
            int(patch.level),
            tuple((int(lo), int(hi)) for lo, hi in patch.box),
            tuple(int(rank) for rank in patch.ranks),
        )
        for patch in hierarchy.patches
    )
    return (
        tuple(int(n) for n in hierarchy.base_shape),
        int(hierarchy.refinement_ratio),
        tuple((float(lo), float(hi)) for lo, hi in hierarchy.bounds),
        tuple(bool(flag) for flag in hierarchy.periodic),
        str(getattr(hierarchy, "geometry", "cartesian")),
        bool(getattr(hierarchy, "graded", False)),
        nodes,
        mapped,
        map_signature,
        patches,
    )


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
