"""The tag of patchwork's own profiling regions, which are off unless enabled, and their work.

Every region is named ``"patchwork.<operation>"`` and tagged with
`PROFILE_TAGS`. The package registers the tag as opt-in with
scope-profiler, so an application that profiles itself records these regions
only when it asks for them (``enable_tags=["patchwork"]``; see the README).

The mesh operations also report their work (scope-profiler's ``work=``): the
cells of this rank for halos, restriction and regridding, the markers given to
this rank for migration, deposit, interpolation and locating. Profiles then
give a time per cell or per marker, which compares runs of different sizes,
rank counts and patch layouts. The counts are taken only for recorded calls.
"""

from __future__ import annotations

import math
from typing import Any

#: The scope-profiler tags of every patchwork region.
PROFILE_TAGS = ("patchwork",)


def rank_cells(mesh: Any, *args: Any, level: int | None = None, **kwargs: Any) -> float:
    """The work of a mesh operation: the cells of this rank, of one level or of all.

    The arguments are those of the profiled method (``self`` first); a patch
    held by several ranks counts for each its share.
    """
    if level is None:
        return mesh._cells_on_rank[mesh.comm.Get_rank()]
    return sum(
        math.prod(patch.shape) / len(patch.ranks)
        for patch in mesh.patches
        if patch.level == level and patch.is_local
    )


def markers(owner: Any, *arguments: Any, **kwargs: Any) -> int:
    """The work of a marker operation: how many markers this rank passed in.

    The first positional argument after ``self`` holds the markers' first
    coordinate (or the markers' rows): its length is the count.
    """
    if not arguments:
        return 0
    first = arguments[0]
    shape = getattr(first, "shape", None)
    if shape is not None:
        return int(shape[0]) if shape else 1
    return len(first)
