"""Reference signature of ``fast_schedules``; the compiled C++ path is used when available.

See ``fast_schedules_cpp.cpp`` for the algorithm. This Python module documents the
arguments for the C signature; `patchwork.mesh.schedules.fast_geometry` falls back
to the general geometry and schedule builder when the C++ kernel is unavailable.
"""


def fast_schedules(
    ndim: int,
    levels: "int[:]",
    boxes: "int[:]",
    ratios: "int[:,:]",
    base_shape: "int[:]",
    nodal: "int[:]",
    width: int,
    source_width: int,
    offsets: "int[:]",
    source_offsets: "int[:]",
    ranks: "int[:]",
    single_rank: int,
    skip_restrict: int,
    same_capacity: int,
    interp_capacity: int,
    slot_capacity: int,
    restrict_capacity: int,
    columns: int,
    samples: int,
    counts: "int[:]",
    same: "int[:]",
    interp_target: "int[:]",
    interp_slots: "int[:]",
    interp_weights: "float[:]",
    slots: "int[:]",
    restrict_target: "int[:]",
    restrict_samples: "int[:]",
) -> None:
    """Fill ``counts`` and the schedule rows (C++ only; the Python fallback is elsewhere)."""
    raise NotImplementedError("the compiled fast_schedules kernel is unavailable")
