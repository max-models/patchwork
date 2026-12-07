"""The halo and restriction schedules from a compiled core (C++ or Rust), on patchwork's objects.

`schedule` calls ``pw_schedule`` of one of the two libraries (same C ABI, through
ctypes) with the hierarchy's boxes and returns the geometry as NumPy arrays.
`FastHaloExchange` and `FastRestriction` build patchwork's copies, buffers and
interpolations from it, so that ``exchange_halos`` and ``restrict`` run
unchanged on top. Serial prototype: one rank, bilinear interpolation, halo of
the field's width.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import mpiarray as mpa
import numpy as np

from patchwork.mesh.halos import Restriction, _Bilinear, apply_interpolations
from patchwork.mesh.hierarchy import staggering

HERE = Path(__file__).parent
LIBRARIES = {
    "cpp": HERE / "cpp" / "libschedule_cpp.so",
    "rust": HERE / "rust" / "target" / "release" / "libschedule_rust.so",
}
_loaded: dict[str, ctypes.CDLL] = {}

_I64 = ctypes.POINTER(ctypes.c_int64)


def library(name: str) -> ctypes.CDLL:
    """The compiled core ``name`` (``"cpp"`` or ``"rust"``), loaded once."""
    if name not in _loaded:
        lib = ctypes.CDLL(str(LIBRARIES[name]))
        lib.pw_schedule.restype = ctypes.c_void_p
        lib.pw_schedule.argtypes = [
            ctypes.c_int,
            ctypes.c_int64,
            _I64,
            _I64,
            ctypes.c_int64,
            _I64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.pw_sizes.argtypes = [ctypes.c_void_p, _I64]
        lib.pw_fill.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 8
        lib.pw_flat_sizes.argtypes = [ctypes.c_void_p, _I64]
        lib.pw_flat_fill.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 11
        lib.pw_free.argtypes = [ctypes.c_void_p]
        _loaded[name] = lib
    return _loaded[name]


def _ptr(array: np.ndarray) -> Any:
    return array.ctypes.data_as(ctypes.c_void_p)


def inputs(hierarchy: Any) -> tuple:
    """The hierarchy as arrays: levels, boxes (cells), base shape, periodic axes."""
    patches = hierarchy.patches
    level = np.array([p.level for p in patches], dtype=np.int64)
    boxes = np.array([p.box for p in patches], dtype=np.int64).reshape(
        len(patches), hierarchy.ndim, 2
    )
    base = np.array(hierarchy.base_shape, dtype=np.int64)
    periodic = np.array(hierarchy.periodic, dtype=np.uint8)
    return level, boxes, base, periodic


def schedule(
    hierarchy: Any,
    nodal: tuple[bool, ...],
    width: int,
    core: str,
    arrays: tuple | None = None,
    flat: bool = False,
) -> dict[str, np.ndarray]:
    """The schedules from compiled core ``core``, as arrays (see the library sources).

    With ``flat``, also as gather/scatter indices into one flat array per field
    and one of all coarse buffers (`FlatSchedule`).
    """
    lib = library(core)
    level, boxes, base, periodic = arrays if arrays is not None else inputs(hierarchy)
    d = hierarchy.ndim
    nod = np.array(nodal, dtype=np.uint8)
    handle = lib.pw_schedule(
        d,
        len(level),
        level.ctypes.data_as(_I64),
        boxes.ctypes.data_as(_I64),
        hierarchy.refinement_ratio,
        base.ctypes.data_as(_I64),
        periodic.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        nod.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        width,
        int(flat),
    )
    try:
        sizes = np.zeros(4, dtype=np.int64)
        lib.pw_sizes(handle, sizes.ctypes.data_as(_I64))
        n_same, n_coarse, n_points, n_restrict = (int(s) for s in sizes)
        corners = 2**d
        out = {
            "same": np.empty((n_same, 2 + 4 * d), dtype=np.int64),
            "buffers": np.empty((len(level), 1 + 2 * d), dtype=np.int64),
            "coarse": np.empty((n_coarse, 2 + 4 * d), dtype=np.int64),
            "offsets": np.empty(len(level) + 1, dtype=np.int64),
            "storage": np.empty((n_points, d), dtype=np.int64),
            "flat": np.empty((n_points, corners), dtype=np.int64),
            "weights": np.empty((n_points, corners), dtype=np.float64),
            "restrict": np.empty((n_restrict, 3 + 5 * d), dtype=np.int64),
        }
        lib.pw_fill(handle, *(_ptr(out[key]) for key in out))
        if flat:
            fsizes = np.zeros(8, dtype=np.int64)
            lib.pw_flat_sizes(handle, fsizes.ctypes.data_as(_I64))
            (
                storage_n,
                buffer_n,
                n_same,
                n_coarse,
                n_interp,
                n_restrict,
                samples,
                levels,
            ) = (int(v) for v in fsizes)
            del storage_n, buffer_n
            flat_out = {
                "storage_offset": np.empty(len(level) + 1, dtype=np.int64),
                "buffer_offset": np.empty(len(level) + 1, dtype=np.int64),
                "same_src": np.empty(n_same, dtype=np.int64),
                "same_tgt": np.empty(n_same, dtype=np.int64),
                "coarse_src": np.empty(n_coarse, dtype=np.int64),
                "coarse_tgt": np.empty(n_coarse, dtype=np.int64),
                "interp_tgt": np.empty(n_interp, dtype=np.int64),
                "interp_src": np.empty((n_interp, corners), dtype=np.int64),
                "restrict_levels": np.empty(levels + 1, dtype=np.int64),
                "restrict_coarse": np.empty(n_restrict, dtype=np.int64),
                "restrict_fine": np.empty((n_restrict, samples), dtype=np.int64),
            }
            lib.pw_flat_fill(handle, *(_ptr(flat_out[key]) for key in flat_out))
            out.update(flat_out)
    finally:
        lib.pw_free(handle)
    return out


def _boxes(rows: np.ndarray, d: int) -> list[tuple]:
    """Rows of ``lo0, hi0, lo1, hi1, ...`` as patchwork boxes."""
    return [
        tuple(zip(r[0::2], r[1::2], strict=True))
        for r in rows.reshape(-1, 2 * d).tolist()
    ]


class FastHaloExchange:
    """`patchwork.mesh.halos.HaloExchange` (bilinear, all levels) from a compiled core."""

    core = "cpp"

    def __init__(self, hierarchy: Any, name: str) -> None:
        """Build the schedule of field ``name`` (all levels, bilinear)."""
        spec = hierarchy._field_specs[name]
        d = hierarchy.ndim
        self._hierarchy = hierarchy
        self._name = name
        self._width = int(spec["halo"])
        nodal = staggering(spec["centering"], d)
        geometry = schedule(hierarchy, nodal, self._width, self.core)
        patches = hierarchy.patches
        fields = [p.field(name) for p in patches]
        same = geometry["same"]
        sources = _boxes(same[:, 2 : 2 + 2 * d], d)
        targets = _boxes(same[:, 2 + 2 * d :], d)
        copies = [
            (fields[s], source, fields[t], target)
            for t, s, source, target in zip(
                same[:, 0].tolist(), same[:, 1].tolist(), sources, targets, strict=True
            )
        ]
        buffers: dict[int, Any] = {}
        for p in np.flatnonzero(geometry["buffers"][:, 0]).tolist():
            row = geometry["buffers"][p, 1:]
            shape = tuple((row[1::2] - row[0::2]).tolist())
            buffers[p] = mpa.zeros(
                shape, dtype=spec["dtype"], split=None, comm=patches[p].comm
            )
        coarse = geometry["coarse"]
        sources = _boxes(coarse[:, 2 : 2 + 2 * d], d)
        targets = _boxes(coarse[:, 2 + 2 * d :], d)
        copies += [
            (fields[c], source, buffers[p], target)
            for p, c, source, target in zip(
                coarse[:, 0].tolist(),
                coarse[:, 1].tolist(),
                sources,
                targets,
                strict=True,
            )
        ]
        self._interpolations = []
        offsets = geometry["offsets"]
        storage, flat, weights = (
            geometry["storage"],
            geometry["flat"],
            geometry["weights"],
        )
        for p in np.flatnonzero(offsets[1:] > offsets[:-1]).tolist():
            a, b = offsets[p], offsets[p + 1]
            index = tuple(storage[a:b, k] for k in range(d))
            self._interpolations.append(
                _Bilinear(fields[p], index, buffers[p], flat[a:b], weights[a:b])
            )
        self._plan = mpa.CopyPlan(copies, comm=hierarchy.comm)

    def execute(self) -> None:
        """Fill the halos, as `HaloExchange.execute`."""
        self._plan.execute()
        apply_interpolations(self._interpolations)
        if self._width:
            for patch in self._hierarchy.local_patches:
                patch.field(self._name).update_halos()


class FastRestriction(Restriction):
    """`patchwork.mesh.halos.Restriction` from a compiled core; `execute` is inherited."""

    core = "cpp"

    def __init__(self, hierarchy: Any, name: str) -> None:
        """Build the restriction of field ``name``, finest level first."""
        import cunumpy as xp

        spec = hierarchy._field_specs[name]
        d = hierarchy.ndim
        nodal = staggering(spec["centering"], d)
        self._name = name
        self._nodal = nodal
        self._ratio = hierarchy.refinement_ratio
        self._hierarchy = hierarchy
        self._copies = xp.memory.DeviceCopies()
        geometry = schedule(hierarchy, nodal, int(spec["halo"]), self.core)
        rows = geometry["restrict"]
        patches = hierarchy.patches
        levels = np.array(
            [patches[f].level for f in rows[:, 0].tolist()], dtype=np.int64
        )
        sources = _boxes(rows[:, 2 : 2 + 2 * d], d)
        shapes = [tuple(r) for r in rows[:, 2 + 2 * d : 2 + 3 * d].tolist()]
        targets = _boxes(rows[:, 2 + 3 * d : 2 + 5 * d], d)
        self._steps = []
        for level in range(hierarchy.max_level, 0, -1):
            copies, writes = [], []
            for i in np.flatnonzero(levels == level).tolist():
                fine, coarse = patches[rows[i, 0]], patches[rows[i, 1]]
                buffer = mpa.zeros(
                    shapes[i], dtype=spec["dtype"], split=None, comm=coarse.comm
                )
                copies.append(
                    (
                        fine.field(name),
                        sources[i],
                        buffer,
                        tuple((0, n) for n in shapes[i]),
                    )
                )
                writes.append(
                    (coarse.field(name), targets[i], buffer, (level, int(rows[i, -1])))
                )
            self._steps.append(
                (level, mpa.CopyPlan(copies, comm=hierarchy.comm), writes)
            )


class FlatSchedule:
    """Halo exchange and restriction of one field kept as one flat array (all patches).

    The data-oriented end state: the patch storages (halos included) one after
    the other in ``data``, the coarse buffers in ``buffer``; `exchange` and
    `restrict` are a few gathers and scatters over all patches at once, with no
    Python per patch or per copy.
    """

    def __init__(self, hierarchy: Any, name: str, core_name: str) -> None:
        """The flat schedule of field ``name`` from core ``core_name``, and zeroed arrays."""
        spec = hierarchy._field_specs[name]
        d = hierarchy.ndim
        nodal = staggering(spec["centering"], d)
        g = schedule(hierarchy, nodal, int(spec["halo"]), core_name, flat=True)
        self.g = g
        self.data = np.zeros(int(g["storage_offset"][-1]), dtype=spec["dtype"])
        self.buffer = np.zeros(int(g["buffer_offset"][-1]), dtype=spec["dtype"])
        self.levels = [
            (int(a), int(b))
            for a, b in zip(
                g["restrict_levels"][:-1], g["restrict_levels"][1:], strict=True
            )
        ]

    def views(self, hierarchy: Any, name: str) -> list[np.ndarray]:
        """Each patch's storage, a view into ``data``."""
        offsets = self.g["storage_offset"]
        return [
            self.data[offsets[i] : offsets[i + 1]].reshape(
                p.field(name).local_with_halos.shape
            )
            for i, p in enumerate(hierarchy.patches)
        ]

    def restrict(self) -> None:
        """Finest level first: the mean of the fine points (the coinciding node)."""
        g, data = self.g, self.data
        for a, b in self.levels:
            data[g["restrict_coarse"][a:b]] = data[g["restrict_fine"][a:b]].mean(axis=1)

    def exchange(self) -> None:
        """Copies within the levels and into the buffers, then the interpolations."""
        g, data, buffer = self.g, self.data, self.buffer
        data[g["same_tgt"]] = data[g["same_src"]]
        buffer[g["coarse_tgt"]] = data[g["coarse_src"]]
        data[g["interp_tgt"]] = (buffer[g["interp_src"]] * g["weights"]).sum(axis=1)
