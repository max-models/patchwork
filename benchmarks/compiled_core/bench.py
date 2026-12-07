"""Time the halo and restriction schedules of B4: patchwork's Python against the C++ and Rust cores.

The B4 meshes of ``benchmarks/amrex/bench_mesh.py`` (a base of boxes of 64, a fine
level over the middle half in tiles), a cell field with a halo of one. Per case,
the median of ``--repeats`` builds of:

- ``python``: patchwork's `HaloExchange` + `Restriction` (the halo records
  cleared before each, so nothing is reused);
- ``<core> geometry``: the compiled call alone, its arrays out;
- ``<core> build``: `FastHaloExchange` + `FastRestriction`, the geometry plus
  patchwork's copies, buffers and `mpiarray.CopyPlan` made from it;
- ``<core> flat build``: `FlatSchedule`, the geometry as gather/scatter indices
  into one flat array per field, with its fill and restrict;

and the fill and restrict of the schedules they give. Prints one JSON line per case.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "amrex"))

import bench_mesh  # noqa: E402
import core  # noqa: E402

from patchwork import AMRHierarchy  # noqa: E402
from patchwork.mesh import halos  # noqa: E402
from patchwork.mesh.hierarchy import staggering  # noqa: E402


def b4(ndim: int, n: int, tile: int) -> AMRHierarchy:
    """B4's mesh: a base of boxes of 64, a fine level over the middle half in tiles."""
    mesh = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=bench_mesh.boxes(0, n, 64, ndim),
    )
    for box in bench_mesh.boxes(n // 2, 3 * n // 2, tile, ndim):
        mesh.add_patch(level=1, box=box)
    mesh.allocate_field("u", halo=1)
    for patch in mesh.patches:
        patch.field("u").local[...] = patch.level + 1.0
    return mesh


def median(values: list[float]) -> float:
    """The median of ``values``."""
    return statistics.median(values)


def timed(function, repeats: int) -> tuple[float, object]:
    """The median time of ``repeats`` calls of ``function``, and its last result."""
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - start)
    return median(times), result


def execute_times(schedules: tuple, repeats: int) -> tuple[float, float]:
    """Median times of a halo fill and a restriction with ``schedules``."""
    halo, restriction = schedules
    fill, restrict = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        halo.execute()
        middle = time.perf_counter()
        restriction.execute()
        fill.append(middle - start)
        restrict.append(time.perf_counter() - middle)
    return median(fill), median(restrict)


def case(ndim: int, n: int, tile: int, repeats: int) -> dict:
    """All timings of one B4 case."""
    mesh = b4(ndim, n, tile)
    result = {
        "ndim": ndim,
        "n": n,
        "tile": tile,
        "fine_patches": len(mesh.patches_at_level(1)),
    }

    def python_build():
        mesh._halo_records.clear()
        return halos.HaloExchange(mesh, "u"), halos.Restriction(mesh, "u")

    python_repeats = repeats if result["fine_patches"] <= 1024 else max(1, repeats // 3)
    result["python_build_s"], schedules = timed(python_build, python_repeats)
    result["python_fill_s"], result["python_restrict_s"] = execute_times(schedules, 20)
    nodal = staggering("cell", ndim)
    arrays = core.inputs(mesh)
    for name in ("cpp", "rust"):
        core.schedule(mesh, nodal, 1, name, arrays)  # load the library
        result[f"{name}_geometry_s"], _ = timed(
            lambda name=name: core.schedule(mesh, nodal, 1, name, arrays), repeats
        )
        result[f"{name}_inputs_s"], _ = timed(lambda: core.inputs(mesh), repeats)
        core.FastHaloExchange.core = core.FastRestriction.core = name

        def fast_build():
            return core.FastHaloExchange(mesh, "u"), core.FastRestriction(mesh, "u")

        result[f"{name}_build_s"], schedules = timed(fast_build, repeats)
        result[f"{name}_fill_s"], result[f"{name}_restrict_s"] = execute_times(
            schedules, 20
        )
        result[f"{name}_flat_build_s"], flat = timed(
            lambda name=name: core.FlatSchedule(mesh, "u", name), repeats
        )
        fill, restrict = [], []
        for _ in range(50):
            start = time.perf_counter()
            flat.exchange()
            middle = time.perf_counter()
            flat.restrict()
            fill.append(middle - start)
            restrict.append(time.perf_counter() - middle)
        result[f"{name}_flat_fill_s"] = median(fill)
        result[f"{name}_flat_restrict_s"] = median(restrict)
    return result


def main() -> None:
    """Run the B4 cases and print one JSON line each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--large", action="store_true", help="add 4096-patch cases")
    args = parser.parse_args()
    cases = [(2, 128, t) for t in (32, 16, 8, 4)] + [(3, 32, t) for t in (16, 8, 4)]
    if args.large:
        cases += [(2, 256, 4), (3, 64, 4)]
    for ndim, n, tile in cases:
        print(json.dumps(case(ndim, n, tile, args.repeats)), flush=True)


if __name__ == "__main__":
    main()
