"""Fresh-process timing of the B4 first halo/restriction call and its schedule build.

Run serially or under ``mpirun``; rank 0 prints one JSON line. The hierarchy and
its patches are built first, then ``allocate_field`` builds the default exchange
and restriction schedules, then the first ``exchange_halos`` and ``restrict``
are timed. This is the measurement of the scorecard's first-call rows.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.mesh.hierarchy import AMRHierarchy as _Hierarchy


def boxes(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--tile", type=int, default=4)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    mesh = AMRHierarchy(
        base_shape=(args.n,) * args.ndim,
        bounds=((0.0, 1.0),) * args.ndim,
        base_boxes=boxes(0, args.n, 64, args.ndim),
        placement="balanced",
        comm=comm,
    )
    for box in boxes(args.n // 2, 3 * args.n // 2, args.tile, args.ndim):
        mesh.add_patch(level=1, box=box)
    schedule_build = [0.0, 0]
    original = _Hierarchy._schedule
    original_shared = _Hierarchy._shared_schedule

    def timed_schedule(self, kind, name, build):
        start = time.perf_counter()
        found = original(self, kind, name, build)
        schedule_build[0] += time.perf_counter() - start
        schedule_build[1] += 1
        return found

    def timed_shared(self, kind, key, build):
        start = time.perf_counter()
        found = original_shared(self, kind, key, build)
        schedule_build[0] += time.perf_counter() - start
        schedule_build[1] += 1
        return found

    _Hierarchy._schedule = timed_schedule  # type: ignore[method-assign]
    _Hierarchy._shared_schedule = timed_shared  # type: ignore[method-assign]
    start = time.perf_counter()
    mesh.allocate_field("u", halo=1)
    allocate = time.perf_counter() - start
    # as the benchmark does: the own points of every local patch get a value
    for patch in mesh.local_patches:
        patch.field("u").local[...] = patch.level + 1.0
    work = sum(int(np.prod(patch.shape)) for patch in mesh.patches)
    comm.Barrier()
    start = time.perf_counter()
    mesh.exchange_halos("u")
    fill = time.perf_counter() - start
    start = time.perf_counter()
    mesh.restrict("u")
    restrict = time.perf_counter() - start
    comm.Barrier()
    _Hierarchy._schedule = original  # type: ignore[method-assign]
    _Hierarchy._shared_schedule = original_shared  # type: ignore[method-assign]
    if comm.Get_rank() == 0:
        print(
            json.dumps(
                {
                    "ndim": args.ndim,
                    "n": args.n,
                    "tile": args.tile,
                    "ranks": comm.Get_size(),
                    "patches": len(mesh.patches),
                    "cells": work,
                    "allocate_s": allocate,
                    "schedule_build_s": schedule_build[0],
                    "schedules": schedule_build[1],
                    "first_fill_s": fill,
                    "first_restrict_s": restrict,
                    "first_call_s": fill + restrict,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
