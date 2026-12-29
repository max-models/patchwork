"""Profiling options shared by the drivers of the AMReX benchmarks.

``--profile-out prof.h5`` profiles a driver with patchwork's regions on, its timed parts as
regions of their own (``b4.fill``, ``b2.solve``, ...: the names the AMReX drivers use), and
writes the driver's JSON line also into ``run_metadata.json`` beside the profile, where
``scope-profiler jobs`` packages it with the run. ``--weak`` grows the case with the ranks
(weak scaling): the cells per axis by ``P^(1/d)``, the markers by ``P``. ``--box`` is the largest
patch of the levels, AMReX's ``max_grid_size``: a rank without a patch has nothing to do, so a case
needs more patches than ranks. The JSON line also names the scaling and the threads of a rank, for
``benchmarks/scaling/report.py``. The profiling cases in
``profiling/`` of the repository run the drivers so.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import resource
from contextlib import nullcontext
from pathlib import Path

import scope_profiler as sp


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The options ``--profile-out``, ``--weak`` and ``--box``."""
    parser.add_argument(
        "--profile-out",
        default=None,
        help="profile into this file, with patchwork's regions on",
    )
    parser.add_argument(
        "--weak",
        action="store_true",
        help="weak scaling: grow the cells per axis by ranks**(1/ndim), the markers by ranks",
    )
    parser.add_argument(
        "--box",
        type=int,
        default=64,
        help="largest patch, cells per axis (bench_mesh: base)",
    )


def boxes(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    """The box ``[lo, hi)^ndim`` cut into boxes of at most ``size`` per axis."""
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def nested(n: int, nlevels: int, size: int, ndim: int) -> dict[int, list[tuple]]:
    """The boxes of each level: ``n`` base cells, then the middle half of the level below."""
    lo, hi = 0, n
    levels = {0: boxes(lo, hi, size, ndim)}
    for level in range(1, nlevels):
        quarter = (hi - lo) // 4
        lo, hi = 2 * (lo + quarter), 2 * (hi - quarter)
        levels[level] = boxes(lo, hi, size, ndim)
    return levels


def placement(name: str, levels: dict[int, list[tuple]], ranks: int):
    """The placement of a hierarchy: ``name``, or for a curve the ranks of all ``levels`` along it.

    ``add_patch`` puts a patch where ``"balanced"`` would, whatever the curve; AMReX places
    every level along a space-filling curve.
    """
    if name not in ("morton", "hilbert"):
        return name
    from patchwork import (
        curve_ranks,
    )  # not for the AMReX runs, which only read the options

    found = curve_ranks(levels, ranks, curve=name)
    rank_of = {
        (level, box): (rank,)
        for level in levels
        for box, rank in zip(levels[level], found[level], strict=True)
    }
    return lambda level, box: rank_of[(level, tuple(tuple(side) for side in box))]


def peak_mb() -> float:
    """Peak resident memory of the process (Linux: kB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def session(args: argparse.Namespace):
    """The profiling session of ``--profile-out``, or nothing."""
    if not args.profile_out:
        return nullcontext()
    return sp.session(
        file_path=args.profile_out, enable_tags=["patchwork"], verbose=False
    )


def weak(n: int, ndim: int, multiple: int, ranks: int) -> int:
    """The cells per axis of a weak-scaling run: ``n`` grown by ``ranks**(1/ndim)``.

    Rounded to a multiple of ``multiple`` (the box or tile size), at least one.
    """
    grown = n * ranks ** (1.0 / ndim)
    return max(multiple, multiple * round(grown / multiple))


def cells(mesh) -> float:
    """The cells of this rank: its share of every patch it holds."""
    total = 0.0
    for patch in mesh.local_patches:
        size = 1
        for extent in patch.shape:
            size *= extent
        total += size / len(patch.ranks)
    return total


def region(name: str, work: float | None = None, unit: str | None = None):
    """A timed part of a driver as a region, with its work (cells, markers) per call."""
    return sp.region(name, work=work, work_unit=unit)


def launch(weak: bool) -> dict:
    """What a JSON line says about its launch: the scaling and the threads of a rank."""
    threads = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    return {
        "scaling": "weak" if weak else "strong",
        "threads": int(threads) if threads.isdigit() else 1,
    }


def report(args: argparse.Namespace, result: dict, rank: int) -> None:
    """Print the JSON line on rank 0, and write it beside the profile."""
    if rank:
        return
    line = json.dumps({"code": "patchwork", **result, **launch(args.weak)})
    print(line)
    if args.profile_out:
        Path(args.profile_out).with_name("run_metadata.json").write_text(line + "\n")
