"""Profiling options shared by the drivers of the AMReX benchmarks.

``--profile-out prof.h5`` profiles a driver with patchwork's regions on, its timed parts as
regions of their own (``b4.fill``, ``b2.solve``, ...: the names the AMReX drivers use), and
writes the driver's JSON line also into ``run_metadata.json`` beside the profile, where
``scope-profiler jobs`` packages it with the run. ``--weak`` grows the case with the ranks
(weak scaling): the cells per axis by ``P^(1/d)``, the markers by ``P``. The profiling cases in
``profiling/`` of the repository run the drivers so.
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import scope_profiler as sp


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The options ``--profile-out`` and ``--weak``."""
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


def report(args: argparse.Namespace, result: dict, rank: int) -> None:
    """Print the JSON line on rank 0, and write it beside the profile."""
    if rank:
        return
    line = json.dumps({"code": "patchwork", **result})
    print(line)
    if args.profile_out:
        Path(args.profile_out).with_name("run_metadata.json").write_text(line + "\n")
