"""Check that the compiled cores give patchwork's halos and restriction, value for value.

Builds hierarchies (2D and 3D, cells and nodes, periodic or not, a notched
domain, three levels), fills a field with random values, runs
``exchange_halos`` and ``restrict`` with patchwork's own schedules and with
each core's, and compares every value, halos included.
"""

from __future__ import annotations

import itertools
import sys

import core
import numpy as np

from patchwork import AMRHierarchy
from patchwork.mesh import halos


def tiles(lo: int, hi: int, size: int, ndim: int) -> list[tuple]:
    """The box ``[lo, hi)^ndim`` cut into tiles of at most ``size`` per axis."""
    edges = list(range(lo, hi, size)) + [hi]
    pieces = list(zip(edges[:-1], edges[1:], strict=True))
    return [tuple(p) for p in itertools.product(pieces, repeat=ndim)]


def mesh(ndim: int, periodic: bool, notch: bool, centering: str) -> AMRHierarchy:
    """A three-level test hierarchy with a field ``u`` of ``centering``."""
    n = 16
    base = tiles(0, n, 8, ndim)
    if notch:  # an L-shaped domain: one base box less
        base = base[:-1]
    h = AMRHierarchy(
        base_shape=(n,) * ndim,
        bounds=((0.0, 1.0),) * ndim,
        base_boxes=base,
        periodic=(periodic,) * ndim,
    )
    for box in tiles(4, n if notch else 2 * n - 4, 6, ndim):
        h.add_patch(level=1, box=box)
    for box in tiles(14, 26, 4, ndim):
        h.add_patch(level=2, box=box)
    h.allocate_field("u", halo=1, centering=centering)
    return h


ORIGINAL = (halos.HaloExchange, halos.Restriction)


def state(h: AMRHierarchy, core_name: str | None, seed: int) -> list[np.ndarray]:
    """Random values, then ``restrict`` and ``exchange_halos`` with the schedules of ``core_name`` (patchwork's with ``None``)."""
    rng = np.random.default_rng(seed)
    for p in h.patches:
        p.field("u").local_with_halos[...] = rng.random(
            p.field("u").local_with_halos.shape
        )
    h._schedules.clear()
    h._halo_records.clear()
    if core_name is None:
        halos.HaloExchange, halos.Restriction = ORIGINAL
    else:
        core.FastHaloExchange.core = core.FastRestriction.core = core_name
        halos.HaloExchange, halos.Restriction = (
            core.FastHaloExchange,
            core.FastRestriction,
        )
    try:
        h.restrict("u")
        h.exchange_halos("u")
    finally:
        halos.HaloExchange, halos.Restriction = ORIGINAL
    return [p.field("u").local_with_halos.copy() for p in h.patches]


def main() -> None:
    """Every case with both cores against patchwork's own schedules."""
    failures = 0
    for ndim, periodic, notch, centering in itertools.product(
        (2, 3), (False, True), (False, True), ("cell", "node")
    ):
        if periodic and notch:
            continue
        h = mesh(ndim, periodic, notch, centering)
        reference = state(h, None, 1)
        for name in ("cpp", "rust"):
            got = state(h, name, 1)
            worst = max(
                float(np.max(np.abs(a - b)))
                for a, b in zip(reference, got, strict=True)
            )
            ok = worst < 1e-12
            failures += not ok
            print(
                f"{ndim}D periodic={periodic!s:5} notch={notch!s:5} {centering:4} "
                f"{name:4} patches={len(h.patches):3} max diff {worst:.1e} "
                f"{'ok' if ok else 'FAIL'}"
            )
    sys.exit(1 if failures else 0)


def flat_main() -> None:
    """The flat (data-oriented) execution against patchwork's, value for value."""
    failures = 0
    for ndim, periodic, notch, centering in itertools.product(
        (2, 3), (False, True), (False, True), ("cell", "node")
    ):
        if periodic and notch:
            continue
        h = mesh(ndim, periodic, notch, centering)
        reference = state(h, None, 1)
        for name in ("cpp", "rust"):
            rng = np.random.default_rng(1)
            flat = core.FlatSchedule(h, "u", name)
            views = flat.views(h, "u")
            for view in views:
                view[...] = rng.random(view.shape)
            flat.restrict()
            flat.exchange()
            worst = max(
                float(np.max(np.abs(a - b)))
                for a, b in zip(reference, views, strict=True)
            )
            ok = worst < 1e-12
            failures += not ok
            print(
                f"flat {ndim}D periodic={periodic!s:5} notch={notch!s:5} {centering:4} "
                f"{name:4} max diff {worst:.1e} {'ok' if ok else 'FAIL'}"
            )
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    flat_main() if "--flat" in sys.argv else main()
