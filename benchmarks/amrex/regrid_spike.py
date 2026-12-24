"""Spike 7.3 (#1602): phase breakdown and compiled quadtree prototype on B5.

Runs on the study's B5 moving-charge hierarchy and on a quadtree case, with
per-phase timings (tag, combine, boxes, rebuild/transfer), verifies that the
prototype's fields equal the reference regrid bit for bit (cell, node, face,
edge, conservative, periodic, notched, quadtree, add/remove/level change,
no change), and prints a Markdown table. Run with the prototype checkout's
``src`` on ``PYTHONPATH``; ``--reference`` disables the compiled quadtree.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from patchwork import AMRHierarchy, function_tags, gradient_tags
from patchwork.mesh import regrid as regrid_module
from patchwork.mesh.regrid import (
    combine_tags,
    curve_ranks,
    knapsack_ranks,
    new_boxes,
    quadtree_boxes,
)

WIDTH = 0.002
THRESHOLD = 10.0
BASE = 32
STEPS = 20


def density(x, y, t):
    """The moving Gaussian charge of B5."""
    cx, cy = 0.25 + 0.5 * t, 0.3 + 0.4 * t
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / WIDTH) / (np.pi * WIDTH)


def deposit(mesh, t):
    """Fill rho on the patches."""
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        patch.field("rho").local[...] = density(x, y, t)


def regrid_cluster(mesh, tags):
    """The B5 regrid of the study."""
    return mesh.regrid(tags, max_patch_size=32)


def warm_mesh():
    """A B5 mesh at t = 0, deepened until the levels stop growing."""
    mesh = AMRHierarchy(base_shape=(BASE, BASE))
    mesh.allocate_field("rho")
    deposit(mesh, 0.0)
    while True:
        deeper = regrid_cluster(mesh, gradient_tags(mesh, "rho", THRESHOLD))
        deposit(deeper, 0.0)
        if deeper.max_level == mesh.max_level:
            return mesh
        mesh = deeper


def timed(fn, repeats=20):
    """Mean and median milliseconds of ``fn``."""
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats * 1e3


def b5_phases(method: str):
    """Moving-charge B5 phases over ``STEPS`` steps, three cycles."""
    mesh = warm_mesh()
    if method == "quadtree":
        # warm the compiled quadtree kernel before timing
        tags = gradient_tags(mesh, "rho", THRESHOLD)
        quadtree_boxes(
            mesh, combine_tags(mesh, tags), block_size=8, buffer=1, nesting=1
        )
    rows = []
    for _cycle in range(3):
        for step in range(1, STEPS + 1):
            t = step / STEPS
            deposit(mesh, t)
            t0 = time.perf_counter()
            tags = gradient_tags(mesh, "rho", THRESHOLD)
            t1 = time.perf_counter()
            combined = combine_tags(mesh, tags)
            t2 = time.perf_counter()
            if method == "cluster":
                boxes = new_boxes(
                    mesh, combined, efficiency=0.7, buffer=1, nesting=1,
                    max_patch_size=32,
                )  # fmt: skip
            else:
                boxes = quadtree_boxes(
                    mesh, combined, block_size=8, buffer=1, nesting=1
                )
            t3 = time.perf_counter()
            new = mesh._rebuilt(boxes, None, None, False, None)
            t4 = time.perf_counter()
            rows.append(
                (
                    (t1 - t0) * 1e3,
                    (t2 - t1) * 1e3,
                    (t3 - t2) * 1e3,
                    (t4 - t3) * 1e3,
                    (t2 - t0) * 1e3,
                    (t3 - t2) * 1e3,
                )
            )
            mesh = new
            deposit(mesh, t)
    array = np.array(rows)
    return {
        "method": method,
        "tag": float(np.median(array[:, 0])),
        "combine": float(np.median(array[:, 1])),
        "boxes": float(np.median(array[:, 2])),
        "rebuild": float(np.median(array[:, 3])),
        "total": float(
            np.median(array[:, 0] + array[:, 1] + array[:, 2] + array[:, 3])
        ),
        "full_call": float(np.mean(array[:, 4] + array[:, 5])),
        "levels": mesh.max_level + 1,
        "patches": len(mesh.patches),
        "cells": int(sum(np.prod(p.shape) for p in mesh.patches)),
    }


def b5_full_call():
    """The standard B5 loop with the method-call overhead included."""
    mesh = warm_mesh()
    per_step = []
    tags = gradient_tags(mesh, "rho", THRESHOLD)
    regrid_cluster(mesh, tags)  # warm up
    for step in range(1, STEPS + 1):
        t = step / STEPS
        deposit(mesh, t)
        start = time.perf_counter()
        mesh = mesh.regrid(gradient_tags(mesh, "rho", THRESHOLD), max_patch_size=32)
        per_step.append(time.perf_counter() - start)
        deposit(mesh, t)
    return {
        "method": "B5 study call",
        "regrid_ms": float(np.mean(per_step)) * 1e3,
        "levels": mesh.max_level + 1,
        "patches": len(mesh.patches),
        "cells": int(sum(np.prod(p.shape) for p in mesh.patches)),
    }


def quadtree_example():
    """A stationary blob with quadtree blocks: phases and fields."""
    mesh = AMRHierarchy(base_shape=(BASE, BASE))
    mesh.allocate_field("rho")
    for patch in mesh.local_patches:
        x, y = patch.local_cell_centers(mesh, "rho")
        patch.field("rho").local[...] = np.exp(
            -((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.02
        )
    tags = function_tags(mesh, lambda x, y: np.hypot(x - 0.5, y - 0.5) < 0.25, levels=3)
    combined = combine_tags(mesh, tags)
    quadtree_boxes(mesh, combined, block_size=8, buffer=1, nesting=1)  # warm
    rows = []
    for _ in range(50):
        t0 = time.perf_counter()
        tags = function_tags(
            mesh, lambda x, y: np.hypot(x - 0.5, y - 0.5) < 0.25, levels=3
        )
        combined = combine_tags(mesh, tags)
        t1 = time.perf_counter()
        boxes = quadtree_boxes(mesh, combined, block_size=8, buffer=1, nesting=1)
        t2 = time.perf_counter()
        new = mesh._rebuilt(boxes, None, None, False, None)
        t3 = time.perf_counter()
        rows.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3))
        mesh = new
    array = np.array(rows)
    return {
        "method": "quadtree example",
        "tag": float(np.median(array[:, 0])),
        "combine": 0.0,
        "boxes": float(np.median(array[:, 1])),
        "rebuild": float(np.median(array[:, 2])),
        "total": float(np.median(array.sum(axis=1))),
        "patches": len(mesh.patches),
        "levels": mesh.max_level + 1,
    }


def no_change():
    """A regrid with the same tags and boxes (cheap path)."""
    mesh = warm_mesh()
    tags = gradient_tags(mesh, "rho", THRESHOLD)
    reference = regrid_cluster(mesh, tags)
    same = True
    for p, q in zip(mesh.patches, reference.patches, strict=True):
        same &= np.array_equal(p.field("rho").local, q.field("rho").local)
    times = []
    for _ in range(200):
        start = time.perf_counter()
        new = regrid_cluster(mesh, tags)
        times.append((time.perf_counter() - start) * 1e3)
        mesh = new
    return {
        "fields_equal": bool(same),
        "full_regrid_ms": float(np.median(times)),
        "patches": len(mesh.patches),
    }


def shared_boxes(method: str):
    """How many old boxes remain between consecutive B5 steps."""
    mesh = warm_mesh()
    shared = []
    for step in range(1, STEPS + 1):
        t = step / STEPS
        deposit(mesh, t)
        tags = gradient_tags(mesh, "rho", THRESHOLD)
        combined = combine_tags(mesh, tags)
        if method == "cluster":
            boxes = new_boxes(
                mesh, combined, efficiency=0.7, buffer=1, nesting=1,
                max_patch_size=32,
            )  # fmt: skip
        else:
            boxes = quadtree_boxes(mesh, combined, block_size=8, buffer=1, nesting=1)
        new = mesh._rebuilt(boxes, None, None, False, None)
        old_set = {(p.level, p.box) for p in mesh.patches}
        new_set = {(p.level, p.box) for p in new.patches}
        shared.append((len(old_set), len(new_set), len(old_set & new_set)))
        mesh = new
        deposit(mesh, t)
    return shared


def _fill(mesh, name):
    """Fill a field of any centering with a smooth deterministic function."""
    for patch in mesh.local_patches:
        coords = patch.local_coordinates(mesh, name)
        x, y = coords
        patch.field(name).local[...] = (
            1.0
            + 0.3 * np.sin(2 * np.pi * x) * np.cos(3 * np.pi * y)
            + 0.1 * np.asarray(x, dtype=float)
        )


def _regrid_path(mesh, tags_fn, fields, regrid, fast):
    """Build the field values, regrid with or without the compiled quadtree."""
    for name, centering, conservative in fields:
        mesh.allocate_field(name, centering=centering, conservative=conservative)
        _fill(mesh, name)
    tags = tags_fn(mesh)
    original = regrid_module._quadtree_boxes_2d_full
    if not fast:
        regrid_module._quadtree_boxes_2d_full = lambda *a, **kw: None
    try:
        new = mesh.regrid(tags, method="quadtree", **regrid)
    finally:
        regrid_module._quadtree_boxes_2d_full = original
    boxes = {
        level: sorted(p.box for p in new.patches_at_level(level))
        for level in range(1, new.max_level + 1)
    }
    values = {}
    for name, _, _ in fields:
        values[name] = [
            np.array(p.field(name).local_with_halos, copy=True)
            for p in new.local_patches
        ]
    integrals = {name: new.integral(name) for name, _, cons in fields if cons}
    return boxes, values, integrals, new


def _compare_case(label, make_mesh, tags_fn, fields, regrid=None):
    """Fast prototype vs reference fallback: boxes, every field and integrals."""
    regrid = regrid or {}
    fast = _regrid_path(make_mesh(), tags_fn, fields, regrid, True)
    ref = _regrid_path(make_mesh(), tags_fn, fields, regrid, False)
    boxes_equal = fast[0] == ref[0]
    fields_equal = all(
        len(fast[1][name]) == len(ref[1][name])
        and all(
            np.array_equal(a, b)
            for a, b in zip(fast[1][name], ref[1][name], strict=True)
        )
        for name, _, _ in fields
    )
    integrals_equal = all(
        abs(fast[2][name] - ref[2][name]) <= 1e-12 for name in fast[2]
    )
    return {
        "label": label,
        "boxes": boxes_equal,
        "fields": fields_equal,
        "conservative": integrals_equal,
        "levels": fast[3].max_level + 1,
        "patches": len(fast[3].patches),
    }


def exactness():
    """The field and edge cases of the prototype."""
    cases = []

    def base_mesh():
        return AMRHierarchy(base_shape=(32, 32))

    def blob(x, y):
        return (x - 0.45) ** 2 + (y - 0.55) ** 2 < 0.12**2

    for centering, name, cons in (
        ("node", "u", False),
        ("cell", "rho", False),
        ("x-face", "fx", False),
        ("y-face", "fy", False),
        ("x-edge", "ex", False),
        ("y-edge", "ey", False),
        ("cell", "c", True),
    ):
        cases.append(
            _compare_case(
                f"quadtree {centering}{' conservative' if cons else ''}",
                base_mesh,
                lambda mesh, levels=3: function_tags(mesh, blob, levels=levels),
                [(name, centering, cons)],
            )
        )

    def periodic_mesh():
        return AMRHierarchy(base_shape=(24, 24), periodic=(True, False))

    def seam_tags(mesh):
        return function_tags(
            mesh,
            lambda x, y: ((x < 0.2) | (x > 0.8)) & (np.abs(y - 0.5) < 0.2),
            levels=2,
        )

    cases.append(
        _compare_case(
            "quadtree periodic",
            periodic_mesh,
            seam_tags,
            [("rho", "cell", False), ("u", "node", False)],
        )
    )

    def notch_mesh():
        return AMRHierarchy(
            base_shape=(24, 24),
            base_boxes=[((0, 12), (0, 24)), ((12, 24), (12, 24))],
        )

    def notch_tags(mesh):
        return function_tags(
            mesh,
            lambda x, y: (np.abs(x - 0.35) < 0.12) & (np.abs(y - 0.5) < 0.25),
            levels=2,
        )

    cases.append(
        _compare_case(
            "quadtree notched",
            notch_mesh,
            notch_tags,
            [("rho", "cell", False), ("u", "node", False)],
        )
    )

    def initial_mesh(cx, cy):
        mesh = AMRHierarchy(base_shape=(32, 32))
        mesh = mesh.regrid(
            function_tags(
                mesh,
                lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < 0.12**2,
                levels=2,
            ),
            method="quadtree",
            block_size=8,
        )
        return mesh

    for label, cx, cy, levels in (
        ("separate blob (add patches)", 0.75, 0.25, 2),
        ("overlap blob (merge/split)", 0.62, 0.42, 2),
        ("deeper blob (add level 3)", 0.5, 0.5, 3),
        ("shallower blob (remove level 3)", 0.5, 0.5, 1),
        ("empty tags (remove levels)", 0.5, 0.5, 0),
    ):

        def make(cx=cx, cy=cy):
            return initial_mesh(0.25, 0.25)

        def tag_fn(mesh, cx=cx, cy=cy, levels=levels):
            if levels == 0:
                return {}
            return function_tags(
                mesh,
                lambda x, y, cx=cx, cy=cy: (x - cx) ** 2 + (y - cy) ** 2 < 0.12**2,
                levels=levels,
            )

        cases.append(
            _compare_case(
                f"quadtree {label}",
                make,
                tag_fn,
                [("rho", "cell", False), ("u", "node", False)],
            )
        )
    return cases


def placement_cost():
    """Cost of the Python placement functions on a quadtree patch set."""
    mesh = warm_mesh()
    tags = gradient_tags(mesh, "rho", THRESHOLD)
    boxes = quadtree_boxes(
        mesh, combine_tags(mesh, tags), block_size=8, buffer=1, nesting=1
    )
    items = {
        level: [box for box in level_boxes] for level, level_boxes in boxes.items()
    }
    curve = timed(lambda: curve_ranks(items, 4), 200)
    knap = timed(lambda: knapsack_ranks(items, 4), 200)
    return {
        "curve_ranks_ms": curve,
        "knapsack_ranks_ms": knap,
        "patches": sum(len(v) for v in items.values()),
    }


def main() -> None:
    """Print the tables of the spike."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        action="store_true",
        help="disable the compiled quadtree and time the reference fallback",
    )
    args = parser.parse_args()
    if args.reference:
        regrid_module._quadtree_boxes_2d_full = lambda *a, **kw: None
    print("## B5 moving charge, phases in ms (median per step, 3 x 20 steps)")
    print(
        "| method | tag | combine | boxes | rebuild+transfer | total | levels | patches | cells |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method in ("cluster", "quadtree"):
        row = b5_phases(method)
        print(
            f"| {method} | {row['tag']:.3f} | {row['combine']:.3f} | "
            f"{row['boxes']:.3f} | {row['rebuild']:.3f} | {row['total']:.3f} | "
            f"{row['levels']} | {row['patches']} | {row['cells']} |"
        )
    full = b5_full_call()
    print(
        f"\nStandard B5 call (`mesh.regrid(gradient_tags(...,'rho',10), max_patch_size=32)`): "
        f"**{full['regrid_ms']:.3f} ms** per step, {full['levels']} levels, "
        f"{full['patches']} patches, {full['cells']} cells (study 2026-12-24: 5.7 ms, "
        "AMReX: 0.109-0.113 ms, both 5 levels, 11-15 patches, 5592-5940 cells)."
    )
    print(
        f"\nNo-change regrid: {no_change()['full_regrid_ms']:.3f} ms "
        f"(fields equal: {no_change()['fields_equal']})"
    )
    print("\nShared boxes between consecutive B5 steps:")
    for method in ("cluster", "quadtree"):
        data = shared_boxes(method)
        old, new, same = np.mean(data, axis=0)
        print(
            f"- {method}: old {old:.1f}, new {new:.1f}, shared {same:.1f} "
            f"({100 * same / max(old, 1):.0f} %)"
        )
    qt = quadtree_example()
    print(
        f"\nStationary quadtree example (32x32, block_size=8, 3 levels): "
        f"tag {qt['tag']:.3f}, boxes {qt['boxes']:.3f}, rebuild {qt['rebuild']:.3f}, "
        f"total {qt['total']:.3f} ms, {qt['patches']} patches, {qt['levels']} levels"
    )
    placement = placement_cost()
    print(
        f"\nPlacement on {placement['patches']} quadtree patches (4 ranks): "
        f"curve_ranks {placement['curve_ranks_ms']:.3f} ms, "
        f"knapsack_ranks {placement['knapsack_ranks_ms']:.3f} ms"
    )
    print("\n## Field exactness and edge cases (prototype vs reference fallback)")
    print(
        "| case | boxes equal | fields bit-equal | integral equal | levels | patches |"
    )
    print("|---|---|---|---|---:|---:|")
    for row in exactness():
        print(
            f"| {row['label']} | {row['boxes']} | {row['fields']} | "
            f"{row['conservative']} | {row['levels']} | {row['patches']} |"
        )


if __name__ == "__main__":
    main()
