"""Tagging and regridding with the fields on the device against the host's, any number of ranks.

`main` runs on whatever device CuPy has: ``test_regrid_device.py`` calls it on the fake
CuPy, also under ``mpirun``, and ``CUNUMPY_BACKEND=cupy python -m
patchwork.tests.unit._device_regrid_job`` on a real GPU.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any
from unittest import mock

import cunumpy as xp
import numpy as np
from cunumpy.profiling import count_transfers
from maybempi import MPI

from patchwork import AMRHierarchy, gradient_tags
from patchwork.mesh import hierarchy as hierarchy_module
from patchwork.mesh import regrid as regrid_module
from patchwork.mesh import transfer as transfer_module

RANKS = MPI.COMM_WORLD.Get_size()
#: Largest difference where the values are interpolated on the device.
ROUND_OFF = 1e-13

Make = Callable[[Any], AMRHierarchy]


def bump(mesh: AMRHierarchy, name: str, at: float) -> None:
    """A narrow Gaussian around ``at`` on every axis, halos zero."""
    nodal = mesh.centering(name) == "node"
    for patch in mesh.local_patches:
        array = patch.field(name)
        axes = [
            (lo + np.arange(b0, b1) + (0.0 if nodal else 0.5)) * h
            for (lo, _), (b0, b1), h in zip(
                patch.box,
                array.layout.index_bounds,
                mesh.spacing(patch.level),
                strict=True,
            )
        ]
        x = np.meshgrid(*axes, indexing="ij")
        distance = sum((value - at) ** 2 for value in x)
        values = np.exp(-distance / 0.01) + 0.01 * np.sin(9.0 * x[0])
        array.local[...] = xp.asarray(values)


def mesh_of(
    fields: dict[str, dict] | None = None, n: int = 16, ndim: int = 2, **options: Any
) -> AMRHierarchy:
    """A base mesh with ``fields``, each with a bump of its own."""
    options.setdefault("placement", "balanced")
    half = [
        ((0, n // 2), *(((0, n),) * (ndim - 1))),
        ((n // 2, n), *(((0, n),) * (ndim - 1))),
    ]
    mesh = AMRHierarchy(base_shape=(n,) * ndim, base_boxes=half, **options)
    for name, spec in (fields or {"rho": {}}).items():
        mesh.allocate_field(name, **spec)
    return mesh


def fill(mesh: AMRHierarchy, at: float) -> None:
    """New values in every field."""
    for number, name in enumerate(mesh.field_names):
        bump(mesh, name, at + 0.1 * number)


def values_of(mesh: AMRHierarchy) -> dict[tuple, np.ndarray]:
    """Every local patch's storage, with its halo, by level, box and field."""
    return {
        (patch.level, patch.box, name): xp.to_numpy(
            patch.field(name).local_with_halos
        ).copy()
        for patch in mesh.local_patches
        for name in mesh.field_names
    }


def chain(options: dict[str, Any], after: bool, **mesh: Any) -> tuple[list, list]:
    """Five regrids that follow a bump: the values and tags after each, and the copies."""
    kept, copies = [], []
    old = mesh_of(**mesh)
    first = old.field_names[0]
    for at in (0.35, 0.35, 0.4, 0.5, 0.55):
        fill(old, at)
        with count_transfers() as counted:
            tags = gradient_tags(old, first, 0.2)
            new = old.regrid(tags, **options)
        copies.append(Counter(event.kind for event in counted.events))
        for patch in new.local_patches:
            for name in new.field_names:
                stored = patch.field(name).local_with_halos
                assert xp.is_gpu(stored) == (xp.get_backend() == "cupy"), name
        tagged = {level: np.asarray(tags[level]).copy() for level in tags.keys()}
        kept.append((sorted((p.level, p.box) for p in new.patches), tagged))
        kept.append((values_of(new), new is old))
        if after:
            fill(new, at)
            for name in new.field_names:
                new.restrict(name)
                new.exchange_halos(name)
            kept.append((values_of(new), None))
        old = new
    assert old.max_level >= 2
    return kept, copies


def same(host: list, device: list, tolerance: float, what: Any) -> None:
    """The same patches and tags, and the values within ``tolerance``."""
    for (left, a), (right, b) in zip(host, device, strict=True):
        if isinstance(left, list):
            assert left == right, what
            assert a.keys() == b.keys(), what
            assert all(np.array_equal(a[level], b[level]) for level in a), what
            continue
        assert a == b, what
        assert left.keys() == right.keys(), what
        for key, values in left.items():
            difference = abs(values - right[key]).max()
            assert difference <= tolerance, (what, key, difference)


def both(
    what: Any,
    options: dict[str, Any] | None = None,
    *,
    tolerance: float = 0.0,
    moved: int | None = None,
    after: bool = False,
    **mesh: Any,
) -> list:
    """Compare a `chain` on both; ``moved``: how many fields the compiled path copies."""
    options = {"max_patch_size": 8, **(options or {})}
    with xp.use_backend("numpy"):
        host, _ = chain(options, after, **mesh)
    device, copies = chain(options, after, **mesh)
    same(host, device, tolerance, what)
    if moved is not None:
        # down for the tags, then every field down and up, whatever the patches
        for count in copies:
            uploads = count["to_device"]
            assert uploads in (0, moved), (what, count)
            assert count["to_host"] == 1 + moved, (what, count)
        assert any(count["to_device"] for count in copies), what
    return device


def compiled() -> None:
    """The compiled 2D path: the same bits, a fixed number of copies."""
    two = {"rho": {}, "phi": {"halo": 2}}
    both("one field", moved=1)
    both("two fields", fields=two, moved=2)
    both("no halo", fields={"rho": {"halo": 0}}, moved=1)
    both("one of two", {"fields": ["phi"]}, fields=two, moved=1)
    both("one patch size", {"max_patch_size": None}, moved=1)


def after_the_move() -> None:
    """Halo fill and restriction on a mesh that a regrid made."""
    both(
        "halos",
        fields={"rho": {}, "phi": {"halo": 2}},
        after=True,
        tolerance=ROUND_OFF,
    )


def unchanged() -> None:
    """Boxes that stay: the same hierarchy, nothing uploaded."""
    mesh = mesh_of()
    for _ in range(5):
        fill(mesh, 0.4)
        with count_transfers() as counted:
            new = mesh.regrid(gradient_tags(mesh, "rho", 0.2), max_patch_size=16)
        if new is mesh:
            break
        mesh = new
    assert new is mesh and mesh.max_level >= 2
    assert not any(event.kind == "to_device" for event in counted.events)


def written_in_between() -> None:
    """A field written after a first tagging: the new values are tagged and moved."""

    def moved() -> dict[tuple, np.ndarray]:
        mesh = mesh_of()
        fill(mesh, 0.7)
        gradient_tags(mesh, "rho", 0.2)
        fill(mesh, 0.4)
        tags = gradient_tags(mesh, "rho", 0.2)
        fill(mesh, 0.6)
        return values_of(mesh.regrid(tags, max_patch_size=8))

    with xp.use_backend("numpy"):
        host = moved()
    device = moved()
    assert host.keys() == device.keys()
    assert all(np.array_equal(host[key], device[key]) for key in host)
    assert len({level for level, _, _ in host}) == 2 or RANKS > 1


def by_hand() -> None:
    """Tags, costs and forbidden cells as arrays of the backend."""

    def moved(placement: str) -> tuple[list, dict]:
        mesh = mesh_of()
        fill(mesh, 0.4)
        tagged = np.zeros((16, 16), dtype=bool)
        tagged[3:9, 5:12] = True
        never = np.zeros((32, 32), dtype=bool)
        never[:, 20:] = True
        cost = np.arange(256.0).reshape(16, 16)
        new = mesh.regrid(
            {0: xp.asarray(tagged)},
            max_patch_size=4,
            placement=placement,
            cost={0: xp.asarray(cost)},
            forbid={1: xp.asarray(never)},
        )
        other = mesh.regrid(
            {0: xp.asarray(tagged)}, forbid=lambda x, y: xp.asarray(y > 0.6)
        )
        assert new.max_level == other.max_level == 1
        assert all(patch.box[1][1] <= 20 for patch in new.patches if patch.level)
        return [(p.level, p.box, p.ranks) for p in (*new.patches, *other.patches)], {
            **values_of(new),
            **{(*key, 1): value for key, value in values_of(other).items()},
        }

    for placement in ("morton", "hilbert", "balanced"):
        with xp.use_backend("numpy"):
            boxes, host = moved(placement)
        found, device = moved(placement)
        assert boxes == found and host.keys() == device.keys(), placement
        for key, values in host.items():
            assert abs(values - device[key]).max() <= ROUND_OFF, (placement, key)


def general() -> None:
    """What the compiled path leaves out: the general one, as before."""
    for what, given in {
        "3D": {"ndim": 3, "n": 8},
        "node": {"fields": {"rho": {"centering": "node"}}},
        "conservative": {"fields": {"rho": {"conservative": True}}},
        "periodic": {"periodic": (True, False)},
        "all ranks": {"placement": "all"},
    }.items():
        both(what, tolerance=ROUND_OFF, **given)


def without_kernels() -> None:
    """No compiled kernel: the Python versions give the same values."""

    def broken(*_: Any) -> None:
        raise RuntimeError("no compiled kernel")

    with (
        mock.patch.object(regrid_module, "_GRADIENT_KERNEL", broken),
        mock.patch.object(hierarchy_module, "_FAST_TRANSFER_KERNEL", broken),
        mock.patch.object(transfer_module, "_TRANSFER_KERNEL", broken),
    ):
        both("no kernels", tolerance=ROUND_OFF)


def main() -> None:
    """Every check; prints ``DEVICE_REGRID_OK`` and the number of ranks at the end."""
    compiled()
    after_the_move()
    unchanged()
    written_in_between()
    by_hand()
    general()
    without_kernels()
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(f"DEVICE_REGRID_OK {RANKS} ranks")


if __name__ == "__main__":
    main()
