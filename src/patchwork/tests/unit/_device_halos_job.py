"""Halo fill and restriction of fields on the device against the host's, one rank.

`main` runs on whatever device CuPy has: ``test_device.py`` calls it on the fake CuPy
with every launch emulated, and ``python -m patchwork.tests.unit._device_halos_job`` on
a real GPU, where the threads of a launch have no order. Every patch gets random values
of its own, so patches disagree at the nodes they share and the last copy must win.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from itertools import product
from typing import Any

import cunumpy as xp
import numpy as np
from cunumpy.profiling import count_transfers

from patchwork import AMRHierarchy, Field
from patchwork.mesh import halos, schedules

#: Largest difference from the host, relative to the largest value.
TOLERANCES = {np.float64: 1e-13, np.float32: 1e-6}
CENTERINGS = {
    1: ("cell", "node"),
    2: ("cell", "node", "x-face", "y-face"),
    3: ("cell", "node", "x-face", "z-face", "x-edge", "z-edge"),
}


@contextmanager
def counted_launches() -> Iterator[list[int]]:
    """The points written by each launch of the ``flat_rows`` kernel in the block."""
    points: list[int] = []
    launch = halos._DeviceRows.launch

    def counted(self: Any, *args: Any) -> None:
        if self._points:
            points.append(self._points)
        launch(self, *args)

    halos._DeviceRows.launch = counted  # type: ignore[method-assign]
    try:
        yield points
    finally:
        halos._DeviceRows.launch = launch  # type: ignore[method-assign]


def mesh_of(ndim: int, periodic: bool, levels: int, **options: Any) -> AMRHierarchy:
    """Four base boxes (two in 1D) that meet at a corner, and touching finer patches."""
    halves = ((0, 4), (4, 8))
    rest = ((0, 8),) * (ndim - min(ndim, 2))
    base = [(*box, *rest) for box in product(halves, repeat=min(ndim, 2))]
    mesh = AMRHierarchy(
        base_shape=(8,) * ndim,
        periodic=(periodic,) + (False,) * (ndim - 1),
        base_boxes=base,
        **options,
    )
    if levels > 1:
        mesh.add_patch(level=1, box=((4, 10),) * ndim)
        mesh.add_patch(level=1, box=((10, 14),) + ((4, 10),) * (ndim - 1))
    if levels > 2:
        mesh.add_patch(level=2, box=((12, 18),) * ndim)
    return mesh


def fill(mesh: AMRHierarchy, name: str, seed: int) -> None:
    """Different random values at every point of every patch, halos included."""
    rng = np.random.default_rng(seed)
    for patch in mesh.local_patches:
        storage = patch.field(name).local_with_halos
        values = rng.normal(size=storage.shape).astype(storage.dtype)
        storage[...] = xp.asarray(values) if xp.is_gpu(storage) else values


def values_of(mesh: AMRHierarchy, name: str = "u") -> list[np.ndarray]:
    """The storage of every patch, halos included, on the host."""
    return [
        xp.to_numpy(p.field(name).local_with_halos).copy() for p in mesh.local_patches
    ]


def both(run: Callable[[], list[np.ndarray]], tolerance: float, label: Any) -> None:
    """Compare what ``run`` gives on the host and on the device."""
    xp.set_backend("numpy")
    host = run()
    xp.set_backend("cupy", strict=True)
    device = run()
    assert len(host) == len(device)
    for a, b in zip(host, device, strict=True):
        np.testing.assert_allclose(
            b, a, rtol=0, atol=tolerance * max(abs(a).max(), 1.0), err_msg=str(label)
        )


def exchanges() -> int:
    """Every centering, number of levels and precision, with an open and a closed axis."""
    cases = 0
    for ndim in (1, 2, 3):
        for periodic, levels, centering, dtype in product(
            (False, True), (1, 2, 3), CENTERINGS[ndim], TOLERANCES
        ):
            label = (ndim, periodic, levels, centering, dtype)

            def run(
                ndim: int = ndim,
                periodic: bool = periodic,
                levels: int = levels,
                centering: str = centering,
                dtype: Any = dtype,
                label: Any = label,
            ) -> list[np.ndarray]:
                mesh = mesh_of(ndim, periodic, levels)
                mesh.allocate_field("u", halo=1, centering=centering, dtype=dtype)
                device = xp.get_backend() == "cupy"
                found = []
                for seed in (1, 2):
                    fill(mesh, "u", seed)
                    with counted_launches() as points, count_transfers() as counter:
                        mesh.restrict("u")
                        mesh.exchange_halos("u")
                    # one launch per restricted level and one for the halos
                    fused = device and dtype == np.float64
                    assert len(points) == (levels if fused else 0), label
                    assert not device or not counter.events, (label, counter.events)
                    found += values_of(mesh)
                return found

            both(run, TOLERANCES[dtype], label)
            cases += 1
    return cases


def options() -> int:
    """One level only, another source field, quadratic values, weights that vary."""

    def one_level() -> list[np.ndarray]:
        mesh = mesh_of(2, True, 3)
        mesh.allocate_field("u", halo=1)
        fill(mesh, "u", 3)
        mesh.restrict("u", level=0)
        mesh.exchange_halos("u", level=1)
        return values_of(mesh)

    def other_source(dtype: Any = np.float64) -> list[np.ndarray]:
        mesh = mesh_of(2, False, 2)
        for name, kind in (("u", np.float64), ("v", dtype)):
            mesh.allocate_field(name, halo=1, dtype=kind)
            fill(mesh, name, 4)
        mesh.exchange_halos("u", below="v")
        return values_of(mesh)

    def quadratic() -> list[np.ndarray]:
        mesh = mesh_of(2, False, 2)
        mesh.allocate_field("u", halo=1, centering="node")
        fill(mesh, "u", 5)
        mesh.exchange_halos("u", interpolation="quadratic")
        return values_of(mesh)

    def weighted(**geometry: Any) -> list[np.ndarray]:
        mesh = mesh_of(2, False, 2, **geometry)
        mesh.allocate_field("u", halo=1)
        fill(mesh, "u", 6)
        mesh.restrict("u")
        mesh.exchange_halos("u")
        return values_of(mesh)

    both(one_level, 1e-13, "level=")
    both(other_source, 1e-13, "below=")
    both(lambda: other_source(np.float32), 1e-6, "below= in float32")
    both(quadratic, 1e-13, "quadratic")
    both(lambda: weighted(geometry="cylindrical"), 1e-13, "r-z")
    both(
        lambda: weighted(
            map="annulus",
            bounds=((1.0, 2.0), (0.0, 1.0)),
            periodic=(False, False),
        ),
        1e-13,
        "annulus",
    )
    return 6


def two_fields() -> list[np.ndarray]:
    """Fields that share a schedule, and one whose flat array was made again."""
    mesh = mesh_of(2, False, 1)
    for number, name in enumerate(("u", "v")):
        mesh.allocate_field(name, halo=1)
        fill(mesh, name, 7 + number)
        mesh.exchange_halos(name)
    if xp.get_backend() == "cupy":
        shared = mesh._default_halo["u"][1]
        assert shared is mesh._default_halo["v"][1]
        assert {names[0] for names in shared._device_rows._launches} == {"u", "v"}
    found = values_of(mesh, "u") + values_of(mesh, "v")
    # the storage moves into a new flat array; the old one is not written again
    old = schedules.flat_field(mesh, "u").data
    before = xp.to_numpy(old).copy()
    mesh._flats.clear()
    schedules.flat_field(mesh, "u")
    fill(mesh, "u", 9)
    mesh.exchange_halos("u")
    np.testing.assert_array_equal(xp.to_numpy(old), before)
    found += values_of(mesh, "u")
    mesh.add_patch(level=1, box=((4, 10), (4, 10)))
    fill(mesh, "u", 10)
    mesh.restrict("u")
    mesh.exchange_halos("u")
    return found + values_of(mesh, "u")


def non_finite() -> list[np.ndarray]:
    """NaN and infinities next to a coarse-fine face and at a node of several patches."""
    mesh = mesh_of(2, False, 2)
    mesh.allocate_field("u", halo=1, centering="node")
    fill(mesh, "u", 11)
    for number, patch in enumerate(mesh.local_patches):
        storage = patch.field("u").local_with_halos
        storage[-3, 2] = (np.nan, np.inf, -np.inf)[number % 3]
        storage[1, 1] = np.nan
    mesh.exchange_halos("u")
    return values_of(mesh)


def marker_step(ndim: int) -> list[np.ndarray]:
    """Three marker steps without a solve; on the device nothing is copied in them."""
    mesh = mesh_of(ndim, True, 3)
    for name in ("force", "density"):
        mesh.allocate_field(name, halo=1, centering="node")
    # the same function on every patch: the gather takes one value at shared nodes
    for patch in mesh.local_patches:
        axes = [
            np.arange(low, high + 1) * width
            for (low, high), width in zip(
                patch.box, mesh.spacing(patch.level), strict=True
            )
        ]
        x = np.meshgrid(*axes, indexing="ij")[0]
        patch.field("force").local[...] = xp.asarray(np.sin(2 * np.pi * x))
    rng = np.random.default_rng(12)
    x = xp.asarray(rng.uniform(0.1, 0.9, (ndim, 400)))
    v = xp.asarray(rng.normal(0.0, 0.05, 400))
    charge = xp.asarray(rng.uniform(0.5, 1.5, 400))
    mesh.owner(*x, name="density")  # its tables go to the device at the first call
    for step in range(4):
        with count_transfers() as counter:
            mesh.exchange_halos("force")
            v = v + 0.1 * mesh.interpolate(*x, name="force")
            x[0] = (x[0] + 0.1 * v) % 1.0
            order = xp.argsort(mesh.cell_key(*x))
            x, v, charge = x[:, order], v[order], charge[order]
            mesh.deposit(*x, charge, name="density")
            mesh.accumulate_halos("density")
            mesh.restrict("density")
            mesh.exchange_halos("density")
        # the first step builds the tables of the deposit and the sum
        if step and xp.get_backend() == "cupy":
            assert not counter.events, (ndim, step, counter.events)
    return values_of(mesh, "density")


def whole_field(ndim: int, geometry: str) -> list[np.ndarray]:
    """What a `Field` does besides its algebra; the second round copies only the sums."""
    mesh = mesh_of(ndim, geometry == "cartesian", 3, geometry=geometry)
    field = Field(mesh)
    for number, patch in enumerate(mesh.local_patches):
        array = field.on_patch(patch).local
        values = np.random.default_rng(number).normal(size=array.shape)
        array[...] = xp.asarray(values)
    rng = np.random.default_rng(13)
    x, charge = (xp.asarray(a) for a in (rng.random((ndim, 300)), rng.normal(size=300)))
    for step in range(2):
        with count_transfers() as counter:
            result = 2.0 * field
            gathered = result.gather(x)
            result.scatter(x, charge)
            result.exchange_halos()
            slope = result.gradient()
            density = Field(mesh)
            density.deposit_density(x, charge)
        if step and xp.get_backend() == "cupy":
            assert not counter.events, (ndim, counter.events)
    sums = [
        getattr(slope, name)(axis=tuple(range(ndim))) for name in ("sum", "min", "max")
    ]
    slope.fill_halos()
    fields = (result, slope, density, field.node_volumes())
    on_host = [xp.to_numpy(f.storage.values).copy() for f in fields]
    return [xp.to_numpy(gathered), *map(np.atleast_1d, sums), *on_host]


def main() -> None:
    """Run every comparison and print the number of cases."""
    cases = exchanges() + options()
    both(two_fields, 1e-13, "two fields")
    for ndim in (2, 3):
        both(lambda ndim=ndim: marker_step(ndim), 1e-11, ("marker step", ndim))
    for ndim, geometry in (
        (1, "cartesian"),
        (2, "cartesian"),
        (3, "cartesian"),
        (2, "cylindrical"),
    ):
        both(partial(whole_field, ndim, geometry), 1e-11, ("field", ndim, geometry))
    xp.set_backend("numpy")
    host = non_finite()
    xp.set_backend("cupy", strict=True)
    for a, b in zip(host, non_finite(), strict=True):
        np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12)
    print(f"DEVICE_HALOS_OK {cases + 8} cases")


if __name__ == "__main__":
    main()
