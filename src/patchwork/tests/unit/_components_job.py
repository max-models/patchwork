"""A field with components against as many scalar fields, value by value.

`compare` runs one operation of the hierarchy on a field with three components and on
three scalar fields of the same values and options, and takes their whole storages, halos
included, to be equal to the last bit. ``test_components.py`` calls it on one rank; run
under ``mpirun`` this file calls it on several, where the patches are spread over the ranks,
split over them, or leave a rank without any, and prints ``MPI_JOB_OK`` on rank 0.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import product
from typing import Any

import cunumpy as xp
import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy

COMPONENTS = 3
CENTERINGS = {
    1: ("cell", "node"),
    2: ("cell", "node", "x-face", "y-face"),
    3: ("cell", "node", *(f"{a}-{kind}" for a in "xyz" for kind in ("face", "edge"))),
}
#: The operations, and the centerings that each takes.
OPERATIONS: dict[str, Callable[[str], bool]] = {
    "halo": lambda centering: True,
    "halo-level": lambda centering: True,
    "halo-below": lambda centering: True,
    "halo-quadratic": lambda centering: True,
    "restrict": lambda centering: True,
    "restrict-level": lambda centering: True,
    "accumulate": lambda centering: centering == "node",
    "deposit": lambda centering: centering == "node",
    "interpolate": lambda centering: centering == "node",
    "integral": lambda centering: centering in ("cell", "node"),
    "regrid": lambda centering: True,
    "rebalance": lambda centering: True,
}
CASES = [
    (operation, ndim, centering)
    for operation, takes in OPERATIONS.items()
    for ndim, centerings in CENTERINGS.items()
    for centering in centerings
    if takes(centering)
]


#: Refinement ratios that differ between the axes and the levels.
RATIOS: tuple[Any, ...] = (
    [4, 2],
    (2, 1),
    (4, 2),
    [2, (1, 2)],
    (2, 1, 1),
    [(1, 2, 4), (2, 1, 1)],
)
#: The operations with these ratios; the integral over the nodes needs a composite space.
RATIO_CASES = [
    (operation, ratio, centering)
    for ratio in RATIOS
    for operation, ndim, centering in CASES
    if ndim
    == (1 if ratio == [4, 2] else len(ratio if isinstance(ratio, tuple) else ratio[1]))
    and (operation, centering) != ("integral", "node")
]


def mesh_of(
    ndim: int, placed: str = "spread", periodic: bool = True, ratio: Any = 2
) -> AMRHierarchy:
    """Three levels with patches that touch, on ranks chosen by ``placed``.

    ``"spread"`` one patch after the other over the ranks, ``"split"`` the base patches
    over two ranks each, ``"idle"`` no patch on the last rank.
    """
    size = MPI.COMM_WORLD.Get_size()
    holders = max(size - 1, 1) if placed == "idle" else size
    halves = ((0, 4), (4, 8))
    rest = ((0, 8),) * (ndim - min(ndim, 2))
    base = [(*box, *rest) for box in product(halves, repeat=min(ndim, 2))]
    if placed == "split" and size > 1:
        ranks: list[Any] = [
            tuple(sorted({i % size, (i + 1) % size})) for i in range(len(base))
        ]
    else:
        ranks = [i % holders for i in range(len(base))]
    mesh = AMRHierarchy(
        base_shape=(8,) * ndim,
        periodic=(periodic,) + (False,) * (ndim - 1),
        base_boxes=base,
        base_ranks=ranks,
        placement="balanced" if placed == "spread" else "all",
        refinement_ratio=ratio,
        comm=MPI.COMM_WORLD,
    )
    one, two = mesh.level_ratio(1), mesh.level_ratio(2)
    first = tuple((2 * r, 5 * r) for r in one)
    patches = [
        (1, first),
        (1, ((5 * one[0], 7 * one[0]), *first[1:])),
        # up to the middle of a base cell, where the levels have a cell face there
        (2, tuple((3 * r * s, 9 * r // 2 * s) for r, s in zip(one, two, strict=True))),
    ]
    for i, (level, box) in enumerate(patches):
        mesh.add_patch(level=level, box=box, ranks=(i + 1) % holders)
    return mesh


def ratio_mesh(ratio: Any, placed: str = "spread") -> AMRHierarchy:
    """`mesh_of` with one of `RATIOS`."""
    last = ratio if isinstance(ratio, tuple) else ratio[1]
    ndim = len(last) if isinstance(last, tuple) else 1
    return mesh_of(ndim, placed, ratio=ratio)


def names(name: str = "v") -> list[str]:
    """The scalar fields that stand for the components of ``name``."""
    return [f"{name}{c}" for c in range(COMPONENTS)]


def fill(mesh: AMRHierarchy, name: str, seed: int) -> None:
    """Random values of ``name`` and its scalar fields, halos included."""
    for number, patch in enumerate(mesh.patches):
        if patch.is_local:
            storage = patch.field(name).local_with_halos
            values = np.random.default_rng([seed, number]).normal(size=storage.shape)
            storage[...] = xp.asarray(values.astype(storage.dtype))
            for c, scalar in enumerate(names(name)):
                patch.field(scalar).local_with_halos[...] = storage[..., c]


def allocate(
    mesh: AMRHierarchy, name: str = "v", seed: int = 0, **options: Any
) -> None:
    """The field ``name`` and its scalar fields, with the same random values everywhere."""
    mesh.allocate_field(name, num_components=COMPONENTS, **options)
    for scalar in names(name):
        mesh.allocate_field(scalar, **options)
    fill(mesh, name, seed)


def assert_same(mesh: AMRHierarchy, name: str = "v") -> None:
    """Every component has the bits of its scalar field, in the halos too."""
    values = xp.to_numpy(mesh.storage(name).values)
    assert values.ndim == 2 and values.shape[1] == COMPONENTS
    for c, scalar in enumerate(names(name)):
        expected = xp.to_numpy(mesh.storage(scalar).values)[:, 0]
        np.testing.assert_array_equal(values[:, c], expected, err_msg=scalar)
        assert values.dtype == expected.dtype
    if MPI.COMM_WORLD.Get_size() == 1:
        assert values.size and np.unique(values).size > 1


def tags_of(mesh: AMRHierarchy) -> dict[int, np.ndarray]:
    """Tags that move the refined patches."""
    ndim = mesh.ndim
    coarse = np.zeros(mesh.level_shape(0), dtype=bool)
    coarse[(slice(1, 5),) * ndim] = True
    fine = np.zeros(mesh.level_shape(1), dtype=bool)
    fine[(slice(5, 8),) * ndim] = True
    return {0: coarse, 1: fine}


def _compare_markers(operation: str, mesh: AMRHierarchy) -> None:
    """`deposit` and `interpolate`, for every shape and with one call per patch."""
    rng = np.random.default_rng(5)
    points = list(rng.uniform(0.01, 0.99, (mesh.ndim, 300)))
    charge = rng.normal(size=(COMPONENTS, 300))
    owners = mesh.owner(*points, "v")
    assert np.array_equal(owners, mesh.owner(*points, "v0"))
    mine = owners == mesh.comm.Get_rank()
    points = [x[mine] for x in points]
    charge = charge[:, mine]
    if xp.is_gpu(mesh.storage("v").data):
        points, charge = [xp.asarray(x) for x in points], xp.asarray(charge)
    for degree, times, reset in [
        (1, None, True),
        (2, None, True),
        (3, None, True),
        (1, {}, True),
        (1, None, False),
    ]:
        if operation == "deposit":
            options: dict[str, Any] = {"splines": degree, "reset": reset}
            mesh.deposit(*points, charge, "v", times=times, **options)
            for c, name in enumerate(names()):
                mesh.deposit(*points, charge[c], name, times=times, **options)
            assert_same(mesh)
            for name in ("v", *names()):
                mesh.accumulate_halos(name)
            assert_same(mesh)
        else:
            found = mesh.interpolate(*points, "v", splines=degree, times=times)
            assert found.shape == charge.shape
            for c, name in enumerate(names()):
                one = mesh.interpolate(*points, name, splines=degree, times=times)
                assert np.array_equal(xp.to_numpy(found[c]), xp.to_numpy(one))


def compare(operation: str, mesh: AMRHierarchy, centering: str, **options: Any) -> None:
    """Run ``operation`` on a field with components and on scalar ones, and compare."""
    allocate(mesh, centering=centering, **{"halo": 2, **options})
    both = ["v", *names()]
    if operation == "halo-below":
        allocate(mesh, "w", seed=1, centering=centering, **{"halo": 2, **options})
    elif operation in ("deposit", "interpolate"):
        _compare_markers(operation, mesh)
        return
    kinds = ("restrict", "accumulate", *(("halo",) if options.get("halo", 2) else ()))
    moves = operation.startswith(kinds) and mesh.comm.Get_size() == 1
    for turn in range(3):  # the plans of the first calls are kept for the later ones
        before = mesh.storage("v").data.copy()
        for i, name in enumerate(both):
            if operation == "halo":
                mesh.exchange_halos(name)
            elif operation == "halo-level":
                mesh.exchange_halos(name, level=1)
            elif operation == "halo-quadratic":
                mesh.exchange_halos(name, interpolation="quadratic")
            elif operation == "halo-below":
                mesh.exchange_halos(name, below=["w", *names("w")][i])
            elif operation == "restrict":
                mesh.restrict(name)
            elif operation == "restrict-level":
                mesh.restrict(name, level=1)
            elif operation == "accumulate":
                mesh.accumulate_halos(name)
        if operation == "integral":
            found = mesh.integral("v")
            assert isinstance(found, np.ndarray)
            assert found.tolist() == [mesh.integral(name) for name in names()]
        elif operation in ("regrid", "rebalance"):
            new = (
                mesh.regrid(tags_of(mesh))
                if operation == "regrid"
                else mesh.rebalance()
            )
            assert new.num_components("v") == COMPONENTS
            assert_same(new)
            # and the new one's fields are usable
            for name in both:
                new.exchange_halos(name)
            assert_same(new)
        assert_same(mesh)
        assert not moves or bool((before != mesh.storage("v").data).any())
        fill(mesh, "v", 10 + turn)


class CountingComm:
    """MPI's world with the messages of its exchanges counted."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def __getattr__(self, name: str) -> Any:
        found = getattr(MPI.COMM_WORLD, name)
        if name in ("Get_rank", "Get_size", "Split", "Create", "Create_group", "group"):
            return found
        if not callable(found):
            return found

        def counted(*args: Any, **kwargs: Any) -> Any:
            messages = 1
            if name in ("Alltoallv", "Ialltoallv"):
                counts = np.asarray(args[0][1])
                messages = int(np.count_nonzero(counts))
            self.calls.append((name, messages))
            return found(*args, **kwargs)

        return counted


def check_message_count(centering: str, ndim: int) -> None:
    """A halo exchange of three components sends the messages of one scalar field."""
    comm: Any = CountingComm()
    mesh = AMRHierarchy(
        base_shape=(8,) * ndim,
        base_boxes=[
            ((0, 4),) + ((0, 8),) * (ndim - 1),
            ((4, 8),) + ((0, 8),) * (ndim - 1),
        ],
        base_ranks=[0, 1],
        placement="balanced",
        comm=comm,
    )
    mesh.add_patch(level=1, box=((4, 12),) * ndim, ranks=MPI.COMM_WORLD.Get_size() - 1)
    allocate(mesh, centering=centering, halo=1)
    sent = {}
    for name in ("v", *names()):
        mesh.exchange_halos(name)  # builds the plan
        comm.calls.clear()
        mesh.exchange_halos(name)
        sent[name] = list(comm.calls)
    assert all(sent["v"] == sent[name] for name in names())
    total = MPI.COMM_WORLD.allreduce(sum(n for _, n in sent["v"]))
    assert total > 0, "nothing was counted"
    assert_same(mesh)


def storages(mesh: AMRHierarchy) -> Iterator[str]:
    """Check the operations on storages that are registered nowhere; yield what was done."""
    allocate(mesh, centering="node", halo=1)
    held = mesh.storage("v")
    copy = held.like(held.values.copy())
    before = (len(mesh._flats), set(mesh.field_names))
    for call in ("exchange_halos", "restrict", "accumulate_halos"):
        getattr(mesh, call)(copy)
        getattr(mesh, call)("v")
        assert np.array_equal(copy.values, held.values), call
        yield call
    assert np.array_equal(mesh.integral(copy), mesh.integral("v"))
    assert (len(mesh._flats), set(mesh.field_names)) == before


def device() -> None:
    """The cases on CuPy arrays, where this process runs (one rank, the fake CuPy too)."""
    for operation, ndim, centering in CASES:
        for dtype in (np.float64, np.float32):
            mesh = mesh_of(ndim)
            compare(operation, mesh, centering, dtype=dtype)
            assert xp.is_gpu(mesh.storage("v").data)
    for operation, ratio, centering in RATIO_CASES:
        compare(operation, ratio_mesh(ratio), centering)
    assert len(list(storages(mesh_of(2)))) == 3
    print(f"DEVICE_COMPONENTS_OK {len(CASES)}", flush=True)


def main() -> None:
    """Every case on the ranks of ``mpirun``; ``MPI_JOB_OK`` on rank 0 at the end."""
    size = MPI.COMM_WORLD.Get_size()
    try:
        for placed in ("spread", "split", "idle"):
            for operation, ndim, centering in CASES:
                mesh = mesh_of(ndim, placed)
                if placed == "idle" and MPI.COMM_WORLD.Get_rank() == size - 1:
                    assert not mesh.local_patches
                try:
                    compare(operation, mesh, centering)
                except Exception as error:
                    raise RuntimeError(
                        f"{placed} {operation} {ndim}D {centering}"
                    ) from error
            for operation, ratio, centering in RATIO_CASES:
                if ratio not in ((2, 1), RATIOS[-1]) or centering not in CENTERINGS[1]:
                    continue
                if placed != "spread" and operation == "regrid":
                    continue  # the new patches are thinner than the ranks are many
                try:
                    compare(operation, ratio_mesh(ratio, placed), centering)
                except Exception as error:
                    raise RuntimeError(
                        f"{placed} {operation} {ratio} {centering}"
                    ) from error
            assert len(list(storages(mesh_of(2, placed)))) == 3
            compare("regrid", mesh_of(2, placed), "cell", conservative=True)
            compare("halo", mesh_of(2, placed), "cell", dtype=np.float32)
        for centering, ndim in (("cell", 2), ("node", 2), ("x-edge", 3)):
            check_message_count(centering, ndim)
    except Exception:
        import traceback

        traceback.print_exc()
        MPI.COMM_WORLD.Abort(1)
    if MPI.COMM_WORLD.Get_rank() == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
