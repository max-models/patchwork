"""Distributed node deposit, gather and accumulation on fake CuPy.

Run under ``mpirun -n N`` (N = 1, 2, 3). `deposit_and_gather`: rank 0 owns the only
patch; the other ranks have no local patches and still join the collectives.
`accumulation`: patches of two levels on every rank, the field against the host's
and the copies between host and device counted. `exchange`: the halo fill and the
restriction against the host's. `markers`: deposit and gather with patches of two levels
on every rank, and a marker on a wrong rank.
Prints ``MPI_GPU_JOB_OK`` when everything matches.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from typing import Any

import cunumpy as xp
import numpy as np
from cunumpy import kernel_testing
from cunumpy.profiling import count_transfers
from maybempi import MPI

from patchwork import AMRHierarchy
from patchwork.spaces.nodes import CompositeNodes

WORLD = MPI.COMM_WORLD
RANK = WORLD.Get_rank()
SIZE = WORLD.Get_size()


def deposit_and_gather() -> None:
    """One patch on rank 0, the composite charge and the gather."""
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        periodic=(False, True),
        base_boxes=[((0, 8), (0, 8))],
        base_ranks=[0],
        comm=WORLD,
    )
    mesh.allocate_field("q", centering="node", halo=1)
    rng = np.random.default_rng(7)
    x = rng.uniform(0.01, 0.99, 300)
    y = rng.uniform(0.01, 0.99, 300)
    q = rng.normal(size=300)
    mine = mesh.owner(x, y, "q") == RANK
    lx, ly, lq = x[mine], y[mine], q[mine]
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)
    mesh.deposit(xp.asarray(lx), xp.asarray(ly), xp.asarray(lq), "q")
    mesh.accumulate_halos("q")
    deposited = xp.to_numpy(nodes.from_patches("q"))
    np.testing.assert_allclose(deposited, expected, rtol=1e-12, atol=1e-12)
    assert abs(float(deposited.sum()) - float(q.sum())) <= 1e-10 * np.abs(q).sum()
    values = rng.normal(size=nodes.num_nodes)
    nodes.to_patches(values, "q")
    mesh.exchange_halos("q")
    found = xp.to_numpy(mesh.interpolate(xp.asarray(lx), xp.asarray(ly), "q"))
    if lx.size:
        expected_gather = nodes.evaluation(np.array([lx, ly])) @ values
        np.testing.assert_allclose(found, expected_gather, rtol=1e-12, atol=1e-12)
    else:
        assert found.shape == (0,)


LAST = SIZE - 1
MIDDLE = SIZE // 2 if SIZE > 2 else 0
EVERY = tuple(range(SIZE))
#: Per case: the hierarchy's arguments, and the fine patches with their ranks.
CASES: dict[str, tuple[dict[str, Any], list]] = {
    "2d": (
        {"base_shape": (16, 12), "periodic": (False, True)},
        [
            (((4, 14), (0, 24)), 0),
            (((14, 24), (6, 18)), LAST),
            (((24, 30), (6, 12)), MIDDLE),
        ],
    ),
    "3d": (
        {"base_shape": (8, 6, 6), "periodic": (False, True, True)},
        [
            (((2, 8), (0, 12), (2, 8)), LAST),
            (((8, 12), (2, 8), (2, 8)), 0),
            (((12, 14), (2, 8), (2, 8)), MIDDLE),
        ],
    ),
    "split": (  # patches over all ranks
        {"base_shape": (16, 12), "periodic": (False, True)},
        [(((4, 14), (0, 24)), EVERY), (((14, 24), (6, 18)), LAST)],
    ),
    "one": (  # only the periodic seam of a patch on rank 0
        {"base_shape": (8, 8), "periodic": (False, True)},
        [],
    ),
}


def build(case: str, dtype: Any, centering: str, open_box: bool = False) -> Any:
    """The hierarchy of ``case`` with the field ``q``; ``open_box``: no periodic axis."""
    arguments, fine = CASES[case]
    shape = arguments["base_shape"]
    if open_box:
        arguments = {"base_shape": shape}
    if case in ("split", "one"):
        cuts, ranks = [0, shape[0]], [EVERY if case == "split" else 0]
    else:  # a slab of the base on every rank
        slabs = max(SIZE, 2)
        cuts = [k * shape[0] // slabs for k in range(slabs + 1)]
        ranks = [k % SIZE for k in range(slabs)]
    rest = tuple((0, n) for n in shape[1:])
    base = [((a, b), *rest) for a, b in pairwise(cuts)]
    mesh = AMRHierarchy(**arguments, base_boxes=base, base_ranks=ranks, comm=WORLD)
    for box, held in fine:
        mesh.add_patch(level=1, box=box, ranks=held)
    mesh.allocate_field("q", centering=centering, halo=1, dtype=dtype)
    if case in ("2d", "3d"):
        assert {patch.level for patch in mesh.local_patches} == {0, 1}
    return mesh


def fill(mesh: AMRHierarchy, seed: int) -> None:
    """Different random values at every node this rank holds, halos too."""
    for number, patch in enumerate(mesh.patches):
        if patch.is_local:
            storage = patch.field("q").local_with_halos
            rng = np.random.default_rng([seed, RANK, number])
            values = rng.normal(size=storage.shape).astype(storage.dtype)
            storage[...] = xp.to_cupy(values) if xp.is_gpu(storage) else values


def fields(mesh: AMRHierarchy) -> list[np.ndarray]:
    """The storage of every local patch, with its halos."""
    return [
        xp.to_numpy(p.field("q").local_with_halos).copy() for p in mesh.local_patches
    ]


def markers(case: str, device: bool) -> list[np.ndarray]:
    """Deposit and gather of this rank's markers in ``case``; one on a wrong rank raises."""
    mesh = build(case, np.float64, "node")
    rng = np.random.default_rng(11)
    x = rng.uniform(0.0, 1.0, (mesh.ndim, 600))
    x[:, :4] = 0.0, 1.0, 0.5, 0.25
    q = rng.normal(size=600)
    owner = mesh.owner(*x, name="q")
    mine = owner == RANK
    move = xp.to_cupy if device else np.asarray
    here = move(np.ascontiguousarray(x[:, mine]))
    mesh.deposit(*here, move(q[mine]), "q")
    results = fields(mesh)
    fill(mesh, 4)
    results.append(xp.to_numpy(mesh.interpolate(*here, "q")))
    if SIZE > 1:  # rank 0 gives a marker of the last rank: all ranks must see it
        wrong = mine.copy()
        if RANK == 0:
            wrong[np.flatnonzero(owner == owner.max())[0]] = True
        there = move(np.ascontiguousarray(x[:, wrong]))
        for call in (
            lambda: mesh.deposit(*there, move(q[wrong]), "q"),
            lambda: mesh.interpolate(*there, "q"),
        ):
            try:
                call()
            except ValueError as error:
                assert "rank that owns them" in str(error)
            else:
                raise AssertionError("a marker on a wrong rank was taken")
    return results


def compare(host: list, device: list, dtype: Any, tolerance: float, what: Any) -> None:
    for a, b in zip(host, device, strict=True):
        for x, y in zip(a, b, strict=True):
            assert y.dtype == dtype
            scale = max(float(np.abs(x).max(initial=0.0)), 1.0)
            np.testing.assert_allclose(
                y, x, rtol=0, atol=tolerance * scale, err_msg=str(what)
            )


@contextmanager
def on_device() -> Iterator[None]:
    with (
        kernel_testing.fake_cupy_session(),
        xp.kernels.use_device_kernel_implementation("cuda"),
    ):
        xp.mpi.set_mpi_cuda_aware(False)
        yield


def markers_on_the_device() -> None:
    """The one-pass deposit and gather on the device give the host's values."""
    for case in ("2d", "3d", "split"):
        host = markers(case, False)
        with on_device():
            device = markers(case, True)
        compare([host], [device], np.float64, 1e-12, (case, "markers"))


def charge(mesh: AMRHierarchy) -> tuple[float, float]:
    """The sum of the field and of its absolute values, without the halos."""
    values = [xp.to_numpy(p.field("q").local) for p in mesh.local_patches]
    here = [sum(float(f(v).sum(dtype=float)) for v in values) for f in (np.array, abs)]
    return WORLD.allreduce(here[0]), WORLD.allreduce(here[1])


@contextmanager
def count_uploads(device: bool) -> Iterator[list[int]]:
    """The bytes of the NumPy arrays given to ``cupy.asarray``, which cunumpy does not count."""
    uploads: list[int] = []
    if not device:
        yield uploads
        return
    import cupy

    upload = cupy.asarray

    def counted(a: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(a, np.ndarray):
            uploads.append(a.nbytes)
        return upload(a, *args, **kwargs)

    cupy.asarray = counted
    try:
        yield uploads
    finally:
        cupy.asarray = upload


def accumulated(
    case: str, dtype: Any, device: bool, active: str
) -> list[list[np.ndarray]]:
    """The field after each of two accumulations, and after one with a new patch.

    ``active`` is the backend selected while the fields are accumulated.
    """
    mesh = build(case, dtype, "node")
    held = [patch.field("q").local for patch in mesh.local_patches]
    assert all(xp.is_gpu(values) == device for values in held)
    results = []
    for seed in (1, 2):
        fill(mesh, seed)
        before, scale = charge(mesh)
        with (
            xp.use_backend(active),
            count_transfers() as counter,
            count_uploads(device) as uploads,
        ):
            mesh.accumulate_halos("q")
        results.append(fields(mesh))
        if device:
            plan = mesh._schedule("accumulate", "q", None)._device_plan[0]
            if case in ("2d", "3d"):  # charge moves within every rank and between them
                assert plan.num_local
                assert plan.num_sent + plan.num_received or SIZE == 1
            if seed == 1:
                assert uploads  # the first call uploads its plan, and is counted
            if seed == 2 and case != "split":
                kinds = ("to_host", "to_device", "kernel_conversion", "fallback")
                moved = sum(e.nbytes or 0 for e in counter.events if e.kind in kinds)
                most = (plan.num_sent + plan.num_received) * np.dtype(dtype).itemsize
                assert moved <= most, (case, moved, most, counter.events)
                assert not uploads, (case, uploads)
        if case != "split":  # whole patches: nothing in the halos counts
            tolerance = 1e-12 if dtype == np.float64 else 1e-6
            assert abs(charge(mesh)[0] - before) <= tolerance * scale, case
    if case == "2d":
        mesh.add_patch(level=1, box=((0, 4), (4, 8)), ranks=LAST)
        fill(mesh, 3)
        mesh.accumulate_halos("q")
        results.append(fields(mesh))
    return results


def exchanged(case: str, open_box: bool) -> list[list[np.ndarray]]:
    """The field after each of two restrictions and halo fills."""
    mesh = build(case, np.float64, "cell", open_box)
    if xp.get_backend() == "cupy":
        # only host arrays are sent without packing: real CuPy refuses the comparison
        # of its indices with NumPy ones that finds such a send
        for _, plan, *_ in mesh._restrict_schedule("q")._steps:
            assert getattr(plan, "_send_direct", None) is None
    results = []
    for seed in (1, 2):
        fill(mesh, seed)
        mesh.restrict("q")
        mesh.exchange_halos("q")
        results.append(fields(mesh))
    return results


def accumulation() -> None:
    """`accumulate_halos` on the device gives the host's field."""
    for case in CASES:
        for dtype, tolerance in ((np.float64, 1e-12), (np.float32, 1e-6)):
            host = accumulated(case, dtype, False, "numpy")
            for active in ("cupy", "numpy"):
                with on_device():
                    device = accumulated(case, dtype, True, active)
                compare(host, device, dtype, tolerance, (case, active))
            with on_device(), xp.use_backend("numpy"):  # host fields, CuPy active
                again = accumulated(case, dtype, False, "cupy")
            compare(host, again, dtype, tolerance, (case, "host fields"))


def exchange() -> None:
    """The halo fill and the restriction on the device give the host's field."""
    for case in ("2d", "3d", "split"):
        for open_box in (False, True):
            host = exchanged(case, open_box)
            with on_device():
                device = exchanged(case, open_box)
            compare(host, device, np.float64, 1e-12, (case, open_box))


if __name__ == "__main__":
    accumulation()
    exchange()
    markers_on_the_device()
    with on_device():
        deposit_and_gather()
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_GPU_JOB_OK", flush=True)
