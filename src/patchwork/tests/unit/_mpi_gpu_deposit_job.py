"""Distributed node deposit, gather and accumulation on fake CuPy.

Run under ``mpirun -n N`` (N = 1, 2, 3). `deposit_and_gather`: rank 0 owns the only
patch; the other ranks have no local patches and still join the collectives.
`accumulation`: patches of two levels on every rank, the field against the host's
and the copies between host and device counted.
Prints ``MPI_GPU_JOB_OK`` when everything matches.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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


#: Per case: the hierarchy's arguments, the base boxes and the fine patches with their ranks.
LAST = SIZE - 1
CASES: dict[str, tuple[dict[str, Any], list, list]] = {
    "2d": (
        {"base_shape": (16, 12), "periodic": (False, True)},
        [((0, 8), (0, 12)), ((8, 16), (0, 12))],
        [
            (((4, 14), (0, 24)), 0),
            (((14, 24), (6, 18)), LAST),
            (((24, 30), (6, 12)), LAST),
        ],
    ),
    "3d": (
        {"base_shape": (8, 6, 6), "periodic": (False, True, True)},
        [((0, 4), (0, 6), (0, 6)), ((4, 8), (0, 6), (0, 6))],
        [
            (((2, 8), (0, 12), (2, 8)), LAST),
            (((8, 12), (2, 8), (2, 8)), 0),
            (((12, 14), (2, 8), (2, 8)), 0),
        ],
    ),
    "split": (  # a patch over all ranks
        {"base_shape": (16, 12), "periodic": (False, True)},
        [((0, 16), (0, 12))],
        [(((4, 14), (0, 24)), tuple(range(SIZE))), (((14, 24), (6, 18)), LAST)],
    ),
    "one": (  # only the periodic seam of a patch on rank 0
        {"base_shape": (8, 8), "periodic": (False, True)},
        [((0, 8), (0, 8))],
        [],
    ),
}


def build(case: str, dtype: Any) -> AMRHierarchy:
    """The hierarchy of ``case`` with the node field ``q``."""
    arguments, base, fine = CASES[case]
    ranks = {"split": [tuple(range(SIZE))], "one": [0]}.get(case, [0, LAST])
    mesh = AMRHierarchy(**arguments, base_boxes=base, base_ranks=ranks, comm=WORLD)
    for box, held in fine:
        mesh.add_patch(level=1, box=box, ranks=held)
    mesh.allocate_field("q", centering="node", halo=1, dtype=dtype)
    return mesh


def fill(mesh: AMRHierarchy, seed: int) -> None:
    """Different random values at every node this rank holds, halos too."""
    for number, patch in enumerate(mesh.patches):
        if patch.is_local:
            storage = patch.field("q").local_with_halos
            rng = np.random.default_rng([seed, RANK, number])
            storage[...] = xp.asarray(
                rng.normal(size=storage.shape).astype(storage.dtype)
            )


def fields(mesh: AMRHierarchy) -> list[np.ndarray]:
    return [xp.to_numpy(p.field("q").local).copy() for p in mesh.local_patches]


def total(values: list[np.ndarray]) -> float:
    return WORLD.allreduce(sum(float(v.sum(dtype=np.float64)) for v in values))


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


def accumulated(case: str, dtype: Any, device: bool) -> list[list[np.ndarray]]:
    """The field after each of two accumulations, and after one with a new patch."""
    mesh = build(case, dtype)
    held = [patch.field("q").local for patch in mesh.local_patches]
    assert all(xp.is_gpu(values) == device for values in held)
    results = []
    for seed in (1, 2):
        fill(mesh, seed)
        before = total(fields(mesh))
        with count_transfers() as counter, count_uploads(device) as uploads:
            mesh.accumulate_halos("q")
        results.append(fields(mesh))
        if device:
            plan = mesh._schedule("accumulate", "q", None)._device_plan[0]
            if case in ("2d", "3d"):  # charge moves within ranks and between them
                assert plan.num_local or RANK not in (0, LAST)
                assert WORLD.allreduce(plan.num_sent) > 0 or SIZE == 1
            if seed == 1:
                assert uploads  # the first call uploads its plan, and is counted
            if seed == 2 and case != "split":
                kinds = ("to_host", "to_device", "kernel_conversion", "fallback")
                moved = sum(e.nbytes or 0 for e in counter.events if e.kind in kinds)
                most = (plan.num_sent + plan.num_received) * np.dtype(dtype).itemsize
                assert moved <= most, (case, moved, most, counter.events)
                assert not uploads, (case, uploads)
        if case != "split":  # whole patches: nothing in the halos counts
            tolerance = 1e-12 if dtype == np.float64 else 1e-5
            assert abs(total(results[-1]) - before) <= tolerance * 1e3, case
    if case == "2d":
        mesh.add_patch(level=1, box=((0, 4), (4, 8)), ranks=LAST)
        fill(mesh, 3)
        mesh.accumulate_halos("q")
        results.append(fields(mesh))
    return results


def accumulation() -> None:
    """`accumulate_halos` on the device gives the host's field."""
    for case in CASES:
        for dtype, tolerance in ((np.float64, 1e-12), (np.float32, 1e-6)):
            host = accumulated(case, dtype, device=False)
            with (
                kernel_testing.fake_cupy_session(),
                xp.kernels.use_device_kernel_implementation("cuda"),
            ):
                xp.mpi.set_mpi_cuda_aware(False)
                device = accumulated(case, dtype, device=True)
            for a, b in zip(host, device, strict=True):
                for x, y in zip(a, b, strict=True):
                    assert y.dtype == dtype
                    scale = max(float(np.abs(x).max(initial=0.0)), 1.0)
                    np.testing.assert_allclose(
                        y, x, rtol=0, atol=tolerance * scale, err_msg=case
                    )


if __name__ == "__main__":
    accumulation()
    with (
        kernel_testing.fake_cupy_session(),
        xp.kernels.use_device_kernel_implementation("cuda"),
    ):
        xp.mpi.set_mpi_cuda_aware(False)
        deposit_and_gather()
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_GPU_JOB_OK", flush=True)
