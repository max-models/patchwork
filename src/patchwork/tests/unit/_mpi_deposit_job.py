"""Fused distributed deposit and gather: one kernel, sparse neighbours, exact charge.

Run under ``mpirun -n N`` (N = 1 to 4). Every rank owns markers and patches on
single ranks; after a warm-up the job records the collectives of one deposit,
one halo accumulation and one gather, checks that the fused kernels run once
per rank, that no dense allgather or all-to-all moves fields or markers, and
that the composite charge and gather agree with the reference on one rank.
Prints ``MPI_JOB_OK`` on rank 0 when every check passes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, CompositeNodes
from patchwork.mesh.accumulate import Accumulation

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()

#: Collectives that move data on every rank (forbidden in a deposited step).
DENSE = {
    "allgather",
    "allgatherv",
    "Allgather",
    "Allgatherv",
    "alltoall",
    "alltoallv",
    "Alltoall",
    "Alltoallv",
}


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


class Recorder:
    """A communicator that records the name and payload size of every call."""

    QUIET = ("Get_rank", "Get_size", "Free")

    def __init__(self, comm: Any) -> None:
        self._comm = comm
        self.calls: list[str] = []
        self.payloads: list[int] = []

    @staticmethod
    def _entries(value: Any) -> int:
        if isinstance(value, np.ndarray):
            return int(value.size)
        if isinstance(value, (list, tuple)):
            return sum(Recorder._entries(item) for item in value)
        return 1

    def clear(self) -> None:
        """Forget the calls of the warm-up."""
        self.calls.clear()
        self.payloads.clear()

    def summary(self) -> list[str]:
        """The calls as ``name:entries``."""
        return [
            f"{name}:{n}" for name, n in zip(self.calls, self.payloads, strict=True)
        ]

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._comm, name)
        if not callable(attribute) or name in self.QUIET:
            return attribute

        def recorded(*args: Any, **kwargs: Any) -> Any:
            self.calls.append(name)
            self.payloads.append(self._entries(args[:2]))
            result = attribute(*args, **kwargs)
            if name == "Create_dist_graph_adjacent":
                result = Recorder(result)
                result.calls, result.payloads = self.calls, self.payloads
            return result

        return recorded


def hierarchy(comm: Any) -> AMRHierarchy:
    """A small refined hierarchy with one box per rank and a central fine patch."""
    boxes = [
        ((0, 4), (0, 4)),
        ((4, 8), (0, 4)),
        ((0, 4), (4, 8)),
        ((4, 8), (4, 8)),
    ]
    ranks = [i % SIZE for i in range(len(boxes))]
    mesh = AMRHierarchy(
        base_shape=(8, 8),
        periodic=(False, True),
        base_boxes=boxes,
        base_ranks=ranks,
        comm=comm,
    )
    mesh.add_patch(level=1, box=((4, 12), (4, 12)), ranks=SIZE - 1)
    mesh.allocate_field("rho", centering="node", halo=1)
    return mesh


def main() -> None:
    """Deposit, accumulate and gather once on every rank; print ``MPI_JOB_OK``."""
    comm = Recorder(WORLD)
    mesh = hierarchy(comm)
    rng = np.random.default_rng(41)
    x = rng.uniform(1e-6, 1.0 - 1e-6, 400)
    y = rng.uniform(1e-6, 1.0 - 1e-6, 400)
    q = rng.normal(1.0, 0.5, x.size)
    owners = mesh.owner(x, y, "rho")
    mine = owners == RANK
    check(int(mine.sum()) > 0, "every rank must own markers")
    px, py, pq = x[mine], y[mine], q[mine]
    nodes = CompositeNodes(mesh)
    expected = nodes.deposit(np.array([x, y]), q)

    # warm up the schedules, the flat field and the neighbour graph
    mesh.deposit(px, py, pq, "rho")
    mesh.accumulate_halos("rho")
    mesh.exchange_halos("rho")
    mesh.interpolate(px, py, "rho")

    # count the fused kernels and the accumulation of one step
    import patchwork.kernels.gather_patches_2d as gather_patches
    import patchwork.kernels.scatter_patches_2d as scatter_patches

    counts = {"scatter": 0, "gather": 0, "accumulate": 0}
    scatter_original = scatter_patches.kernel
    gather_original = gather_patches.kernel
    accumulate_original = Accumulation.execute

    def scatter_wrapper(*args: Any, **kwargs: Any) -> Any:
        counts["scatter"] += 1
        return scatter_original(*args, **kwargs)

    def gather_wrapper(*args: Any, **kwargs: Any) -> Any:
        counts["gather"] += 1
        return gather_original(*args, **kwargs)

    def accumulate_wrapper(self: Accumulation) -> None:
        counts["accumulate"] += 1
        return accumulate_original(self)

    scatter_patches.kernel = scatter_wrapper
    gather_patches.kernel = gather_wrapper
    Accumulation.execute = accumulate_wrapper

    comm.clear()
    counts["scatter"] = 0
    mesh.deposit(px, py, pq, "rho")
    deposit_calls = comm.summary()
    comm.clear()
    mesh.accumulate_halos("rho")
    accumulate_calls = comm.summary()
    comm.clear()
    counts["gather"] = 0
    mesh.exchange_halos("rho")
    gathered = mesh.interpolate(px, py, "rho")
    gather_calls = comm.summary()

    check(counts["scatter"] == 1, f"one fused deposit call, got {counts['scatter']}")
    check(
        counts["accumulate"] == 1, f"one accumulation call, got {counts['accumulate']}"
    )
    check(counts["gather"] == 1, f"one fused gather call, got {counts['gather']}")
    for name, calls in (
        ("deposit", deposit_calls),
        ("accumulate", accumulate_calls),
        ("gather", gather_calls),
    ):
        for entry in calls:
            collective = entry.split(":", 1)[0]
            check(
                collective not in DENSE,
                f"{name} used a dense collective {entry}: {calls}",
            )
            check(
                collective != "Create_dist_graph_adjacent",
                f"{name} created a neighbour graph after warm-up: {calls}",
            )
    if SIZE > 1:
        check(
            any(
                entry.startswith(("Allreduce", "allreduce")) for entry in deposit_calls
            ),
            f"deposit has no status check: {deposit_calls}",
        )
        check(
            any(entry.startswith("Neighbor_alltoallv") for entry in accumulate_calls),
            f"accumulate moved no neighbour rows: {accumulate_calls}",
        )

    # the deposited charge and the gathered values are the composite ones
    deposited = nodes.from_patches("rho")
    np.testing.assert_allclose(deposited, expected, rtol=1e-13, atol=1e-13)
    check(
        abs(float(deposited.sum()) - float(q.sum())) <= 1e-10 * np.abs(q).sum(),
        "the deposited charge is not exact",
    )
    values = np.random.default_rng(43).normal(size=nodes.num_nodes)
    nodes.to_patches(values, "rho")
    mesh.exchange_halos("rho")
    gathered = mesh.interpolate(px, py, "rho")
    expected_gather = nodes.evaluation(np.array([px, py])) @ values
    np.testing.assert_allclose(gathered, expected_gather, rtol=1e-13, atol=1e-13)

    # the accumulation plan moves only the shared-node rows, not fields or markers
    schedule = mesh._schedules[("accumulate", "rho")]
    plan = schedule._distributed_plan_cpu()
    rows, neighbours = plan[4], plan[6]
    local_moves = int(plan[1].size)
    remote_rows = int(rows.shape[0])
    remote_bytes = int(rows.nbytes)
    check(rows.dtype == np.float64, f"remote rows dtype is {rows.dtype}")
    check(
        rows.shape == (remote_rows, mesh.ndim + 2),
        f"remote rows shape is {rows.shape}",
    )
    check(
        remote_bytes == remote_rows * (mesh.ndim + 2) * 8,
        f"remote bytes {remote_bytes} do not match {remote_rows} rows",
    )
    print(
        f"[rank {RANK}] deposit={deposit_calls} accumulate={accumulate_calls} "
        f"gather={gather_calls} neighbours={neighbours} "
        f"local_moves={local_moves} remote_rows={remote_rows} "
        f"remote_bytes={remote_bytes}",
        flush=True,
    )
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
