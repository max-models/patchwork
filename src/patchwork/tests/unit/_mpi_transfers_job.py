"""Deposits, fetches and sums on the nodes of a rank's own patches: run under ``mpirun -n N``.

`DistributedNodes` must do on every rank what `CompositeNodes` does on one, compared by
lattice point, and never build a `CompositeNodes` (`no_whole_nodes`): `deposit`,
`deposit_owned`, `evaluation`, `reduction`, `fetch`, `node_sum` and `nodes_of_patches`, on

- the refined meshes of ``_mpi_owned_job.py``, some with hanging nodes that hang from
  hanging ones on another rank, with a periodic axis, and on fewer ranks than there are;
- a mesh with a gap and points on its walls, a periodic axis one cell wide, a patch over a
  whole period, refinement ratios 3 and 4;
- points on every node, outside the domain, periods away, not finite, on cells of other
  ranks; ranks without points; more points than charges; points on the GPU.

An error on one rank is raised on all. Prints ``MPI_JOB_OK`` on rank 0 if all checks pass; a
failed check aborts the job.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import Any
from unittest import mock

import cunumpy as xp
import numpy as np
from cunumpy import kernel_testing
from maybempi import MPI

from patchwork import AMRHierarchy, CompositeNodes
from patchwork.spaces import distributed_nodes
from patchwork.spaces.distributed_nodes import DistributedNodes
from patchwork.tests.unit._mpi_local_setup_job import no_whole_nodes
from patchwork.tests.unit._mpi_owned_job import (
    LAYOUTS,
    RANK,
    SIZE,
    WORLD,
    Recorder,
    _boxes,
    _mesh,
    _node_order,
    check,
)


def _built(
    shape: tuple[int, ...],
    boxes: list[tuple],
    patches: list[tuple],
    comm: Any,
    **options: Any,
) -> AMRHierarchy:
    """A mesh whose base boxes and patches go round the ranks, the last rank first."""
    size = comm.Get_size()
    mesh = AMRHierarchy(
        base_shape=shape,
        base_boxes=boxes,
        base_ranks=[size - 1 - k % size for k in range(len(boxes))],
        comm=comm,
        **options,
    )
    for k, (level, box) in enumerate(patches):
        mesh.add_patch(level=level, box=box, ranks=k % size)
    return mesh


#: Meshes that `LAYOUTS` lacks: the base shape, its boxes, the patches and the options.
SHAPES: dict[str, tuple] = {
    # the box ((8, 12), (4, 12)) is missing
    "gap": (
        (16, 16),
        [
            ((0, 8), (0, 16)),
            ((8, 12), (0, 4)),
            ((8, 12), (12, 16)),
            ((12, 16), (0, 16)),
        ],
        [(1, ((8, 16), (4, 20))), (1, ((24, 32), (8, 16)))],
        {"periodic": (False, True)},
    ),
    # an L: far beyond its upper x face is next to the missing corner
    "ell": (
        (16, 16),
        [((0, 8), (0, 16)), ((8, 16), (8, 16))],
        [(1, ((8, 16), (12, 24))), (1, ((16, 24), (16, 24)))],
        {},
    ),
    "thin": (
        (16, 1),
        _boxes((16, 1), 4),
        [(1, ((4, 12), (0, 2)))],
        {"periodic": (True, True)},
    ),
    "around": (
        (8, 8),
        _boxes((8, 8), 4),
        [(1, ((0, 16), (4, 12)))],
        {"periodic": (True, False)},
    ),
    "ratio 3": (
        (9, 6),
        _boxes((9, 6), 3),
        [(1, ((3, 15), (3, 12))), (2, ((18, 36), (18, 27)))],
        {"refinement_ratio": 3, "periodic": (True, False)},
    ),
    "ratio 4": (
        (8, 8),
        _boxes((8, 8), 4),
        [(1, ((0, 16), (8, 24)))],
        {"refinement_ratio": 4, "periodic": (True, True)},
    ),
}


def _points(serial: CompositeNodes) -> np.ndarray:
    """Points ``(ndim, k)``: random ones, one on every node, and those that need a rule."""
    ndim = serial.ndim
    rng = np.random.default_rng(3 + ndim)
    random = rng.uniform(-0.1, 1.1, (ndim, 600))
    far = rng.uniform(-3.0, 4.0, (ndim, 40))
    odd = np.full((ndim, 5), 0.4)
    # not on a periodic axis: the CUDA deposit wraps 1e250 wrongly, of `CompositeNodes` too
    beyond = 0.4 if serial.hierarchy.periodic[0] else 1e250
    odd[0] = np.nan, np.inf, -np.inf, 1e301, beyond
    corners = np.array([[0.0, 1.0]] * ndim)
    return np.hstack((random, far, odd, corners, serial.coordinates.T))


def _worst(difference: Any) -> float:
    """The largest magnitude over the ranks."""
    here = abs(difference).max() if difference.shape[0] and difference.size else 0.0
    return float(WORLD.allreduce(float(here), op=MPI.MAX))


def transfers(
    what: str, nodes: DistributedNodes, serial: CompositeNodes, order: np.ndarray
) -> None:
    """`fetch` and `node_sum` of nodes anywhere, some hanging and some named twice."""
    field = np.random.default_rng(7).normal(size=nodes.num_nodes)
    continuous = nodes.reduction @ field
    rng = np.random.default_rng(100 + RANK)
    hanging = np.flatnonzero(nodes.hanging)
    wanted = rng.integers(0, nodes.num_nodes, 30 + RANK)
    wanted = np.concatenate((wanted, hanging[RANK::2], wanted[:3]))
    fetch = nodes.fetch(wanted)
    values = fetch(field[nodes.owned])
    check(_worst(values - continuous[wanted]) <= 1e-13, f"{what}: fetch")
    check(not nodes.hanging[fetch.needed].any(), f"{what}: a hanging node is fetched")
    # nothing wanted on one rank only
    none = nodes.fetch(wanted if RANK else [])
    check(
        none(field[nodes.owned]).size == (wanted.size if RANK else 0), f"{what}: none"
    )

    support = np.unique(np.concatenate((wanted, nodes.global_ids)))[::-1]
    if RANK == SIZE - 1 and SIZE > 1:
        support = support[:0]
    part = rng.normal(size=support.size)
    whole = np.zeros(nodes.num_nodes)
    whole[support] = part
    whole = WORLD.allreduce(whole)
    plan = nodes.node_sum(support)
    check(_worst(plan(part) - whole[support]) <= 1e-13, f"{what}: node_sum")
    to_owned = (nodes.reduction.T @ whole)[nodes.owned]
    check(_worst(plan.to_owned(part) - to_owned) <= 1e-12, f"{what}: node_sum.to_owned")
    check(
        np.array_equal(serial.hanging[order], nodes.hanging),
        f"{what}: the hanging nodes",
    )


def patches_at_once(
    what: str, nodes: DistributedNodes, serial: CompositeNodes, order: np.ndarray
) -> None:
    """`nodes_of_patches` of other numbers of patches on every rank, none on the last one."""
    patches = nodes.hierarchy.patches
    theirs = {(p.level, p.box): p for p in serial.hierarchy.patches}
    mine = [*patches[RANK:], *patches[:1]]  # one of them twice on rank 0
    if SIZE > 1 and RANK == SIZE - 1:
        mine = []
    found = nodes.nodes_of_patches(mine)
    check(len(found) == len(mine), f"{what}: an array per patch")
    for patch, numbers in zip(mine, found, strict=True):
        expected = serial.patch_nodes(theirs[patch.level, patch.box])
        check(
            np.array_equal(order[numbers], expected),
            f"{what}: the nodes of {patch.level}, {patch.box}",
        )
        check(not numbers.flags.writeable, f"{what}: read-only numbers")
    numbers = nodes.patch_nodes(patches[-1])
    expected = serial.patch_nodes(theirs[patches[-1].level, patches[-1].box])
    check(np.array_equal(order[numbers], expected), f"{what}: the nodes of one patch")


def methods(what: str, build: Callable[[Any], AMRHierarchy]) -> None:
    """Every method on the mesh ``build(WORLD)`` against one rank with all points."""
    serial = CompositeNodes(build(MPI.COMM_SELF))
    points = _points(serial)
    rng = np.random.default_rng(5)
    charges = rng.normal(0.5, 1.0, points.shape[1])
    places = np.empty(charges.size, dtype=np.int64)
    raw = serial.deposit(points, charges, patches=places)
    reduced = serial.reduction.T @ raw
    scale = np.abs(raw).max()
    recorder = Recorder(WORLD)
    with no_whole_nodes():
        nodes = DistributedNodes(build(recorder))
        order = _node_order(nodes, serial)
        same = nodes.reduction - serial.reduction.tocsr()[order][:, order]
        check(_worst(same) <= 1e-14, f"{what}: the reduction")

        # points anywhere, so also on the cells of other ranks; the last rank has none
        mine = np.arange(RANK, charges.size, max(SIZE - 1, 1))
        mine = mine[:0] if SIZE > 1 and RANK == SIZE - 1 else mine
        found = xp.empty(mine.size, dtype=np.int64)
        here, value = xp.asarray(points[:, mine]), xp.asarray(charges[mine])
        # finite spacings that are no powers of two may round a point on a coarse-fine
        # line into the other cell: the same charge once the hanging nodes give theirs
        exact = nodes.hierarchy.refinement_ratio != 3
        charge = nodes.deposit(here, value, patches=found)
        check(xp.is_gpu(charge) == xp.is_gpu(here), f"{what}: the array of the deposit")
        total = WORLD.allreduce(xp.to_numpy(charge))
        if exact:
            check(
                np.allclose(total, raw[order], rtol=0, atol=1e-12 * scale),
                f"{what}: deposit",
            )
            check(
                np.array_equal(xp.to_numpy(found), places[mine]),
                f"{what}: the patches of the points",
            )
        total = nodes.reduction.T @ total
        check(
            np.allclose(total, reduced[order], rtol=0, atol=1e-12 * scale),
            f"{what}: T^T of it",
        )
        owned = nodes.deposit_owned(here, value)
        check(
            _worst(owned - reduced[order[nodes.owned]]) <= 1e-12 * scale,
            f"{what}: deposit_owned",
        )
        # more columns than charges: the others are left out
        few = nodes.deposit_owned(xp.ascontiguousarray(here), value[: value.size // 2])
        half = WORLD.allgather(mine[: mine.size // 2])
        expected = np.zeros_like(charges)
        expected[np.concatenate(half)] = charges[np.concatenate(half)]
        expected = serial.reduction.T @ serial.deposit(points, expected)
        check(
            _worst(few - expected[order[nodes.owned]]) <= 1e-12 * scale,
            f"{what}: more points than charges",
        )

        with np.errstate(over="ignore", invalid="raise"):  # no huge position is cast
            some = np.where(np.isfinite(points[:, mine]), points[:, mine], 1e301)
            nodes.evaluation(some)
        matrix = nodes.evaluation(points[:, mine])
        # a point that is not finite has no value, as it deposits nothing
        finite = np.all(np.abs(points[:, mine]) < 1e300, axis=0)
        check(matrix[~finite].nnz == 0, f"{what}: evaluation off the numbers")
        expected = serial.evaluation(points[:, mine[finite]])[:, order]
        same = matrix[finite] - expected
        if exact:
            check(_worst(same) <= 1e-12, f"{what}: evaluation")
            check(matrix.nnz == expected.nnz, f"{what}: a node twice in a row")
        same = same @ nodes.reduction
        check(_worst(same) <= 1e-12, f"{what}: evaluation of a continuous field")

        # points on this rank's own cells: one exchange and two flags, no request
        inside = np.flatnonzero(nodes.cell_ranks == RANK)
        h = np.asarray(nodes.hierarchy.spacing(nodes.hierarchy.max_level))
        own = (nodes.cell_lower[inside] + 0.3 * nodes.cell_span[inside, None]) * h
        recorder.clear()
        nodes.deposit_owned(own.T, np.ones(inside.size))
        exchange = ["exchange"] if SIZE > 1 else []
        flags = ["allgather:1"] if SIZE > 1 else []
        check(
            recorder.summary() == [*flags, *exchange, "allreduce:1"],
            f"{what}: a deposit on the own cells communicates {recorder.summary()}",
        )
        transfers(what, nodes, serial, order)
        patches_at_once(what, nodes, serial, order)


def compare(what: str, build: Callable[[Any], AMRHierarchy]) -> None:
    """`methods` with a map of each level for the deposit, as on a large mesh, and with one."""
    with mock.patch.object(distributed_nodes, "_SHARED_MAP", 0):
        methods(f"{what}, a map per level", build)
    methods(what, build)


def errors() -> None:
    """A wrong argument on one rank is raised on all, and the nodes work afterwards."""
    nodes = DistributedNodes(_mesh("2", WORLD, SIZE))
    bad = SIZE - 1
    count = nodes.num_nodes
    ones = np.ones(4)
    points = np.full((2, 4), 0.3)
    other = _mesh("2", WORLD, SIZE)
    stranger = other.add_patch(level=1, box=((2, 6), (2, 6)), ranks=0)
    short = np.zeros(3, dtype=np.int64)

    def on_bad(wrong: Any, right: Any) -> Any:
        return wrong if RANK == bad else right

    calls: list[tuple[str, type, Callable[[], Any], str]] = [
        (
            "beyond",
            IndexError,
            lambda: nodes.fetch(on_bad([count], [0])),
            "is not one of",
        ),
        ("below", IndexError, lambda: nodes.fetch(on_bad([-1], [0])), "is not one of"),
        (
            "sum",
            IndexError,
            lambda: nodes.node_sum(on_bad([count], [])),
            "is not one of",
        ),
        ("twice", ValueError, lambda: nodes.node_sum(on_bad([1, 1], [1])), "twice"),
        (
            "charges",
            ValueError,
            lambda: nodes.deposit_owned(points, on_bad(np.ones(5), ones)),
            "5 charges",
        ),
        (
            "patches",
            ValueError,
            lambda: nodes.deposit(points, ones, patches=on_bad(short, None)),
            "int64 array of 4",
        ),
        (
            "axes",
            ValueError,
            lambda: nodes.evaluation(on_bad(np.zeros((3, 4)), points)),
            "2D mesh",
        ),
        (
            "a patch of another mesh",
            KeyError,
            lambda: nodes.nodes_of_patches(on_bad([stranger], [])),
            "(2, 6)",
        ),
    ]
    for what, kind, call, text in calls:
        expected = kind if RANK == bad else RuntimeError
        try:
            call()
        except expected as error:
            check(text in str(error), f"{what}: the message {error}")
        else:
            check(False, f"{what}: no error")
    owned = nodes.deposit_owned(points, ones)
    total = WORLD.allreduce(float(owned.sum()))
    check(abs(total - 4 * SIZE) < 1e-12, "the deposit after the errors")
    for size, plan in (
        (nodes.owned.size, nodes.fetch([0])),
        (2, nodes.node_sum([0, 1])),
    ):
        try:
            plan(np.zeros(size + 1))
        except ValueError as error:
            check("expected the values" in str(error), f"the message {error}")
        else:
            check(False, "values of a wrong size")


def _on(layout: str, comm: Any, ranks: int, periodic: bool = False) -> AMRHierarchy:
    """`_mesh` of ``layout`` for ``ranks`` ranks, with the same patches on one rank."""
    return _mesh(layout, comm, ranks, periodic)


def main() -> None:
    for layout in LAYOUTS:
        compare(layout, lambda comm, layout=layout: _on(layout, comm, SIZE))
    for layout in ("1", "2", "3c"):
        compare(f"{layout} periodic", lambda comm, x=layout: _on(x, comm, SIZE, True))
    compare("2c on one rank", lambda comm: _on("2c", comm, 1))
    for what, (shape, boxes, patches, options) in SHAPES.items():
        compare(
            what,
            lambda comm, a=(shape, boxes, patches), o=options: _built(*a, comm, **o),
        )
    errors()
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    # the CUDA kernels of cunumpy's stand-in for CuPy run on the CPU
    fake = kernel_testing.fake_cupy_active()
    with kernel_testing.emulated_launches() if fake else nullcontext():
        main()
