"""The owned solve, the node fetch and the owned deposit: run under ``mpirun -n N``.

Refined hierarchies in 1D, 2D and 3D with the base level split over the ranks and
the patches placed on different ranks; the markers split over the ranks. Every rank
deposits its own markers (random ones and one on every node, so on the
coarse–fine edges and the hanging nodes) with `CompositeNodes.deposit_owned`, PETSc solves the
owned rows (`NodalPoisson.solve_owned`) and `CompositeNodes.fetch` hands every
rank the values it names. Checked against SuperLU on one rank (``MPI.COMM_SELF``)
with the charge of all markers, which every rank computes for itself:

- the owned charge is ``T^T`` of the summed deposit on the owned nodes, and the
  owned charges of all ranks add up to the charge of the markers in the domain;
- the fetched potential of every node, and of a random subset (hanging nodes among
  them, some twice), is SuperLU's to 1e-8;
- nothing is gathered: no ``Scatter.toAll`` in the solve; a call of a built fetch makes
  one `mpiarray.IndexPlan` exchange (an ``Allreduce`` of its four flags, then the
  ``Alltoallv``, over the peers only if they are few) and nothing else, a deposit of
  markers on their own rank's cells that and one ``allreduce`` of a count (a
  communicator that records every call and the entries it carries);
- PETSc's gathered solve (`solve`, BoomerAMG) and the multigrid backend (every rank
  the whole system) on the same placed hierarchies give SuperLU's potential to 1e-8;
- 1D and 2D with a periodic axis, and meshes whose hanging nodes hang from hanging
  nodes (a level-2 patch on its parent's edge);
- a hierarchy placed on two ranks only: the other ranks own nothing, their
  markers sit on other ranks' cells, and the results are the same;
- the PETSc solver's local nodes have a rank-block prefix-sum numbering and no
  full ``CompositeNodes`` is built in the setup, with the stage-1 transports on
  the full numbering mapped to it by lattice point.

Prints ``MPI_JOB_OK`` on rank 0 if all checks pass; a failed check aborts the job.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from typing import Any

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, Dirichlet, EmbeddedDirichlet, Neumann, NodalPoisson
from patchwork.solvers.backends import PetscBackend
from patchwork.solvers.multigrid import MultigridBackend

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
TOLERANCE = 1e-8


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


class Recorder:
    """A communicator that records every call that communicates: its name and payload.

    The payload is the number of entries of the arrays among the first two arguments
    (a scalar or another object counts one): a reduction of a per-node array shows.
    A graph communicator made from it records into the same lists.
    """

    #: The calls that move nothing.
    QUIET = ("Get_rank", "Get_size", "Free")
    #: One execution of an `mpiarray.IndexPlan`: its four flags (in place), the graph of
    #: the peers if it is not the current one, the move.
    EXCHANGE = re.compile(
        r"Allreduce:5 (Create_dist_graph_adjacent:\d+ )?(Neighbor_a|A)lltoallv:\d+"
    )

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

    def summary(self) -> list[str]:
        """The calls as ``name:entries``, every plan execution as one ``exchange``."""
        calls = zip(self.calls, self.payloads, strict=True)
        return self.EXCHANGE.sub(
            "exchange", " ".join(f"{c}:{n}" for c, n in calls)
        ).split()

    def clear(self) -> None:
        self.calls.clear()
        self.payloads.clear()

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


def _worst(difference: np.ndarray) -> float:
    """The largest magnitude in ``difference``; 0 for an empty one (a rank owning nothing)."""
    return float(np.abs(difference).max(initial=0.0))


def _node_order(nodes: Any, serial: Any) -> np.ndarray:
    """Map every distributed node number to the serial number of the same lattice point."""
    dist = np.asarray(nodes.lattice)
    serial_of = {
        tuple(int(value) for value in row): i for i, row in enumerate(serial.lattice)
    }
    return np.array(
        [serial_of[tuple(int(value) for value in row)] for row in dist], dtype=np.int64
    )


def _serial_to_dist(order: np.ndarray) -> np.ndarray:
    """Inverse of ``order``: serial node numbers to distributed ones."""
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size, dtype=np.int64)
    return inverse


def _owned_in_order(
    values: np.ndarray, nodes: Any, source_owned: np.ndarray
) -> np.ndarray:
    """Reorder owned values from ``source_owned`` node numbers to ``nodes.owned``."""
    positions = np.searchsorted(nodes.owned, source_owned)
    result = np.empty(source_owned.size, dtype=values.dtype)
    result[positions] = values
    return result


def _boxes(shape: tuple[int, ...], parts: int) -> list[tuple]:
    """``shape`` cut into ``parts`` slabs along the first axis."""
    cuts = np.linspace(0, shape[0], parts + 1).astype(int)
    rest = tuple((0, n) for n in shape[1:])
    return [((int(a), int(b)), *rest) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


#: The layouts: the base shape and the patches as (level, box, the rank as a fraction
#: of the ranks). "2c" and "3c" have a level-2 patch on the edge of its level-1 parent,
#: so some hanging nodes hang from hanging nodes.
LAYOUTS = {
    "1": ((16,), [(1, ((6, 20),), 1.0), (2, ((14, 30),), 0.0), (1, ((24, 30),), 0.5)]),
    "2": (
        (16, 16),
        [
            (1, ((0, 12), (8, 24)), 1.0),  # on the x_lower face: fixed parents
            (1, ((16, 28), (4, 14)), 0.5),
            (2, ((36, 52), (10, 26)), 0.0),
        ],
    ),
    "3": (
        (8, 8, 8),
        [
            (1, ((4, 14), (6, 16), (2, 12)), 1.0),
            (2, ((10, 22), (14, 26), (6, 18)), 0.0),
        ],
    ),
    "2c": ((8, 8), [(1, ((4, 12), (4, 12)), 0.0), (2, ((8, 14), (10, 16)), 1.0)]),
    "3c": (
        (8, 8, 8),
        [(1, ((4, 12),) * 3, 0.0), (2, ((8, 14), (10, 16), (10, 16)), 1.0)],
    ),
}


def _mesh(layout: str, comm: Any, ranks: int, periodic: bool = False) -> AMRHierarchy:
    """The hierarchy of ``layout`` with its base and patches on the first ``ranks`` ranks."""
    shape, patches = LAYOUTS[layout]
    serial = comm.Get_size() == 1
    mesh = AMRHierarchy(
        base_shape=shape,
        base_boxes=_boxes(shape, ranks),
        base_ranks=None if serial else list(range(ranks)),
        periodic=(periodic,) + (False,) * (len(shape) - 1),
        comm=comm,
    )
    for level, box, where in patches:
        mesh.add_patch(
            level=level,
            box=box,
            ranks=None if serial else int(round(where * (ranks - 1))),
        )
    return mesh


def _conditions(ndim: int, periodic: bool) -> dict:
    faces: dict = {}
    if not periodic:
        faces["x_lower"] = Dirichlet(1.0)
        faces["x_upper"] = Neumann(0.5)
    if ndim > 1:
        faces["y_upper"] = Dirichlet(lambda *x: 0.3 + x[0])
    body = EmbeddedDirichlet(lambda p: np.abs(p[0] - 0.71) < 0.03, -2.0)
    return {"faces": faces, "embedded": [body]}


def _markers(nodes: Any) -> tuple[np.ndarray, np.ndarray]:
    """The global markers: random ones (some outside the domain) and one on every node.

    The markers on the nodes sit on the coarse–fine edges and on the hanging nodes.
    Positions ``(ndim, k)`` and charges of both signs.
    """
    rng = np.random.default_rng(11 + nodes.ndim)
    count = 3000
    random = rng.uniform(-0.05, 1.05, (nodes.ndim, count))
    points = np.hstack((random, nodes.coordinates.T))
    charges = rng.normal(0.5, 1.0, points.shape[1])
    return points, charges


def _case(layout: str, ranks: int, periodic: bool = False) -> None:
    what = f"{layout} on {ranks} of {SIZE} ranks{' periodic' if periodic else ''}"
    ndim = len(LAYOUTS[layout][0])
    conditions = _conditions(ndim, periodic)
    reference = NodalPoisson(_mesh(layout, MPI.COMM_SELF, 1, periodic), **conditions)
    serial = reference.nodes
    points, charges = _markers(serial)
    if layout.endswith("c"):
        parents = np.diff(serial.reduction[serial.hanging].tocsr().indptr).max()
        check(
            parents > 2 ** (ndim - 1), f"{what}: a hanging node hangs from hanging ones"
        )
    summed = serial.deposit(points, charges)
    expected = reference.solve(charge=summed)

    recorder = Recorder(WORLD)
    mesh = _mesh(layout, recorder, ranks, periodic)
    from patchwork.tests.unit._mpi_local_setup_job import no_whole_nodes

    with no_whole_nodes() if SIZE > 1 else nullcontext():
        solver = NodalPoisson(
            _mesh(layout, WORLD, ranks, periodic),
            backend=PetscBackend(rtol=1e-12),
            **conditions,
        )
    nodes = solver.nodes
    order = _node_order(nodes, serial)
    to_dist = _serial_to_dist(order)
    check(
        np.allclose(nodes.coordinates, serial.coordinates[order]),
        f"{what}: the same nodes",
    )
    mine = np.arange(RANK, charges.size, SIZE)

    # the deposit and the fetch on the recording communicator
    from patchwork.spaces.nodes import CompositeNodes

    mesh_nodes = CompositeNodes(mesh)
    mesh_charge = mesh_nodes.deposit_owned(points[:, mine], charges[mine])
    owned = nodes.owned
    mesh_owned_dist = to_dist[mesh_nodes.owned]
    charge = _owned_in_order(mesh_charge, nodes, mesh_owned_dist)
    check(
        np.array_equal(np.sort(mesh_owned_dist), np.sort(owned)),
        f"{what}: the same owned nodes",
    )
    if ranks < SIZE and RANK >= ranks:
        check(owned.size == 0, f"{what}: a rank without cells owns nothing")
    reduced = serial.reduction.T @ summed
    scale = np.abs(reduced).max()
    check(
        _worst(charge - reduced[order[owned]]) <= 1e-12 * scale,
        f"{what}: the owned charge is T^T of the summed deposit",
    )
    total = WORLD.allreduce(float(charge.sum()))
    inside = float(summed.sum())
    check(abs(total - inside) <= 1e-12 * np.abs(charges).sum(), f"{what}: charge kept")

    boomeramg = NodalPoisson(
        _mesh(layout, WORLD, ranks, periodic),
        backend=PetscBackend(rtol=1e-12),
        **conditions,
    )
    summed_dist = np.empty_like(summed)
    summed_dist[to_dist] = summed
    gathered = boomeramg.solve(charge=summed_dist)
    error = np.abs(gathered - expected[order]).max() / np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: PETSc's gathered solve off by {error:.1e}")
    iterations = boomeramg.solver.iterations
    check(iterations < 40, f"{what}: {iterations} BoomerAMG iterations")
    multigrid = NodalPoisson(
        _mesh(layout, WORLD, ranks, periodic),
        backend=MultigridBackend(rtol=1e-12),
        **conditions,
    )
    error = np.abs(multigrid.solve(charge=summed) - expected).max()
    error /= np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: the multigrid backend off by {error:.1e}")

    potential = solver.solve_owned(charge)
    check(solver.solver._gather is None, f"{what}: nothing gathered in the solve")
    check(
        _worst(potential - expected[order[owned]])
        <= TOLERANCE * np.abs(expected).max(),
        f"{what}: the owned potential",
    )
    everything = nodes.fetch(np.arange(nodes.num_nodes))
    found = everything(potential)
    error = np.abs(found - expected[order]).max() / np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: the fetched potential off by {error:.1e}")

    rng = np.random.default_rng(RANK)
    hanging = np.nonzero(nodes.hanging)[0]
    wanted = rng.integers(0, nodes.num_nodes, 40 + 10 * RANK)
    wanted = np.concatenate((wanted, hanging[: 5 * (RANK + 1)], wanted[:3]))
    wanted_serial = order[wanted]
    potential_mesh = potential[np.searchsorted(nodes.owned, to_dist[mesh_nodes.owned])]
    subset = mesh_nodes.fetch(wanted_serial)
    # the plans are built (their requests exchanged): a call moves only entries
    # the markers on this rank's own cells (as after a migration; those outside the
    # domain by number): no plan is made for the call
    cells, _, inside = mesh_nodes.point_cells(points)
    holder = np.where(
        inside, mesh_nodes.cell_ranks[cells], np.arange(charges.size) % SIZE
    )
    own = holder == RANK
    exchange = ["exchange"] if SIZE > 1 else []
    recorder.clear()
    again = mesh_nodes.deposit_owned(points[:, own], charges[own])
    check(
        recorder.summary() == [*exchange, "allreduce:1"],
        f"{what}: a deposit on the own cells communicates {recorder.summary()}",
    )
    recorder.clear()
    values = subset(potential_mesh)
    check(
        recorder.summary() == exchange,
        f"{what}: a fetch communicates {recorder.summary()}",
    )
    check(
        _worst(again - mesh_charge) <= 1e-12 * scale,
        f"{what}: the same charge from the markers on their own cells",
    )
    check(
        _worst(values - expected[wanted_serial]) <= TOLERANCE * np.abs(expected).max(),
        f"{what}: a subset of the nodes, hanging and repeated ones among them",
    )
    check(mesh_nodes.fetch([])(potential_mesh).size == 0, f"{what}: an empty fetch")

    # the node sum of every rank's raw deposit on the corners of its cells and a
    # few other nodes (a halo), hanging nodes among them
    raw = serial.deposit(points, charges)
    corners = mesh_nodes.cell_corners[mesh_nodes.cell_ranks == RANK].reshape(-1)
    support = np.unique(np.concatenate((corners, wanted_serial)))
    own_raw = mesh_nodes.deposit(points[:, own], charges[own])
    check(
        not np.delete(own_raw, support).any(),
        f"{what}: the markers on the own cells deposit on the support only",
    )
    plan = mesh_nodes.node_sum(support[::-1])
    recorder.clear()
    summed = plan(own_raw[support[::-1]])
    check(
        recorder.summary() == exchange * 2,
        f"{what}: a node sum communicates {recorder.summary()}",
    )
    scale = np.abs(raw).max()
    check(
        _worst(summed - raw[support[::-1]]) <= 1e-12 * scale,
        f"{what}: the node sum is the summed raw deposit, hanging nodes too",
    )
    recorder.clear()
    to_owned = plan.to_owned(own_raw[support[::-1]])
    check(
        recorder.summary() == exchange,
        f"{what}: to_owned communicates {recorder.summary()}",
    )
    check(
        _worst(to_owned - reduced[mesh_nodes.owned]) <= 1e-12 * scale,
        f"{what}: the node sum to the owners is T^T of the summed deposit",
    )
    if SIZE > 1:
        direct = NodalPoisson(_mesh(layout, WORLD, ranks, periodic), **conditions)
        try:
            direct.solve_owned(charge)
        except ValueError as error:
            check("petsc" in str(error), f"{what}: the refusal names petsc")
        else:
            check(False, f"{what}: the LU refuses an owned solve on several ranks")


def _pinned_case(layout: str) -> None:
    """A doubly periodic box anchored at node 0: PETSc's owned solve is the LU's."""
    what = f"{layout} doubly periodic, node 0 pinned"
    shape, patches = LAYOUTS[layout]
    ndim = len(shape)

    def mesh(comm: Any, ranks: int) -> AMRHierarchy:
        serial = comm.Get_size() == 1
        hierarchy = AMRHierarchy(
            base_shape=shape,
            base_boxes=_boxes(shape, ranks),
            base_ranks=None if serial else list(range(ranks)),
            periodic=(True,) * ndim,
            comm=comm,
        )
        for level, box, where in patches:
            hierarchy.add_patch(
                level=level,
                box=box,
                ranks=None if serial else int(round(where * (ranks - 1))),
            )
        return hierarchy

    reference = NodalPoisson(mesh(MPI.COMM_SELF, 1), pinned=[0])
    serial = reference.nodes
    points, charges = _markers(serial)
    charges = charges - charges.mean()
    expected = reference.solve(charge=serial.deposit(points, charges))
    check(expected[0] == 0.0, f"{what}: the LU holds node 0 at zero")
    solver = NodalPoisson(
        mesh(WORLD, SIZE), pinned=[0], backend=PetscBackend(rtol=1e-12)
    )
    nodes = solver.nodes
    order = _node_order(nodes, serial)
    mine = np.arange(RANK, charges.size, SIZE)
    potential = solver.solve_owned(nodes.deposit_owned(points[:, mine], charges[mine]))
    error = _worst(potential - expected[order[nodes.owned]]) / np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: the owned potential off by {error:.1e}")


def main() -> None:
    _pinned_case("2")
    _pinned_case("3c")
    for layout in LAYOUTS:
        _case(layout, SIZE)
    _case("1", SIZE, periodic=True)
    _case("2", SIZE, periodic=True)
    _case("2", min(SIZE, 2))  # the other ranks own nothing
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
