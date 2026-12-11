"""The owned solve, the node fetch and the owned deposit: run under ``mpirun -n N``.

Refined hierarchies in 1D, 2D and 3D with the base level split over the ranks and
the patches placed on different ranks; the markers split over the ranks. Every rank
deposits its own markers with `CompositeNodes.deposit_owned`, PETSc solves the
owned rows (`NodalPoisson.solve_owned`) and `CompositeNodes.fetch` hands every
rank the values it names. Checked against SuperLU on one rank (``MPI.COMM_SELF``)
with the charge of all markers, which every rank computes for itself:

- the owned charge is ``T^T`` of the summed deposit on the owned nodes, and the
  owned charges of all ranks add up to the charge of the markers in the domain;
- the fetched potential of every node, and of a random subset (hanging nodes among
  them, some twice), is SuperLU's to 1e-8;
- nothing is gathered: no ``Scatter.toAll`` in the solve, and no collective of a
  per-node array but the plans' ``Alltoallv`` (a recording communicator);
- PETSc's gathered solve (`solve`, BoomerAMG) and the multigrid backend (every rank
  the whole system) on the same placed hierarchies give SuperLU's potential to 1e-8;
- a hierarchy placed on two ranks only: the other ranks own nothing, their
  markers sit on other ranks' cells, and the results are the same.

Prints ``MPI_JOB_OK`` on rank 0 if all checks pass; a failed check aborts the job.
"""

from __future__ import annotations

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
    """A communicator that records the collectives whose buffers grow with the nodes.

    A call is recorded when an argument holds an array of more than ``LIMIT``
    entries; the plans' ``Alltoallv`` (of the entries that cross ranks) is not.
    """

    LIMIT = 64

    def __init__(self, comm: Any) -> None:
        self._comm = comm
        self.calls: list[str] = []

    def _large(self, value: Any) -> bool:
        if isinstance(value, np.ndarray):
            return value.size > self.LIMIT
        if isinstance(value, (list, tuple)):
            return any(self._large(item) for item in value)
        return False

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._comm, name)
        if not callable(attribute):
            return attribute

        def recorded(*args: Any, **kwargs: Any) -> Any:
            if name != "Alltoallv" and self._large((args, tuple(kwargs.values()))):
                self.calls.append(name)
            return attribute(*args, **kwargs)

        return recorded


def _worst(difference: np.ndarray) -> float:
    """The largest magnitude in ``difference``; 0 for an empty one (a rank owning nothing)."""
    return float(np.abs(difference).max(initial=0.0))


def _boxes(shape: tuple[int, ...], parts: int) -> list[tuple]:
    """``shape`` cut into ``parts`` slabs along the first axis."""
    cuts = np.linspace(0, shape[0], parts + 1).astype(int)
    rest = tuple((0, n) for n in shape[1:])
    return [((int(a), int(b)), *rest) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


#: The patches of each dimension: (level, box, the rank as a fraction of the ranks).
PATCHES = {
    1: [(1, ((6, 20),), 1.0), (2, ((14, 30),), 0.0), (1, ((24, 30),), 0.5)],
    2: [
        (
            1,
            ((0, 12), (8, 24)),
            1.0,
        ),  # on the x_lower face: hanging nodes by fixed ones
        (1, ((16, 28), (4, 14)), 0.5),
        (2, ((36, 52), (10, 26)), 0.0),
    ],
    3: [(1, ((4, 14), (6, 16), (2, 12)), 1.0), (2, ((10, 22), (14, 26), (6, 18)), 0.0)],
}
BASE = {1: (16,), 2: (16, 16), 3: (8, 8, 8)}


def _mesh(ndim: int, comm: Any, ranks: int, periodic: bool = False) -> AMRHierarchy:
    """The hierarchy of ``ndim`` with its base and patches on the first ``ranks`` ranks."""
    shape = BASE[ndim]
    serial = comm.Get_size() == 1
    boxes = _boxes(shape, ranks)
    mesh = AMRHierarchy(
        base_shape=shape,
        base_boxes=boxes,
        base_ranks=None if serial else list(range(ranks)),
        periodic=(periodic,) + (False,) * (ndim - 1),
        comm=comm,
    )
    for level, box, where in PATCHES[ndim]:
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


def _markers(ndim: int) -> tuple[np.ndarray, np.ndarray]:
    """The global markers (some outside the domain): positions ``(ndim, k)``, charges."""
    rng = np.random.default_rng(11 + ndim)
    count = 3000
    points = rng.uniform(-0.05, 1.05, (ndim, count))
    charges = rng.normal(0.5, 1.0, count)  # both signs
    return points, charges


def _case(ndim: int, ranks: int, periodic: bool = False) -> None:
    what = f"{ndim}D on {ranks} of {SIZE} ranks{' periodic' if periodic else ''}"
    conditions = _conditions(ndim, periodic)
    reference = NodalPoisson(_mesh(ndim, MPI.COMM_SELF, 1, periodic), **conditions)
    serial = reference.nodes
    points, charges = _markers(ndim)
    summed = serial.deposit(points, charges)
    expected = reference.solve(charge=summed)

    recorder = Recorder(WORLD)
    mesh = _mesh(ndim, recorder, ranks, periodic)
    solver = NodalPoisson(
        _mesh(ndim, WORLD, ranks, periodic),
        backend=PetscBackend(rtol=1e-12),
        **conditions,
    )
    nodes = solver.nodes
    check(
        np.array_equal(nodes.coordinates, serial.coordinates), f"{what}: the same nodes"
    )
    mine = np.arange(RANK, charges.size, SIZE)

    # the deposit and the fetch on the recording communicator
    from patchwork.spaces.nodes import CompositeNodes

    mesh_nodes = CompositeNodes(mesh)
    charge = mesh_nodes.deposit_owned(points[:, mine], charges[mine])
    owned = nodes.owned
    check(np.array_equal(mesh_nodes.owned, owned), f"{what}: the same owned nodes")
    if ranks < SIZE and RANK >= ranks:
        check(owned.size == 0, f"{what}: a rank without cells owns nothing")
    reduced = serial.reduction.T @ summed
    scale = np.abs(reduced).max()
    check(
        _worst(charge - reduced[owned]) <= 1e-12 * scale,
        f"{what}: the owned charge is T^T of the summed deposit",
    )
    total = WORLD.allreduce(float(charge.sum()))
    inside = float(summed.sum())
    check(abs(total - inside) <= 1e-12 * np.abs(charges).sum(), f"{what}: charge kept")

    boomeramg = NodalPoisson(
        _mesh(ndim, WORLD, ranks, periodic),
        backend=PetscBackend(rtol=1e-12),
        **conditions,
    )
    gathered = boomeramg.solve(charge=summed)
    error = np.abs(gathered - expected).max() / np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: PETSc's gathered solve off by {error:.1e}")
    iterations = boomeramg.solver.iterations
    check(iterations < 40, f"{what}: {iterations} BoomerAMG iterations")
    multigrid = NodalPoisson(
        _mesh(ndim, WORLD, ranks, periodic),
        backend=MultigridBackend(rtol=1e-12),
        **conditions,
    )
    error = np.abs(multigrid.solve(charge=summed) - expected).max()
    error /= np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: the multigrid backend off by {error:.1e}")

    potential = solver.solve_owned(charge)
    check(solver.solver._gather is None, f"{what}: nothing gathered in the solve")
    check(
        _worst(potential - expected[owned]) <= TOLERANCE * np.abs(expected).max(),
        f"{what}: the owned potential",
    )
    everything = nodes.fetch(np.arange(nodes.num_nodes))
    found = everything(potential)
    error = np.abs(found - expected).max() / np.abs(expected).max()
    check(error <= TOLERANCE, f"{what}: the fetched potential off by {error:.1e}")

    rng = np.random.default_rng(RANK)
    hanging = np.nonzero(nodes.hanging)[0]
    wanted = rng.integers(0, nodes.num_nodes, 40 + 10 * RANK)
    wanted = np.concatenate((wanted, hanging[: 5 * RANK], wanted[:3]))
    subset = mesh_nodes.fetch(wanted)
    # the plans are built (their requests exchanged): a call moves only entries
    # the markers on this rank's own cells (as after a migration; those outside the
    # domain by number): no plan is made for the call
    cells, _, inside = mesh_nodes.point_cells(points)
    holder = np.where(
        inside, mesh_nodes.cell_ranks[cells], np.arange(charges.size) % SIZE
    )
    own = holder == RANK
    recorder.calls.clear()
    again = mesh_nodes.deposit_owned(points[:, own], charges[own])
    values = subset(potential)
    check(not recorder.calls, f"{what}: collectives of node arrays: {recorder.calls}")
    check(
        _worst(again - charge) <= 1e-12 * scale,
        f"{what}: the same charge from the markers on their own cells",
    )
    check(
        _worst(values - expected[wanted]) <= TOLERANCE * np.abs(expected).max(),
        f"{what}: a subset of the nodes, hanging and repeated ones among them",
    )
    check(mesh_nodes.fetch([])(potential).size == 0, f"{what}: an empty fetch")
    if SIZE > 1:
        direct = NodalPoisson(_mesh(ndim, WORLD, ranks, periodic), **conditions)
        try:
            direct.solve_owned(charge)
        except ValueError as error:
            check("petsc" in str(error), f"{what}: the refusal names petsc")
        else:
            check(False, f"{what}: the LU refuses an owned solve on several ranks")


def main() -> None:
    for ndim in (1, 2, 3):
        _case(ndim, SIZE)
    _case(1, SIZE, periodic=True)
    _case(2, min(SIZE, 2))  # the other ranks own nothing
    WORLD.Barrier()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
