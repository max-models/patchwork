"""The setup of the split multigrid from each rank's part: run under ``mpirun -n N`` (N >= 2).

With ``"distributed-multigrid"`` and ``"auto"`` no rank may build the nodes of the whole
mesh, of any level. The operators of all split levels must be, entry by entry, those the
solver gets from the whole numbering (``nodes=CompositeNodes(hierarchy)``), the iterations
the same and the solution that of one rank: on ranks without patches, with singular
operators, bodies, inner faces, pinned nodes, hanging nodes between ranks, new reactions,
coefficients and conditions, and after patches move. An error on one rank is raised on all.
Prints ``MPI_JOB_OK`` on rank 0 if all checks pass; a failed check aborts the job.
"""

from __future__ import annotations

import traceback
from contextlib import contextmanager
from unittest import mock

import numpy as np
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    Dirichlet,
    DistributedMultigridBackend,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    Neumann,
    NodalPoisson,
)
from patchwork.spaces.distributed_nodes import DistributedNodes
from patchwork.spaces.nodes import CompositeNodes

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
SIDES = ("x_lower", "x_upper", "y_lower", "y_upper")


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


@contextmanager
def no_whole_nodes():
    """Fail where a `CompositeNodes` is built."""

    def refuse(self, hierarchy, *args, **kwargs) -> None:
        check(False, f"the nodes of a whole mesh of {hierarchy.max_level + 1} levels")

    with mock.patch.object(CompositeNodes, "__init__", refuse):
        yield


def backend(**options) -> DistributedMultigridBackend:
    options = {"gathered_unknowns": 60, "coarsest_unknowns": 30} | options
    return DistributedMultigridBackend(rtol=1e-12, num_threads=1, **options)


def boxes(shape, step) -> list:
    """The rectangle cut into boxes of ``step`` cells."""
    lower = np.stack(
        np.meshgrid(*(np.arange(0, n, step) for n in shape), indexing="ij"), -1
    ).reshape(-1, len(shape))
    return [
        tuple((int(a), min(int(a) + step, n)) for a, n in zip(low, shape, strict=True))
        for low in lower
    ]


def plane(comm, *, step=8, patches=None, spread=True, **kwargs) -> AMRHierarchy:
    """A plate of base boxes and nested patches on ranks in turn (or all on the last)."""
    base = kwargs.pop("base_boxes", boxes((32, 24), step))
    several = comm is WORLD
    ranks = [k % SIZE if spread else SIZE - 1 for k in range(len(base))]
    mesh = AMRHierarchy(
        base_shape=(32, 24),
        base_boxes=base,
        base_ranks=ranks if several else None,
        comm=comm,
        **kwargs,
    )
    default = (
        (1, ((16, 32), (12, 36))),
        (1, ((32, 44), (12, 28))),
        (2, ((40, 64), (32, 56))),
        (2, ((64, 80), (24, 48))),
    )
    for k, (level, box) in enumerate(default if patches is None else patches):
        rank = ((k + 1) % SIZE if spread else SIZE - 1) if several else 0
        mesh.add_patch(level=level, box=box, ranks=[rank])
    return mesh


def cube(comm, **kwargs) -> AMRHierarchy:
    mesh = AMRHierarchy(
        base_shape=(12, 12, 16),
        base_boxes=boxes((12, 12, 16), 6),
        placement="balanced",
        comm=comm,
        **kwargs,
    )
    for box in (((6, 12), (4, 16), (8, 20)), ((12, 18), (4, 16), (8, 20))):
        mesh.add_patch(level=1, box=box)
    return mesh


def place(solver: NodalPoisson, serial: NodalPoisson) -> np.ndarray:
    """The number in ``solver`` of every node of ``serial``."""
    shape = tuple(serial.nodes._cells + 1)
    here, there = (
        np.ravel_multi_index(tuple(np.asarray(s.nodes.lattice).T), shape)
        for s in (solver, serial)
    )
    order = np.argsort(here)
    check(np.array_equal(here[order], there), "other nodes")
    return order


def on_nodes(solver: NodalPoisson, serial: NodalPoisson, values) -> np.ndarray:
    """``values`` on the nodes of ``serial``, in the numbering of ``solver``."""
    result = np.empty_like(values)
    result[place(solver, serial)] = values
    return result


def same_operators(what: str, one: NodalPoisson, other: NodalPoisson) -> None:
    """Every split level of the two solvers, entry by entry, and their smoothers."""
    one, other = one.solver, other.solver
    check(one.num_levels == other.num_levels, f"{what}: the levels")
    check(one.num_distributed == other.num_distributed, f"{what}: the split levels")
    pairs = [
        *zip(one._operators, other._operators, strict=True),
        *zip(one._prolongations, other._prolongations, strict=True),
    ]
    for k, (a, b) in enumerate(pairs):
        check(a.shape == b.shape, f"{what}: matrix {k} has another shape")
        scale = WORLD.allreduce(abs(b).max() if b.nnz else 0.0, op=MPI.MAX)
        error = abs(a - b).max() if a.shape[0] and (a - b).nnz else 0.0
        check(error < 1e-11 * scale, f"{what}: matrix {k} differs by {error:.1e}")
    for a, b in zip(one.levels, other.levels, strict=True):
        if a.smoother == "chebyshev":
            for name in ("_f32", "_inv32"):
                x, y = getattr(a, name), getattr(b, name)
                x, y = (getattr(v, "data", v) if name == "_f32" else v for v in (x, y))
                check(np.allclose(x, y, rtol=1e-5), f"{what}: the smoother's {name}")
            check(np.isclose(a.upper, b.upper, rtol=1e-6), f"{what}: the interval")


def same_solution(what: str, solver, serial, tolerance: float = 1e-8) -> None:
    """The solution for a smooth source is that of one rank, everywhere and on the owned nodes."""
    x = serial.nodes.coordinates.T
    source = np.exp(-sum((c - 0.45) ** 2 for c in x) / 0.05)
    expected = serial.solve(source)
    if serial.system.singular:
        expected -= (serial.volumes @ expected) / serial.volumes.sum()
    order = place(solver, serial)
    found = solver.solve(on_nodes(solver, serial, source))[order]
    if serial.system.singular:
        found -= (serial.volumes @ found) / serial.volumes.sum()
    error = np.abs(found - expected).max() / np.abs(expected).max()
    check(error < tolerance, f"{what}: the solution differs by {error:.1e}")


def same_hanging(what: str, nodes: DistributedNodes, whole: CompositeNodes) -> None:
    """A rank knows every node that hangs from one of its own, wherever that one is."""
    shape = tuple(whole._cells + 1)
    keys = np.ravel_multi_index(tuple(np.asarray(whole.lattice).T), shape)
    owned = nodes._owned_keys
    free = owned[~nodes.local_hanging[nodes._owned_local]]
    rows = whole.reduction.tocsr()[np.flatnonzero(whole.hanging)]
    takes = rows[:, np.isin(keys, free)].getnnz(axis=1) > 0
    expected = np.sort(keys[whole.hanging][takes])
    found = np.sort(nodes._hanging_from(free))
    check(np.array_equal(found, expected), f"{what}: the nodes that hang from its own")


def compare(what: str, build, *, whole: bool = True, **kwargs) -> tuple:
    """A solver from the parts, one from the whole numbering, and one on one rank."""
    kwargs.setdefault("backend", backend())
    pinned = kwargs.pop("pinned", None)
    # the operator of one rank: singular ones too
    serial = NodalPoisson(
        build(MPI.COMM_SELF),
        **kwargs | {"backend": "multigrid"},
        **({} if pinned is None else {"pinned": [pinned]}),
    )
    here = {} if pinned is None else {"pinned": [pinned]}
    if pinned is not None:
        nodes = DistributedNodes(build(WORLD))
        point = np.all(nodes.lattice == serial.nodes.lattice[pinned], axis=1)
        here = {"pinned": np.flatnonzero(point)}
    mesh = build(WORLD)
    with no_whole_nodes():
        local = NodalPoisson(mesh, **kwargs, **here)
        check(isinstance(local.nodes, DistributedNodes), f"{what}: the whole nodes")
        same_solution(what, local, serial)
    same_hanging(what, local.nodes, serial.nodes)
    if whole:
        mesh = build(WORLD)
        here = {} if pinned is None else {"pinned": [pinned]}
        full = NodalPoisson(mesh, nodes=CompositeNodes(mesh), **kwargs, **here)
        same_operators(what, local, full)
        same_solution(f"{what}, all nodes", full, serial)
        more = abs(local.solver.iterations - full.solver.iterations)
        check(more == 0, f"{what}: {more} other iterations")
    return local, serial


def raises(what: str, error, build, text: str = "") -> None:
    """Every rank raises (this one ``error`` or, for another rank's, a `RuntimeError`)."""
    try:
        build()
    except (error, RuntimeError) as problem:
        check(text in str(problem), f"{what}: {problem}")
    else:
        check(False, f"{what}: no error")
    WORLD.Barrier()


def line(comm) -> AMRHierarchy:
    mesh = AMRHierarchy(
        base_shape=(128,),
        base_boxes=boxes((128,), 32),
        placement="balanced",
        comm=comm,
    )
    mesh.add_patch(level=1, box=((100, 160),))
    return mesh


def shapes() -> None:
    """The meshes, conditions and bodies."""
    faces = {"x_lower": Neumann(0.3), "x_upper": Dirichlet(lambda x, y: 1.0 + y)}
    local, _ = compare("patches in turn", plane, faces=faces)
    check(local.solver.num_distributed > 0, "no level is split")
    sizes = [level.size for level in local.solver.levels]
    check(sizes[0] <= local._unknowns.size / SIZE * 1.2, "the unknowns of one rank")
    nodes = local.nodes
    check(nodes.local_count < 0.95 * nodes.num_nodes, "all nodes are on a rank")
    held = local.solver._prolongations[0].shape[0] + sum(
        m.shape[0] for m in local.solver._operators[: local.solver.num_distributed]
    )
    check(held < 3 * local._unknowns.size / SIZE * 1.3, "the rows of one rank")

    local, _ = compare("all on one rank", lambda c: plane(c, spread=False), faces=faces)
    check(local.nodes.owned.size == 0 or RANK == SIZE - 1, "patches on other ranks")
    # a chain: nodes of the finer patch hang from its parent's hanging nodes, and those
    # from a base node beside the patch, which another rank owns
    chain = ((1, ((32, 44), (12, 28))), (2, ((66, 82), (24, 48))))
    compare("a chain", lambda c: plane(c, step=16, patches=chain), faces=faces)
    compare("one box", lambda c: plane(c, step=32, patches=()), faces=faces)
    compare(
        "gauss-seidel",
        plane,
        faces=faces,
        backend=backend(smoother="gauss-seidel", initial_guess="zero"),
    )
    neumann = {side: Neumann(0.0) for side in SIDES}
    compare("singular", plane, faces=neumann)
    compare("periodic", lambda c: plane(c, periodic=(True, True)))
    compare(
        "periodic patches on the seam",
        lambda c: plane(
            c,
            periodic=(True, False),
            patches=((1, ((0, 8), (8, 24))), (1, ((56, 64), (12, 32)))),
        ),
    )
    compare("pinned", plane, faces=neumann, pinned=400)
    holed = [box for box in boxes((32, 24), 8) if box != ((0, 8), (8, 16))]
    for inner in (Dirichlet(0.5), Neumann(0.2)):
        compare(
            f"inner faces, {type(inner).__name__}",
            lambda c: plane(c, base_boxes=holed),
            faces=faces | {"inner": inner},
        )

    def inside(p):
        return (p[0] - 0.5) ** 2 + (p[1] - 0.52) ** 2 < 0.13**2

    compare("a body", plane, embedded=[EmbeddedDirichlet(inside, -1.0)], faces=faces)
    compare("a Neumann body", plane, embedded=[EmbeddedNeumann(inside, 0.4)])
    compare("a box", cube, faces={"z_lower": Neumann(0.3)})
    compare("a periodic box", lambda c: cube(c, periodic=(False, True, True)))
    compare("auto", plane, faces=faces, backend="auto", whole=False)

    def split(comm) -> AMRHierarchy:
        """Every patch cut into rows of cells, a part on each rank."""
        mesh = AMRHierarchy(base_shape=(32, 24), comm=comm)
        mesh.add_patch(level=1, box=((16, 32), (12, 36)))
        mesh.add_patch(level=2, box=((40, 64), (32, 56)))
        return mesh

    def fourfold(comm) -> AMRHierarchy:
        mesh = AMRHierarchy(
            base_shape=(16, 16),
            refinement_ratio=4,
            base_boxes=boxes((16, 16), 8),
            placement="balanced",
            comm=comm,
        )
        mesh.add_patch(level=1, box=((16, 40), (16, 48)))
        mesh.add_patch(level=2, box=((80, 128), (72, 160)))
        return mesh

    def thin(comm) -> AMRHierarchy:
        return AMRHierarchy(
            base_shape=(64, 1),
            base_boxes=boxes((64, 1), 16),
            placement="balanced",
            periodic=(False, True),
            comm=comm,
        )

    compare("split patches", split, faces=faces)
    compare("ratio four", fourfold, faces=faces)
    compare("one cell across", thin, faces={"x_lower": Neumann(0.3)})
    compare("a line", lambda c: line(c), faces={"x_lower": Neumann(0.3)})


def changes() -> None:
    """New reactions, coefficients and conditions, with the default smoother, against new solvers."""
    faces = {"x_lower": Neumann(0.3)}
    solver, serial = compare("before", plane, faces=faces, reaction=3.0)

    def against_new(what: str, new: NodalPoisson) -> None:
        same_operators(what, solver, new)
        same_solution(what, solver, serial)

    def fresh(**kwargs) -> NodalPoisson:
        return NodalPoisson(
            plane(WORLD), **{"faces": faces, "backend": backend(), **kwargs}
        )

    for reaction in (500.0, 2.0e4, None):
        solver.set_reaction(reaction)
        serial.set_reaction(reaction)
        against_new(f"reaction {reaction}", fresh(reaction=reaction))
    # through the maps from a weight per node: the same smoother as for a new matrix
    varying = 1.0e4 * serial.nodes.coordinates[:, 0]
    serial.set_reaction(varying)
    varying = on_nodes(solver, serial, varying)
    solver.solver.update_reaction(solver.volumes * varying)
    new = fresh()
    new.set_reaction(varying)
    same_operators("update_reaction", solver, new)
    solver.set_reaction(varying)
    against_new("a varying reaction", new)
    solver.set_reaction(None)
    serial.set_reaction(None)

    def coefficient(nodes) -> np.ndarray:
        x, y = nodes.cell_centers.T
        return 1.0 + 50.0 * (x > 0.4) + y

    solver.set_coefficient(coefficient(solver.nodes))
    serial.set_coefficient(coefficient(serial.nodes))
    new = fresh()
    new.set_coefficient(coefficient(new.nodes))
    against_new("a coefficient", new)

    def tensor(nodes) -> np.ndarray:
        x = nodes.cell_centers[:, 0]
        values = np.zeros((len(x), 2, 2))
        values[:, 0, 0], values[:, 1, 1] = 2.0 + x, 1.5
        values[:, 0, 1] = values[:, 1, 0] = 0.4
        return values

    solver.set_coefficient(tensor(solver.nodes))
    serial.set_coefficient(tensor(serial.nodes))
    same_solution("a tensor", solver, serial)
    source = 1.0 + solver.nodes.coordinates[:, 0]
    single, double = (solver.solve(source.astype(t)) for t in (np.float32, float))
    check(np.allclose(single, double, rtol=1e-6), "a float32 source")
    solver.set_coefficient(2.0)
    serial.set_coefficient(2.0)
    against_new("a constant coefficient", fresh(coefficient=2.0))
    solver.set_coefficient()
    serial.set_coefficient()
    faces = {"x_lower": Dirichlet(0.2), "y_upper": Neumann(0.1)}
    solver.set_conditions(faces)
    serial.set_conditions(faces)
    against_new("other conditions", fresh())
    solver.close()
    check(solver.solver is None, "a closed solver")
    against_new_solver = solver.solve(np.ones(solver.nodes.num_nodes))
    check(
        np.allclose(against_new_solver, fresh().solve(np.ones(solver.nodes.num_nodes))),
        "a solve after close",
    )


def moves() -> None:
    """A solver for the same and for moved patches, and the old one unharmed by the new."""
    faces = {"x_lower": Neumann(0.3)}
    old, serial = compare("before a move", plane, faces=faces, whole=False)
    new = old.rebuild(plane(WORLD))
    new.set_reaction(1.0e4)
    same_solution("the old solver after a new reaction of its copy", old, serial)
    fresh = NodalPoisson(plane(WORLD), faces=faces, backend=backend())
    same_operators("the old solver", old, fresh)
    serial.set_reaction(1.0e4)
    same_solution("the copy", new, serial)
    fresh.set_reaction(1.0e4)
    same_operators("the copy", new, fresh)
    # the other way round: a new operator of the first, and the copy keeps its own
    again = old.rebuild(plane(WORLD))
    old.set_reaction(7.0e3)
    serial.set_reaction(None)
    same_solution("the copy after a new reaction of the first", again, serial)

    def moved(comm):
        return plane(
            comm, patches=((1, ((8, 40), (12, 36))), (2, ((40, 64), (32, 56))))
        )

    with no_whole_nodes():
        after = again.rebuild(moved(WORLD))
    fresh = NodalPoisson(moved(WORLD), faces=faces, backend=backend())
    same_operators("moved patches", after, fresh)
    same_solution(
        "moved patches", after, NodalPoisson(moved(MPI.COMM_SELF), faces=faces)
    )


def errors() -> None:
    """An error on one rank is raised on all of them, and none waits for the others."""

    def fails(*points):
        if RANK == SIZE - 1:
            raise ZeroDivisionError("a bad function")
        return np.zeros(np.shape(points[0])[-1:], dtype=bool)

    def build(**kwargs) -> NodalPoisson:
        return NodalPoisson(plane(WORLD), backend=backend(), **kwargs)

    text = "a bad function"
    raises(
        "a body",
        ZeroDivisionError,
        lambda: build(embedded=[EmbeddedDirichlet(fails, 1.0)]),
        text,
    )
    raises(
        "the surface of a body",
        ZeroDivisionError,
        lambda: build(
            embedded=[
                EmbeddedDirichlet(
                    lambda p: p[0] < 0.3, 1.0, fraction=lambda a, b: 1 / 0
                )
            ]
        ),
        "",
    )
    for condition in (Dirichlet(fails), Neumann(fails)):
        # on all faces: every rank has a part of one
        raises(
            type(condition).__name__,
            ZeroDivisionError,
            lambda condition=condition: build(faces=dict.fromkeys(SIDES, condition)),
            text,
        )
    solver = build()
    count = len(solver.nodes.cell_size) + (RANK == 0)
    raises(
        "a coefficient of a wrong size",
        ValueError,
        lambda: solver.set_coefficient(np.ones(count)),
        "coefficient per leaf cell",
    )
    raises(
        "an edge coefficient",
        NotImplementedError,
        lambda: solver.set_coefficient(edge_coefficient=np.ones(3)),
        "nodes=CompositeNodes",
    )
    raises(
        "a right-hand side of a wrong size",
        ValueError,
        lambda: solver.solve_reduced(np.ones(solver.rows.size + (RANK == 0))),
        "right-hand side",
    )
    serial = NodalPoisson(plane(MPI.COMM_SELF))
    same_solution("the solver after its errors", solver, serial)


def choices() -> None:
    """What keeps the whole numbering on every rank."""

    def whole(what: str, mesh, **kwargs) -> None:
        solver = NodalPoisson(mesh, backend=backend(), **kwargs)
        check(isinstance(solver.nodes, CompositeNodes), f"{what}: local nodes")
        potential = solver.solve(np.ones(solver.nodes.num_nodes))
        check(np.abs(potential).max() > 0, f"{what}: no potential")

    mesh = plane(WORLD)
    nodes = CompositeNodes(mesh)
    whole("given nodes", mesh, nodes=nodes)
    whole("a consistent mass", plane(WORLD), mass="consistent")
    whole("a coefficient", plane(WORLD), coefficient=np.ones(len(nodes.cell_span)))
    whole("a reaction", plane(WORLD), reaction=np.ones(nodes.num_nodes))
    whole("graded", plane(WORLD, axis_nodes=[np.linspace(0, 1, 33) ** 1.2, None]))
    whole("r-z", plane(WORLD, geometry="cylindrical"), metric="cylindrical")


def main() -> None:
    shapes()
    changes()
    moves()
    errors()
    choices()
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        WORLD.Abort(1)
