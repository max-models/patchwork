"""The multigrid split over the ranks: run under ``mpirun -n N`` (or on one rank).

One V-cycle of `DistributedMultigrid` must be what `CompositeMultigrid` gives on one rank
(``MPI.COMM_SELF``) for the same mesh, to round-off, and the solutions must agree; on
refined, periodic, singular and odd meshes, with bodies, in 1D, 2D, r-z and 3D, after a
new coefficient and after new reactions; and the owned deposit, solve, fetch and node sum
(`patchwork.spaces.owned`). Prints ``MPI_JOB_OK`` on rank 0 if all checks
pass; a failed check aborts the job.

The cycles agree to round-off with double values in the compiled one. With the argument
``single`` it keeps its single-precision values, as for users: the cycles then agree to
1e-5, the solutions as closely as in double.
"""

from __future__ import annotations

import sys
import traceback

import cunumpy as xp
import numpy as np
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    Dirichlet,
    DistributedMultigridBackend,
    EmbeddedDirichlet,
    MultigridBackend,
    Neumann,
    NodalPoisson,
)
from patchwork.solvers import multigrid

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()
#: How closely the cycles agree, by the values of the compiled one.
CYCLE_TOLERANCE = {np.float64: 1e-10, np.float32: 1e-5}


def check(condition: bool, message: str) -> None:
    if not condition:
        if SIZE == 1:
            raise AssertionError(message)
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def numbers(split: NodalPoisson, serial: NodalPoisson) -> np.ndarray:
    """The number in ``split`` of every node of ``serial``: the ranks' blocks of nodes."""
    here, there = (
        np.ravel_multi_index(
            tuple(np.asarray(s.nodes.lattice).T), tuple(serial.nodes._cells + 1)
        )
        for s in (split, serial)
    )
    order = np.argsort(here)
    check(np.array_equal(here[order], np.sort(there)), "the nodes differ")
    return order[np.searchsorted(here[order], there)]


def cycled(split: NodalPoisson, serial: NodalPoisson, values, solve=None) -> np.ndarray:
    """A cycle (or ``solve``) of ``split`` for ``values`` on the nodes of ``serial``, there."""
    place = numbers(split, serial)
    mine = np.zeros_like(values)
    mine[place] = values
    found = np.zeros_like(values)
    found[split.unknowns] = (solve or split.solver.cycle)(mine[split.rows])
    return found[place][serial.unknowns]


def check_pair(what: str, split: NodalPoisson, serial: NodalPoisson) -> None:
    """One cycle and one solve, the right-hand side the same on every rank."""
    mine, reference = split.solver, serial.solver
    check(mine.num_levels == reference.num_levels, f"{what}: the number of levels")
    values = np.zeros(serial.nodes.num_nodes)
    values[serial.unknowns] = np.random.default_rng(1).standard_normal(
        serial.unknowns.size
    )
    # the cycle is linear also for a singular operator, up to a constant
    expected = reference.cycle(values[serial.unknowns])
    found = cycled(split, serial, values)
    error = np.abs(found - expected).max() / np.abs(expected).max()
    check(
        error < CYCLE_TOLERANCE[multigrid.CYCLE_VALUES],
        f"{what}: the cycle differs by {error:.2e}",
    )
    check(
        np.array_equal(WORLD.bcast(found, root=0), found),
        f"{what}: rank {RANK} has another cycle than rank 0",
    )
    x = serial.nodes.coordinates.T
    source = np.exp(-sum((c - 0.45) ** 2 for c in x) / 0.05)
    place = numbers(split, serial)
    right = np.empty_like(source)
    right[place] = source
    potential, expected = split.solve(right), serial.solve(source)
    error = np.abs(potential[place] - expected).max() / max(
        np.abs(expected).max(), 1e-30
    )
    check(error < 1e-8, f"{what}: the solution differs by {error:.2e}")
    check(
        abs(mine.iterations - reference.iterations) <= 2,
        f"{what}: {mine.iterations} iterations, serial {reference.iterations}",
    )
    # the rows alone
    right = split.load @ right + split.constant
    local = mine.solve_local(right)
    check(
        np.allclose(
            local, potential[split.rows], rtol=0, atol=1e-9 * abs(expected).max()
        ),
        f"{what}: solve_local",
    )


def compare(
    what: str,
    build,
    *,
    gathered: int = 60,
    steps: int = 1,
    smoother: str = "gauss-seidel",
    **kwargs,
):
    """The cycles and the solutions of the split and the serial multigrid."""
    options = {"smoothing_steps": steps, "coarsest_unknowns": 30, "rtol": 1e-12}
    split = NodalPoisson(
        build(WORLD),
        backend=DistributedMultigridBackend(
            gathered_unknowns=gathered,
            num_threads=1,
            smoother=smoother,
            initial_guess="zero",
            **options,
        ),
        **kwargs,
    )
    serial = NodalPoisson(
        build(MPI.COMM_SELF),
        backend=MultigridBackend(smoother="gauss-seidel", num_threads=1, **options),
        **kwargs,
    )
    check_pair(what, split, serial)
    return split, serial


def check_default_smoother(what: str, build, *, gathered: int = 60, **kwargs) -> None:
    """The default (Chebyshev, FMG) split solve agrees with the serial one."""
    split = NodalPoisson(
        build(WORLD),
        backend=DistributedMultigridBackend(
            gathered_unknowns=gathered, num_threads=1, rtol=1e-12
        ),
        **kwargs,
    )
    serial = NodalPoisson(
        build(MPI.COMM_SELF),
        backend=MultigridBackend(smoother="gauss-seidel", num_threads=1, rtol=1e-12),
        **kwargs,
    )
    mine = split.solver
    check(mine.smoother == "chebyshev", f"{what}: default smoother")
    check(mine.initial_guess == "fmg", f"{what}: default initial guess")
    points = serial.nodes.coordinates.T
    source = np.exp(-sum((c - 0.45) ** 2 for c in points) / 0.05)
    place = numbers(split, serial)
    right = np.empty_like(source)
    right[place] = source
    potential, expected = split.solve(right)[place], serial.solve(source)
    scale = max(float(np.abs(expected).max()), 1.0)
    error = np.abs(potential - expected).max() / scale
    check(error < 1e-8, f"{what}: default solve differs by {error:.2e}")
    # the residual of the default solve is at the request tolerance
    rhs = split.load @ right + split.constant
    own = mine._own(rhs)
    if mine.singular:
        own = own - mine._sum([own.sum()])[0] / mine._numbering[0].size
    residual = own - mine._product(mine._solve(rhs, None))
    reference = float(np.sqrt(mine._sum([own @ own])[0]))
    relative = float(np.sqrt(mine._sum([residual @ residual])[0])) / reference
    check(relative < 2e-10, f"{what}: relative residual {relative:.2e}")


def rectangle(comm, base=(32, 24), patches=(), **kwargs) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=base, comm=comm, **kwargs)
    for level, box in patches:
        mesh.add_patch(level=level, box=box)
    return mesh


NESTED = ((1, ((16, 40), (12, 36))), (2, ((40, 64), (32, 56))))


def reactions(what: str, split: NodalPoisson, serial: NodalPoisson) -> None:
    """New reactions through the maps, and through a whole new operator."""
    place = numbers(split, serial)
    for seed in (3, 4):
        reaction = np.random.default_rng(seed).uniform(0, 40, serial.nodes.num_nodes)
        mine = np.empty_like(reaction)
        mine[place] = reaction
        for solver, given in ((split, mine), (serial, reaction)):
            solver.set_reaction(None)
            solver.solver.update_reaction(solver.volumes * given)
        values = np.random.default_rng(5).standard_normal(serial.nodes.num_nodes)
        expected = serial.solver.cycle(values[serial.unknowns])
        found = cycled(split, serial, values)
        error = np.abs(found - expected).max() / abs(expected).max()
        check(
            error < CYCLE_TOLERANCE[multigrid.CYCLE_VALUES],
            f"{what}: the cycle with a reaction differs by {error:.2e}",
        )
        found = cycled(
            split, serial, values, lambda b: split.solver.solve(b, rtol=1e-3)
        )
        expected = serial.solver.solve(values[serial.unknowns])
        error = np.abs(found - expected).max() / abs(expected).max()
        check(1e-12 < error < 1e-2, f"{what}: a loose solve is off by {error:.2e}")
        for solver, given in ((split, mine), (serial, reaction)):
            solver.set_reaction(given)
        check_pair(f"{what}, set_reaction", split, serial)


def owned() -> None:
    """The owned deposit, solve, fetch and node sum give what one rank gives."""
    faces = {"x_lower": Neumann(0.3)}
    split = NodalPoisson(
        rectangle(WORLD, patches=NESTED),
        faces=faces,
        backend=DistributedMultigridBackend(rtol=1e-12, gathered_unknowns=60),
    )
    serial = NodalPoisson(rectangle(MPI.COMM_SELF, patches=NESTED), faces=faces)
    nodes = split.nodes
    rng = np.random.default_rng(0)
    points, charges = rng.uniform(0, 1, (2, 3000)), rng.uniform(0, 1, 3000)
    summed = xp.to_numpy(serial.nodes.deposit(points, charges))
    mine = slice(RANK, None, SIZE)
    charge = nodes.deposit_owned(points[:, mine], charges[mine])
    place = numbers(split, serial)
    ordered = np.empty_like(summed)
    ordered[place] = summed
    reduced = (nodes.reduction.T @ ordered)[nodes.owned]
    check(np.allclose(charge, reduced, rtol=0, atol=1e-10), "deposit_owned")
    everywhere = np.arange(nodes.num_nodes)
    potential = nodes.fetch(place)(split.solve_owned(charge))
    expected = serial.solve(charge=summed)
    error = np.abs(potential - expected).max() / np.abs(expected).max()
    check(error < 1e-8, f"the owned solve and the fetch differ by {error:.2e}")
    raw = xp.to_numpy(nodes.deposit(points[:, mine], charges[mine]))
    support = everywhere[::-1]
    total = nodes.node_sum(support)
    check(
        np.allclose(total(raw[support]), ordered[support], rtol=0, atol=1e-10),
        "node_sum",
    )
    check(
        np.allclose(total.to_owned(raw[support]), reduced, rtol=0, atol=1e-10),
        "to_owned",
    )


def check_warm_start(what: str, build, **kwargs) -> None:
    """Solves of a moving source from the last solutions: fewer iterations, the same answer."""
    split, serial = (
        NodalPoisson(build(comm), backend=backend, **kwargs)
        for comm, backend in (
            (
                WORLD,
                DistributedMultigridBackend(
                    gathered_unknowns=60, num_threads=1, rtol=1e-12, warm_start=3
                ),
            ),
            (MPI.COMM_SELF, MultigridBackend(num_threads=1, rtol=1e-12)),
        )
    )
    x = split.nodes.coordinates.T
    place = numbers(split, serial)
    counts = []
    for step in range(6):
        source = np.exp(-sum((c - 0.4 - 0.005 * step) ** 2 for c in x) / 0.05)
        found = split.solve(source)
        counts.append(split.solver.iterations)
        expected = serial.solve(source[place])
        error = np.abs(found[place] - expected).max() / np.abs(expected).max()
        check(error < 1e-9, f"{what}: step {step} differs by {error:.2e}")
    check(max(counts[4:]) < counts[0], f"{what}: iterations {counts}")


def cases() -> None:
    owned()
    faces = {"x_lower": Neumann(0.3), "x_upper": Dirichlet(lambda x, y: 1.0 + y)}
    pair = compare("a rectangle", rectangle, faces=faces, steps=2)
    check(pair[0].solver.num_distributed > 0, "no level is split")
    reactions("a rectangle", *pair)
    # a new coefficient keeps the interpolations
    pair = compare("a nested mesh", lambda c: rectangle(c, patches=NESTED), faces=faces)
    for solver in pair:  # each on the leaf cells it holds
        x, y = solver.nodes.cell_centers.T
        solver.set_coefficient(1.0 + x * y)
    check_pair("a nested mesh, a coefficient", *pair)
    for solver in pair:
        solver.set_coefficient(None)
    reactions("a nested mesh", *pair)

    compare(
        "periodic",
        lambda c: rectangle(c, patches=NESTED, periodic=(False, True)),
        faces=faces | {"x_lower": Dirichlet(0.0)},
    )
    neumann = {f: Neumann(0.0) for f in ("x_lower", "x_upper", "y_lower", "y_upper")}
    pair = compare("singular", rectangle, faces=neumann)
    # a reaction makes the operator regular, for the multigrid too
    weights = np.asarray(pair[0].volumes) * 5.0
    pair[0].solver.update_reaction(weights)
    check(not pair[0].solver.singular, "a reaction leaves the operator singular")
    ones = pair[0].solver.solve(weights[pair[0].rows])
    check(np.abs(ones - 1.0).max() < 1e-8, "the constants are not a solution")

    body = EmbeddedDirichlet(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.52) ** 2 < 0.13**2, -1.0
    )
    pair = compare(
        "a body", lambda c: rectangle(c, patches=NESTED), embedded=[body], faces=faces
    )
    reactions("a body", *pair)
    # two coarse nodes in the smaller disc reach the same single free fine node
    discs = [
        EmbeddedDirichlet(
            lambda p, x=x, y=y, r=r: (p[0] - x) ** 2 + (p[1] - y) ** 2 < r * r, 1.0
        )
        for x, y, r in ((0.61378, 0.33336, 0.19603), (0.30585, 0.30855, 0.09386))
    ]
    corners = ((0, 4), (16, 28)), ((4, 12), (4, 16)), ((16, 24), (0, 4))
    patches = [(1, box) for box in (*corners, ((16, 28), (16, 28)))]

    def patched(comm) -> AMRHierarchy:
        return rectangle(comm, (16, 16), patches)

    pair = compare("two discs", patched, embedded=discs)
    reactions("two discs", *pair)
    check_default_smoother("default two discs", patched, embedded=discs)
    # an odd number of cells: coarsened on the node lattice
    pair = compare("odd", lambda c: rectangle(c, base=(33, 26)), embedded=[body])
    reactions("odd", *pair)
    compare(
        "r-z",
        lambda c: rectangle(c, geometry="cylindrical", patches=NESTED),
        faces={"y_lower": Neumann(0.3)},
        metric="cylindrical",
    )
    # base boxes on their own ranks, with odd bounds
    compare(
        "boxes",
        lambda c: rectangle(
            c,
            base_boxes=[((0, 13), (0, 24)), ((13, 32), (0, 24))],
            base_ranks=[0, SIZE - 1] if c is WORLD else None,
        ),
        faces=faces,
    )
    compare(
        "a line",
        lambda c: rectangle(c, base=(128,), patches=((1, ((100, 160),)),)),
        gathered=40,
    )

    def box(comm) -> AMRHierarchy:
        return rectangle(comm, (12, 12, 16), ((1, ((6, 18), (4, 16), (8, 20))),))

    ball = EmbeddedDirichlet(lambda p: sum((c - 0.3) ** 2 for c in p) < 0.15**2, 2.0)
    pair = compare("3D", box, faces={"z_lower": Neumann(0.3)}, gathered=200)
    reactions("3D", *pair)
    pair = compare("3D with a body", box, embedded=[ball], gathered=200)
    reactions("3D with a body", *pair)
    # everything on every rank: only the Krylov iteration is split
    compare("gathered", rectangle, faces=faces, gathered=10**6)
    # more ranks than fit: some hold no unknowns
    compare("tiny", lambda c: rectangle(c, base=(4, 2)), gathered=1)

    def mapped(comm) -> AMRHierarchy:
        return rectangle(
            comm, base=(24, 24), patches=((1, ((8, 16), (8, 16))),), map="core_disc"
        )

    compare("mapped", mapped, gathered=60, steps=1)
    # the default smoother (Chebyshev in single precision, FMG initial guess)
    check_default_smoother("default mapped", mapped, gathered=60)
    check_default_smoother("default rectangle", rectangle, faces=faces)
    check_default_smoother(
        "default periodic",
        lambda c: rectangle(c, patches=NESTED, periodic=(False, True)),
        faces=faces | {"x_lower": Dirichlet(0.0)},
    )
    check_default_smoother(
        "default singular",
        rectangle,
        faces={f: Neumann(0.0) for f in ("x_lower", "x_upper", "y_lower", "y_upper")},
    )
    check_default_smoother(
        "default body",
        lambda c: rectangle(c, patches=NESTED),
        embedded=[body],
        faces=faces,
    )
    check_default_smoother(
        "default tiny", lambda c: rectangle(c, base=(4, 2)), gathered=1
    )
    check_default_smoother(
        "default 3D", box, faces={"z_lower": Neumann(0.3)}, gathered=200
    )

    check_warm_start("a nested mesh, warm", lambda c: rectangle(c, patches=NESTED))
    check_warm_start("a singular mesh, warm", rectangle, faces=neumann)

    solver = NodalPoisson(
        rectangle(WORLD), backend=DistributedMultigridBackend(max_iterations=1)
    )
    try:
        solver.solve(np.ones(solver.nodes.num_nodes))
    except RuntimeError as error:
        check("did not converge" in str(error), str(error))
    else:
        check(False, "one iteration is enough")

    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


def main(values: type = np.float64) -> None:
    """Every case, with ``values`` in the matrices of the compiled cycle."""
    before, multigrid.CYCLE_VALUES = multigrid.CYCLE_VALUES, values
    try:
        cases()
    finally:
        multigrid.CYCLE_VALUES = before


if __name__ == "__main__":
    try:
        main(np.float32 if "single" in sys.argv[1:] else np.float64)
    except BaseException:
        traceback.print_exc()
        WORLD.Abort(1)
