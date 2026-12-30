"""Run under ``mpirun -n N``: joined blocks on several ranks give the serial potential."""

from __future__ import annotations

import numpy as np
from mpi4py import MPI

from patchwork import AMRHierarchy, JoinedPoisson, SquareRingMap


def potentials(comm):
    """The core and the ring around it, refined on one side of their join."""
    core = AMRHierarchy((8, 8), ((-0.125, 0.125),) * 2, comm=comm)
    ring = AMRHierarchy(
        (4, 32),
        ((0.0, 2.0), (0.0, 4.0)),
        periodic=(False, True),
        map=SquareRingMap(inner=0.125, radius=0.2, outer=0.25),
        comm=comm,
    )
    ring.add_patch(level=1, box=((0, 4), (0, 64)))
    square = ("x_lower", "x_upper", "y_lower", "y_upper")
    joins = [((0, square), (1, "x_lower"))]
    solver = JoinedPoisson([core, ring], joins)
    sources = [np.cos(9.0 * b.nodes.coordinates.sum(axis=1)) for b in solver.blocks]
    found = solver.solve(sources)
    order = [np.lexsort(np.round(b.nodes.coordinates, 9).T) for b in solver.blocks]
    flux = solver.flux(0, found, sources)
    # numbers that a sum over the ranks would multiply by their number
    totals = [*flux, solver.matrix.diagonal().sum()]
    return [u[k] for u, k in zip(found, order, strict=True)], totals


def cylindrical(comm):
    """Two halves of a cylinder cut in z, the upper one finer."""
    meshes = [
        AMRHierarchy(shape, ((0.0, 1.0), z), geometry="cylindrical", comm=comm)
        for shape, z in (((8, 4), (0.0, 0.5)), ((16, 8), (0.5, 1.0)))
    ]
    joins = [((0, "y_upper"), (1, "y_lower"))]
    solver = JoinedPoisson(meshes, joins, mass="lumped")
    sources = [np.cos(3.0 * b.nodes.coordinates.sum(axis=1)) for b in solver.blocks]
    found = solver.solve(sources)
    order = [np.lexsort(np.round(b.nodes.coordinates, 9).T) for b in solver.blocks]
    totals = [*solver.flux(0, found, sources), solver.matrix.diagonal().sum()]
    return [u[k] for u, k in zip(found, order, strict=True)], totals


world = MPI.COMM_WORLD
assert world.Get_size() > 1
for case in (potentials, cylindrical):
    parallel, totals = case(world)
    # not ``None``, which is the world communicator again
    serial, expected = case(MPI.COMM_SELF)
    for a, b in zip(parallel, serial, strict=True):
        np.testing.assert_allclose(a, b, atol=1.0e-13)
    np.testing.assert_allclose(totals, expected, rtol=1.0e-10)
if world.Get_rank() == 0:
    print("MPI_JOB_OK")
