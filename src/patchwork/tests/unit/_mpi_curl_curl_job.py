"""The curl-curl operator with AMS under ``mpirun -n N``: the rows split over the ranks.

The potential must be what the LU gives on one rank (``MPI.COMM_SELF``), which
every rank computes for itself: from the whole load (`CurlCurl.solve`), and from
the load summed on the owned edges (`CompositeEdges.edge_sum`,
`CurlCurl.solve_owned`, with AMS and the LU) and fetched back at every edge
(`CompositeEdges.fetch`). The face sum and fetch must reproduce a face field. Prints ``MPI_JOB_OK`` on rank 0 if the check
passes; a failed check aborts the job.
"""

from __future__ import annotations

import numpy as np
from maybempi import MPI

from patchwork import AMRHierarchy, CurlCurl
from patchwork.solvers.curl_curl import has_ams

WORLD = MPI.COMM_WORLD


def cube(comm) -> AMRHierarchy:
    mesh = AMRHierarchy(base_shape=(8, 8, 8), comm=comm)
    mesh.add_patch(level=1, box=((4, 12), (2, 10), (6, 14)))
    return mesh


def main() -> None:
    with_ams = has_ams()
    split = CurlCurl(
        cube(WORLD), beta=1.0, reluctivity=2.0, solver="ams" if with_ams else "lu"
    )
    lu = CurlCurl(cube(MPI.COMM_SELF), beta=1.0, reluctivity=2.0)
    edges = lu.edges
    middle = 0.5 * (
        edges.nodes.coordinates[edges.ends[:, 0]]
        + edges.nodes.coordinates[edges.ends[:, 1]]
    )
    current = np.where(
        edges.direction == 2, np.exp(-np.sum((middle - 0.5) ** 2, axis=1) / 0.02), 0.0
    )
    load = lu.load(current * edges.length)
    error = np.abs(split.solve(load) - lu.solve(load)).max()
    if error > 1e-8:
        print(
            f"[rank {WORLD.Get_rank()}] FAILED: AMS differs by {error:.2e}", flush=True
        )
        WORLD.Abort(1)
    reference = lu.solve(load)
    size = WORLD.Get_size()
    every = np.arange(edges.num_edges)
    solvers = [CurlCurl(cube(WORLD), beta=1.0, reluctivity=2.0)]
    if with_ams:
        solvers.append(split)
    for solver in solvers:
        spread = solver.edges.edge_sum(every)
        owned_load = spread.to_owned(load / size)  # every rank a share of the load
        owned = solver.solve_owned(owned_load)
        fetched = solver.edges.fetch(every)(owned)
        error = np.abs(fetched - reference).max()
        if error > 1e-8:
            print(
                f"[rank {WORLD.Get_rank()}] FAILED: solve_owned ({solver.solver}) "
                f"differs by {error:.2e}",
                flush=True,
            )
            WORLD.Abort(1)
    faces = split.faces
    flux = faces.reduction @ np.cos(np.arange(faces.num_faces, dtype=float))
    support = np.arange(faces.num_faces)
    summed = faces.face_sum(support)
    owned_flux = summed.to_owned(np.where(faces.hanging, 0.0, flux) / size)
    error = np.abs(faces.fetch(support)(owned_flux) - flux).max()
    total = np.abs(summed(flux / size) - flux).max()
    if error > 1e-12 or total > 1e-12:
        print(
            f"[rank {WORLD.Get_rank()}] FAILED: face sum/fetch {error:.2e} {total:.2e}",
            flush=True,
        )
        WORLD.Abort(1)
    if WORLD.Get_rank() == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
