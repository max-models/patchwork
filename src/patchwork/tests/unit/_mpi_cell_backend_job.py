"""CellOperator's iterative backends refuse more than one rank; auto takes the LU.

Run under ``mpirun -n N`` (N >= 2). Prints ``MPI_JOB_OK`` on rank 0 if all checks
pass.
"""

from __future__ import annotations

from maybempi import MPI

from patchwork import AMRHierarchy, CellOperator

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


def main() -> None:
    check(SIZE >= 2, "the job needs at least two ranks")
    mesh = AMRHierarchy(base_shape=(8, 8), comm=WORLD)
    for backend in ("multigrid", "amg"):
        try:
            CellOperator(mesh, reaction=1.0, backend=backend)
        except ValueError as error:
            check("one rank" in str(error), f"{backend}: {error}")
        else:
            check(False, f"{backend} did not refuse {SIZE} ranks")
    automatic = CellOperator(mesh, reaction=1.0, backend="auto")
    check(
        automatic._chosen_backend.name == "lu",
        f"auto chose {automatic._chosen_backend.name} on {SIZE} ranks",
    )
    automatic.solve(1.0)
    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
