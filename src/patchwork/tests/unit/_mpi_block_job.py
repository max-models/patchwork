"""The block-split Poisson solve (`BlockPoisson`): run under ``mpirun -n N``.

Every rank solves for the nodes of its block of a uniform grid; the potential
must be what `NodalPoisson` gives for the whole grid on one rank
(``MPI.COMM_SELF``), which every rank computes for itself. The cases: a
periodic axis with a body across its seam, a Neumann body, the r-z plane and
3D; every split of the ranks over the axes; the block multigrid
(`BlockMultigrid`) and, where petsc4py is, PETSc; and boxes without bodies by
the distributed FFT (`BlockFFT`). Prints ``MPI_JOB_OK`` on rank 0 if
all checks pass; a failed check aborts the job.
"""

from __future__ import annotations

import itertools

import mpiarray as mpa
import numpy as np
from maybempi import MPI

from patchwork import (
    AMRHierarchy,
    BlockFFTBackend,
    BlockMultigridBackend,
    BlockPoisson,
    Dirichlet,
    EmbeddedDirichlet,
    EmbeddedNeumann,
    Neumann,
    NodalPoisson,
    PetscBackend,
)
from patchwork.solvers.distributed import has_petsc

# the block multigrid down to a coarsest level of a few nodes: several levels here
BACKENDS = {
    "block multigrid": lambda: BlockMultigridBackend(rtol=1e-12, coarsest_nodes=50),
}
if has_petsc():
    BACKENDS["petsc"] = lambda: PetscBackend(rtol=1e-12)

WORLD = MPI.COMM_WORLD
SIZE = WORLD.Get_size()
RANK = WORLD.Get_rank()


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[rank {RANK}] FAILED: {message}", flush=True)
        WORLD.Abort(1)


CASES = {
    "periodic seam": dict(
        shape=(33, 25),
        periodic=(False, True),
        bounds=((0.0, 1.0), (0.0, 0.75)),
        faces={
            "x_lower": Dirichlet(lambda x, y: np.sin(2 * np.pi * y / 0.75)),
            "x_upper": Neumann(0.3),
        },
        embedded=[
            EmbeddedDirichlet(
                lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.05) ** 2 < 0.2**2, 1.0
            )
        ],
    ),
    "neumann body": dict(
        shape=(29, 31),
        periodic=(False, False),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        faces={"y_upper": Neumann(-0.2)},
        embedded=[
            EmbeddedNeumann(
                lambda p: (p[0] - 0.4) ** 2 + (p[1] - 0.6) ** 2 < 0.15**2, 0.5
            )
        ],
    ),
    "r-z": dict(
        shape=(21, 17),
        periodic=(False, False),
        bounds=((0.0, 1.0), (0.0, 2.0)),
        faces={"y_lower": Dirichlet(1.0), "y_upper": Neumann(0.0)},
        embedded=[],
        geometry="cylindrical",
    ),
    "3d": dict(
        shape=(13, 11, 9),
        periodic=(True, False, False),
        bounds=((0.0, 1.0), (0.0, 1.0), (0.0, 0.8)),
        faces={"z_upper": Dirichlet(lambda x, y, z: x + y)},
        embedded=[
            EmbeddedDirichlet(
                lambda p: (
                    np.linalg.norm(p - np.array([[0.9], [0.5], [0.4]]), axis=0) < 0.25
                ),
                -1.0,
            )
        ],
    ),
}


#: Boxes without bodies, which the distributed FFT (`BlockFFT`) also solves.
FFT_CASES = {
    "fft slab": dict(
        shape=(17, 12, 10),
        periodic=(False, True, True),
        bounds=((0.0, 1.0), (0.0, 0.8), (0.0, 0.7)),
        faces={"x_upper": Dirichlet(lambda x, y, z: 1.0 + y * z)},
        embedded=[],
    ),
    # fewer than 2 x ranks nodes along the lines: only where the blocks' cut of x is kept
    "fft few nodes": dict(
        shape=(5, 12, 10),
        periodic=(False, True, True),
        bounds=((0.0, 1.0), (0.0, 0.8), (0.0, 0.7)),
        faces={"x_upper": Dirichlet(lambda x, y, z: 1.0 + y * z)},
        embedded=[],
    ),
    "fft neumann": dict(
        shape=(13, 15),
        periodic=(False, False),
        bounds=((0.0, 1.0), (0.0, 1.2)),
        faces={"y_lower": Neumann(0.3), "y_upper": Neumann(-0.2)},
        embedded=[],
    ),
    "fft odd periodic": dict(
        shape=(11, 9),
        periodic=(True, False),
        bounds=((0.0, 1.0), (0.0, 1.0)),
        faces={},
        embedded=[],
    ),
}


#: The distributed FFT in double and in single precision (round-off about 1e-7).
FFT_BACKENDS = {
    "block fft": BlockFFTBackend,
    "block fft single": lambda: BlockFFTBackend(precision="single"),
}


def process_grids(ndim: int) -> list[tuple[int, ...]]:
    """Every way to split the ranks over ``ndim`` axes."""
    divisors = [d for d in range(1, SIZE + 1) if SIZE % d == 0]
    return [
        grid
        for grid in itertools.product(divisors, repeat=ndim)
        if int(np.prod(grid)) == SIZE
    ]


def main() -> None:
    for name, case in {**CASES, **FFT_CASES}.items():
        backends = FFT_BACKENDS if name in FFT_CASES else BACKENDS
        shape, periodic = case["shape"], case["periodic"]
        geometry = case.get("geometry", "cartesian")
        cells = tuple(n if p else n - 1 for n, p in zip(shape, periodic, strict=True))
        whole = NodalPoisson(
            AMRHierarchy(
                base_shape=cells,
                bounds=case["bounds"],
                periodic=periodic,
                comm=MPI.COMM_SELF,
                geometry=geometry,
            ),
            faces=case["faces"],
            embedded=case["embedded"],
            metric=geometry,
        )
        hierarchy = whole.nodes.hierarchy
        numbers = whole.nodes.patch_nodes(hierarchy.patches[0])
        numbers = numbers[tuple(slice(0, n) for n in shape)]
        coordinates = whole.nodes.coordinates
        source = np.cos(3 * coordinates[:, 0]) * (1 + coordinates[:, 1] ** 2)
        reference = whole.solve(source)[numbers]
        orders = [tuple(range(len(shape)))]
        if name == "r-z":
            orders.append((1, 0))  # the layout with the radius second, as picnic's
        for axes, grid, backend in itertools.product(
            orders, process_grids(len(shape)), backends
        ):
            # the layout's axes in the order ``axes`` gives
            back = tuple(int(a) for a in np.argsort(axes))
            layout = mpa.Layout(
                tuple(shape[a] for a in back),
                comm=WORLD,
                periodic=tuple(periodic[a] for a in back),
                process_grid=grid,
            )
            if name == "fft few nodes" and shape[0] < 2 * grid[0]:
                kinds = ["dirichlet", "periodic", "periodic"]
                reason = BlockFFTBackend.refuses(
                    kinds, shape=shape, size=SIZE, grid=grid
                )
                check(reason is not None, f"{name} on {grid}: not refused")
                continue
            block = BlockPoisson(
                layout,
                case["bounds"],
                periodic=periodic,
                geometry=geometry,
                faces=case["faces"],
                embedded=case["embedded"],
                backend=backends[backend](),
                axes=axes,
            )
            own = tuple(slice(*bounds) for bounds in layout.index_bounds)
            expected = np.transpose(reference, back)[own]
            potential = block.solve(np.transpose(source[numbers], back)[own])
            error = np.abs(potential - expected).max() / np.abs(reference).max()
            check(
                error < (1e-5 if "single" in backend else 1e-8),
                f"{name} on {grid}, axes {axes}, {backend}: differs by {error:.2e}",
            )
            check(
                block.num_unknowns == whole.free.size,
                f"{name} on {grid}: {block.num_unknowns} unknowns, "
                f"not {whole.free.size}",
            )
            check(
                block.matrix.shape[0] == int(np.prod(potential.shape)),
                f"{name} on {grid}: rank {RANK} holds rows of other blocks",
            )

    if RANK == 0:
        print("MPI_JOB_OK", flush=True)


if __name__ == "__main__":
    main()
