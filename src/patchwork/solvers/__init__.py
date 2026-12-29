"""The solver layer: operators assembled on the spaces and their linear solves.

`nodal_poisson` (`NodalPoisson` on the node space), `cell_operator`
(`CellOperator` on the cell space), `cut_cell_operator` (`CutCellOperator`:
conservative cut-cell diffusion with small-cell redistribution), `curl_curl`
(`CurlCurl` on the edge space, with hypre's AMS), `backends` (the linear
solvers behind them:
LU, PETSc, FFT, AMG), `multigrid` (geometric multigrid over the patches),
`distributed_multigrid` (the same with its rows split over the ranks),
`distributed` (the PETSc system distributed by rows) and
`block_poisson` (`BlockPoisson`: a uniform grid split into blocks over the ranks,
solved by PETSc, by `block_multigrid` or, for a box without bodies, by the
distributed transforms of `block_fft`), `polar_poisson` (`PolarPoisson`: a direct solve
on the polar splines of a disc, column or torus) and
`poisson` (the legacy cell-centred Poisson solve).
"""

from patchwork.solvers.backends import (
    AMGBackend,
    AMGSolver,
    AutoBackend,
    Backend,
    FFTBackend,
    LinearSystem,
    LUBackend,
    PetscBackend,
)
from patchwork.solvers.block_fft import BlockFFT, BlockFFTBackend
from patchwork.solvers.block_multigrid import BlockMultigrid, BlockMultigridBackend
from patchwork.solvers.block_poisson import BlockPoisson
from patchwork.solvers.cell_operator import CellOperator
from patchwork.solvers.curl_curl import CurlCurl
from patchwork.solvers.cut_cell_operator import CutCellOperator
from patchwork.solvers.distributed import PetscSystem
from patchwork.solvers.distributed_multigrid import (
    DistributedMultigrid,
    DistributedMultigridBackend,
)
from patchwork.solvers.flux_surface_poisson import FluxSurfacePoisson
from patchwork.solvers.joined_poisson import JoinedPoisson
from patchwork.solvers.line_modes import LineModes
from patchwork.solvers.multigrid import CompositeMultigrid, MultigridBackend
from patchwork.solvers.nodal_poisson import NodalPoisson, solve_nodal_poisson
from patchwork.solvers.poisson import solve_poisson
from patchwork.solvers.polar_poisson import PolarPoisson

__all__ = [
    "AMGBackend",
    "AMGSolver",
    "AutoBackend",
    "Backend",
    "BlockFFT",
    "BlockFFTBackend",
    "BlockMultigrid",
    "BlockMultigridBackend",
    "BlockPoisson",
    "CellOperator",
    "CutCellOperator",
    "CompositeMultigrid",
    "CurlCurl",
    "DistributedMultigrid",
    "DistributedMultigridBackend",
    "FFTBackend",
    "LUBackend",
    "LineModes",
    "LinearSystem",
    "MultigridBackend",
    "FluxSurfacePoisson",
    "JoinedPoisson",
    "NodalPoisson",
    "PetscBackend",
    "PetscSystem",
    "PolarPoisson",
    "solve_nodal_poisson",
    "solve_poisson",
]
