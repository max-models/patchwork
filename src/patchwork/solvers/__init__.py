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

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

#: The module of each public name, imported when the name is first read.
_MODULES = {
    "AMGBackend": "patchwork.solvers.backends",
    "AMGSolver": "patchwork.solvers.backends",
    "AutoBackend": "patchwork.solvers.backends",
    "Backend": "patchwork.solvers.backends",
    "BlockFFT": "patchwork.solvers.block_fft",
    "BlockFFTBackend": "patchwork.solvers.block_fft",
    "BlockMultigrid": "patchwork.solvers.block_multigrid",
    "BlockMultigridBackend": "patchwork.solvers.block_multigrid",
    "BlockPoisson": "patchwork.solvers.block_poisson",
    "CellOperator": "patchwork.solvers.cell_operator",
    "CompositeMultigrid": "patchwork.solvers.multigrid",
    "CurlCurl": "patchwork.solvers.curl_curl",
    "CutCellOperator": "patchwork.solvers.cut_cell_operator",
    "DistributedMultigrid": "patchwork.solvers.distributed_multigrid",
    "DistributedMultigridBackend": "patchwork.solvers.distributed_multigrid",
    "FFTBackend": "patchwork.solvers.backends",
    "FluxSurfacePoisson": "patchwork.solvers.flux_surface_poisson",
    "JoinedPoisson": "patchwork.solvers.joined_poisson",
    "LUBackend": "patchwork.solvers.backends",
    "LineModes": "patchwork.solvers.line_modes",
    "LinearSystem": "patchwork.solvers.backends",
    "MultigridBackend": "patchwork.solvers.multigrid",
    "NodalPoisson": "patchwork.solvers.nodal_poisson",
    "PetscBackend": "patchwork.solvers.backends",
    "PetscSystem": "patchwork.solvers.distributed",
    "PolarPoisson": "patchwork.solvers.polar_poisson",
    "solve_nodal_poisson": "patchwork.solvers.nodal_poisson",
    "solve_poisson": "patchwork.solvers.poisson",
}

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


def __getattr__(name: str) -> Any:
    """Import a public name on first use, so that importing the package stays fast."""
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_MODULES[name]), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_MODULES})
