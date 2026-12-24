# Spike 7.5 prototypes: cut-cell redistribution and 1D subcycling

Scratch prototypes for issue #1604 (no production code changes).

- `cutcell_diffusion.py`: 1D/2D cut-cell finite-volume diffusion with fluid
  volume fractions, face apertures, embedded Dirichlet boundary conductance,
  AMReX EB's flux-redistribution formula, diagonal scaling, and a merged-cell
  reference; measures conservation, conditioning, convergence, explicit
  stability and timing for slivers 1e-6..1e-12.
- `subcycling_1d.py`: minimal 1D two-level subcycling loop built on
  `AMRHierarchy`, `exchange_halos(level=, below=)` and `FluxRegister`; tests
  ratio 2 and 3, exact linear-in-time halo interpolation, conservation,
  first-order convergence and timing on one CPU rank.
- `DESIGN.md`: measured results, AMReX semantics/options, pitfalls, and
  interface recommendations for #1598, #1616, #1617 and #1599.

Run on one CPU rank from the repository root:

```sh
uv run python prototypes/cutcell_subcycling/cutcell_diffusion.py
uv run python prototypes/cutcell_subcycling/subcycling_1d.py
```
