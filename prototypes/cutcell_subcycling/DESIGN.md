# Spike 7.5 design note: cut-cell redistribution and subcycling

One CPU rank, NumPy/SciPy; no GPU use; no production files changed.
Prototype location: `prototypes/cutcell_subcycling/` on scratch branch
`max/amrex-spike-cutcells`; commands in the README.

## Measured results

### 1D cut-cell diffusion, Dirichlet at x=0 and embedded boundary x_b

`N=32`, `-u''=1`, exact `u=x(x_b-x)/2`; fluid fraction `theta` of the last cell
(distance from its centroid to the embedded wall `theta*h/2`). Condition number
of the unmodified FV matrix, of the Jacobi-scaled matrix `D L D`, direct solve
residual, max error and boundary-source balance (`sum(Lu) = boundary flux`):

| theta | cond(L) | cond(DLD) | residual | max error | balance |
|---|---|---|---|---|---|
| 1 | 4.15e2 | 4.14e2 | 8.9e-15 | 1.22e-4 | 1.1e-16 |
| 1e-1 | 2.16e3 | 3.91e2 | 1.0e-14 | 1.22e-4 | 1.1e-16 |
| 1e-3 | 1.95e5 | 3.89e2 | 9.8e-15 | 1.22e-4 | 2.3e-16 |
| 1e-6 | 1.95e8 | 3.89e2 | 8.5e-15 | 1.22e-4 | 1.1e-16 |
| 1e-9 | 1.95e11 | 3.89e2 | 8.5e-15 | 1.22e-4 | 2.3e-16 |
| 1e-12 | 1.96e14 | 3.89e2 | 8.5e-15 | 1.22e-4 | 2.3e-16 |

`cond(L)` scales as `1/theta` (1.96e14 at 1e-12), while `cond(DLD)` stays
bounded at 389 and the direct solve residual remains round-off. The 1D
operator with this cut-cell distance is second order for the quadratic exact
solution: max errors `4.88e-4, 1.22e-4, 3.05e-5, 7.63e-6` at `N=16,32,64,128`
(orders 2.000, 2.000, 2.000) with `theta=0.37`.

Merged-cell reference (fold the cut cell into its full neighbour, boundary at
its combined centroid): `N=32` errors `3.28e-4` (`theta=1`), `1.33e-4` (`0.1`),
`1.18e-4` (`1e-6`, `1e-12`); residual 1e-14; condition 4.15e2..4.90e2 for all
`theta`.

### AMReX EB flux redistribution on explicit diffusion

Formula from `Src/EB/AMReX_EB_FluxRedistribute.cpp` (`divnc` weighted average of
connected fluid neighbours, `optmp=(1-vfrac)(divnc-divc)`, `delm=-vfrac*optmp`,
redistribute `delm/sum(vfrac)` to connected neighbours). `N=16`, 1D:

| theta | dt_raw | dt_flux_redistributed | gain | mass leak of correction |
|---|---|---|---|---|
| 1 | 1.95e-3 | 1.95e-3 | 1.0 | 0 |
| 1e-1 | 3.58e-5 | 3.74e-4 | 1.05e1 | 6.7e-16 |
| 1e-3 | 3.90e-9 | 3.90e-6 | 1.00e3 | 4.5e16 (round-off) |
| 1e-6 | 3.91e-15 | 3.91e-9 | 1.00e6 | 8.1e-16 |
| 1e-12 | 3.91e-27 | 3.91e-15 | 1.00e12 | 3.5e-16 |

The correction conserves mass to round-off (leak `<= 8.1e-16`) and lifts the
explicit `dt` by only `~1/theta`, not to a constant: `dt_redistributed` still
falls as `theta`. Reason: for elliptic diffusion the cut cell's embedded
Dirichlet conductance scales as `1/theta`, and AMReX FluxRedist leaves
`theta*divc` in the cut cell, so a `1/theta` stiffness remains. For explicit
hyperbolic advection (where the flux does not contain a `1/theta` wall term)
this scheme is the right conservative fix; for an elliptic cut-cell operator
with Dirichlet walls it is not sufficient on its own. Jacobi scaling or
eliminating/merging small cells below a threshold removes the `1/theta`
conditioning (above), while keeping the conservative flux balance.

### 2D cut-cell prototype (rectangular body, zero-volume cells, corner/face)

Body `[0,0.4]x[0,0.4]` touches the lower-left corner and both domain faces;
constant source, Dirichlet outer/embedded faces (`N=8,16,32`): fluid cells
55/220/880, cut 7/13/25, body (zero-volume) 9/36/144, min fluid fraction
0.8/0.6/0.2, build 0.58/3.4/3.7 ms, sparse solve 0.093/0.52/1.15 ms, residual
9.4e-16/3.9e-15/1.5e-14; condition 19.3 (N=8) and 74.8 (N=16) with no small
fractions. Sliver strip body `[0,bx]x[0.26,0.74]` (touches left domain face),
`N=16`, `bx=(k+1-eps)h`: theta 1e-1..1e-12 gives cond `1.55e2, 1.10e4, 1.10e7,
1.10e10, 1.10e13` (scaled condition constant `43.27`), direct residual
`2.1e-15..1.9e-15`, 214 fluid cells, all in <=0.004 s assembly + <=0.0012 s
solve for N=32. A grid-aligned body edge is a gap of this prototype: the
embedded area list must include faces on grid lines, not only cut cells.

### 1D two-level subcycling prototype (`subcycling_1d.py`)

`AMRHierarchy(refinement_ratio=ratio)`, periodic line, level 1 patch, upwind
advection, `dt_coarse = ratio*dt_fine`, linear coarse time interpolation into
`u_between` for `exchange_halos(level=1, below="u_between")`,
`FluxRegister.update` per level and `reflux` after the fine substeps:

- linear-in-space and linear-in-time field: halo max error `0.0` at theta
  `0, 0.25, 0.5, 0.75, 1` (ratio 2);
- ratio 2, 200 coarse steps: relative integral drift `0.0` (< round-off),
  0.178 ms/coarse step; ratio 3, 120 steps: drift `0.0`, 0.230 ms/coarse step;
- first-order upwind convergence on the periodic line: L1 errors
  `2.74e-2, 1.38e-2, 6.95e-3` at `N=16,32,64`, orders 0.986 and 0.993.

This matches the 6.4 driver already implemented in PR #155 (AMReX `Amr`
ordering: coarse advance, fine substeps, reflux; ratios 2 and 3; exact
linear-in-time fill). AMReX subcycling example read/run in 6.4:
`Tests/Amr/Advection_AmrLevel/Source/AmrLevelAdv.cpp` and
`Src/Amr/AMReX_Amr.cpp` one-step ordering; our AMReX `AmrLevel` driver on the
same 16x16+patch case gave final field diff 8.9e-16, time table [20,40],
AMReX 0.00067-0.00086 s vs patchwork 0.0091-0.0097 s per 20 steps.

## AMReX EB sources read (built study AMReX has `AMReX_EB=OFF`)

- `Src/EB/AMReX_EB_FluxRedistribute.cpp`: flux redistribution formula, uniform
  grid requirement, single-valued cut-cell flag, 8/26-neighbour connectivity,
  `amrex_eb_get_reredistribution_threshold()` default 1e-14.
- `Src/EB/AMReX_EB_RedistributionApply.cpp` / `.H`: `redistribution_type`
  options `"NoRedist"`, `"FluxRedist"`, `"StateRedist"`, `target_volfrac=0.5`,
  `srd_max_order=2`; `ApplyRedistribution` single level and
  `ApplyMLRedistribution` with coarse-fine flux-register hooks.
- `Src/EB/AMReX_EB_StateRedistribute.cpp`, `AMReX_EBFluxRegister.cpp`:
  state redistribution and reflux/reredistribution threshold.
- EB examples/tests inspected: `Tests/LinearSolvers/CellEB` (box, sphere,
  two_spheres, flower, rotated_box geometry inputs), `Tests/EB/CNS`,
  `Tests/LinearSolvers/EBConvergenceTest`. The study build was configured
  `AMReX_EB=OFF`, so they were read, not executed; build an EB-enabled AMReX
  for 6.2/6.3 scorecard comparisons.

## Interface recommendations for 6.1-6.4

1. **6.1 (#1598)**: expose on `CutCellGeometry` per leaf cell: fluid volume
   fraction/volume, fluid centroid, outward normal, embedded boundary area and
   centroid per cell/face (including boundary faces on grid-aligned faces),
   face aperture and centroid, and cell/face connectivity masks used by state
   redistribution. The prototype's corner/face cases need cell-level cut-edge
   areas, not just volume fractions.
2. **6.2 (#1616)**: make small-cell stabilization an explicit part of
   `CutCellOperator`, not only a post-processing of the divergence. Recommended
   default for elliptic operators: assemble the conservative symmetric
   FV matrix with cut-cell areas/volume fractions, then use (a) diagonal
   (Jacobi/row) scaling so iterative backends see a bounded condition number
   (`1.96e14 -> 3.89e2` in 1D), and/or (b) eliminate/merge cells with
   `theta < theta_min` (e.g. 1e-8, configurable) into their best-connected
   fluid neighbour, keeping the wall area and source sum. Offer
   `redistribution="flux"` (AMReX FluxRedist: mass conservative, helps
   explicit advection but leaves `1/theta` for Dirichlet diffusion),
   `"state"`/`"merge"` and `"none"`; test slivers to 1e-12 with condition
   number bound and round-off conservation. Add a grid-aligned embedded face
   test to 6.2 so the wall condition is not lost.
3. **6.3 (#1617)**: multigrid/AMG/PETSc preconditioners should receive the
   scaled/eliminated operator; markers in body cells get zero weight and near
   cut faces use fluid centroid/aperture weights; floating bodies use the
   conservative boundary flux computed from the same boundary areas.
4. **6.4 (#1599)**: the 6.4 driver already matches the subcycling semantics and
   supports ratio 2 and 3, time-interpolated halos and `FluxRegister`; no change
   needed from this spike. For coupled cut-cell time stepping, call the
   stabilized 6.2 operator inside the same callback; explicit FluxRedist
   remains useful for hyperbolic updates, not as the elliptic small-cell
   cure.
5. **Split**: keep 6.1 -> 6.2 -> 6.3 and 6.4 independent; the spike supports
   the split, with the added 6.2 clause "bounded condition for 1e-12 slivers"
   and explicit boundary-face data requirement in 6.1. No GPU/threads/MPI
   changes were prototyped here (one-rank CPU); 6.2/6.3 should repeat the
   sliver test on 2-4 ranks and threaded kernels later.
