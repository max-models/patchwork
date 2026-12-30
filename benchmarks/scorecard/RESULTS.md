# Solver scorecard results

One run on `devel` on 2026-12-30 with

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \
  benchmarks/scorecard/scorecard.py --json results.json --markdown RESULTS.md
```

Times are milliseconds on one rank and one thread; a single run scatters by a few percent.

| Case | Backend | Unknowns | Path | Setup (ms) | First solve (ms) | Repeat solve (ms) | Iterations |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| box-2d-uniform | auto | 2209 | auto -> FFT on a uniform box [FFTSolver] | 3.88 | 0.18 | 0.07 | - |
| box-2d-uniform | lu | 2209 | lu [LaggedLU] | 4.59 | 0.16 | 0.10 | - |
| box-2d-uniform | fft | 2209 | fft [FFTSolver] | 2.44 | 0.12 | 0.06 | - |
| box-2d-uniform | multigrid | 2209 | multigrid [StencilMultigrid] | 4.06 | 0.80 | 0.70 | 9 |
| box-2d-uniform | amg | 2209 | amg [AMGSolver] | 5.15 | 2.25 | 2.05 | 6 |
| box-2d-refined | auto | 2433 | auto -> matrix-free multigrid (stencils) on one rank [StencilMultigrid] | 4.39 | 1.10 | 1.05 | 10 |
| box-2d-refined | lu | 2433 | lu [LaggedLU] | 5.66 | 0.16 | 0.11 | - |
| box-2d-refined | multigrid | 2433 | multigrid [StencilMultigrid] | 4.03 | 1.10 | 1.02 | 10 |
| box-2d-refined | amg | 2433 | amg [AMGSolver] | 5.92 | 4.15 | 4.04 | 11 |
| box-3d-uniform | auto | 6859 | auto -> FFT on a uniform box [FFTSolver] | 6.46 | 0.22 | 0.15 | - |
| box-3d-uniform | lu | 6859 | lu [LaggedLU] | 62.10 | 1.17 | 1.18 | - |
| box-3d-uniform | fft | 6859 | fft [FFTSolver] | 5.85 | 0.24 | 0.15 | - |
| box-3d-uniform | multigrid | 6859 | multigrid [StencilMultigrid] | 5.53 | 1.63 | 1.60 | 9 |
| box-3d-uniform | amg | 6859 | amg [AMGSolver] | 20.54 | 5.16 | 4.67 | 6 |
| box-3d-refined | auto | 2537 | auto -> matrix-free multigrid (stencils) on one rank [StencilMultigrid] | 5.97 | 1.67 | 1.57 | 10 |
| box-3d-refined | lu | 2537 | lu [LaggedLU] | 16.33 | 0.42 | 0.28 | - |
| box-3d-refined | multigrid | 2537 | multigrid [StencilMultigrid] | 5.55 | 1.60 | 1.59 | 10 |
| box-3d-refined | amg | 2537 | amg [AMGSolver] | 11.22 | 3.55 | 3.37 | 8 |
| table-2d-refined | auto | 937 | auto -> LU (small operator) [LaggedLU] | 5.50 | 0.11 | 0.07 | - |
| table-2d-refined | lu | 937 | lu [LaggedLU] | 5.08 | 0.13 | 0.07 | - |
| table-2d-refined | multigrid | 937 | multigrid [CompositeMultigrid] | 6.72 | 2.04 | 1.23 | 10 |
| table-2d-refined | amg | 937 | amg [AMGSolver] | 6.44 | 3.22 | 2.98 | 12 |
| annulus-2d-uniform | auto | 2520 | auto -> distributed-multigrid on one rank (large mesh) [DistributedMultigrid] | 33.14 | 3.00 | 2.33 | 5 |
| annulus-2d-uniform | lu | 2520 | lu [LaggedLU] | 9.13 | 0.27 | 0.16 | - |
| annulus-2d-uniform | multigrid | 2520 | multigrid [CompositeMultigrid] | 9.80 | 3.48 | 2.49 | 9 |
| annulus-2d-uniform | amg | 2520 | amg [AMGSolver] | 8.30 | 4.31 | 4.14 | 7 |
| annulus-2d-refined | auto | 840 | auto -> LU (small operator) [LaggedLU] | 4.74 | 0.13 | 0.07 | - |
| annulus-2d-refined | lu | 840 | lu [LaggedLU] | 4.21 | 0.12 | 0.07 | - |
| annulus-2d-refined | multigrid | 840 | multigrid [CompositeMultigrid] | 5.54 | 1.71 | 0.93 | 9 |
| annulus-2d-refined | amg | 840 | amg [AMGSolver] | 5.16 | 1.96 | 1.75 | 6 |
| colella-3d-refined | auto | 1935 | auto -> LU (small operator) [LaggedLU] | 25.17 | 0.43 | 0.32 | - |
| colella-3d-refined | lu | 1935 | lu [LaggedLU] | 25.81 | 0.57 | 0.31 | - |
| colella-3d-refined | multigrid | 1935 | multigrid [CompositeMultigrid] | 19.80 | 2.53 | 2.15 | 10 |
| colella-3d-refined | amg | 1935 | amg [AMGSolver] | 20.38 | 4.19 | 3.94 | 9 |
| annulus-3d-uniform | auto | 1620 | auto -> LU (small operator) [LaggedLU] | 17.36 | 0.34 | 0.22 | - |
| annulus-3d-uniform | lu | 1620 | lu [LaggedLU] | 16.55 | 0.30 | 0.20 | - |
| annulus-3d-uniform | multigrid | 1620 | multigrid [CompositeMultigrid] | 13.53 | 2.89 | 1.50 | 10 |
| annulus-3d-uniform | amg | 1620 | amg [AMGSolver] | 13.02 | 2.72 | 2.41 | 6 |
| annulus-3d-refined | auto | 1456 | auto -> LU (small operator) [LaggedLU] | 18.88 | 0.41 | 0.25 | - |
| annulus-3d-refined | lu | 1456 | lu [LaggedLU] | 17.82 | 0.40 | 0.24 | - |
| annulus-3d-refined | multigrid | 1456 | multigrid [CompositeMultigrid] | 13.69 | 1.97 | 1.24 | 9 |
| annulus-3d-refined | amg | 1456 | amg [AMGSolver] | 13.17 | 2.92 | 2.64 | 7 |
| cell-box-2d-uniform | auto | 2304 | auto -> lu [SuperLU] | 5.12 | 0.21 | 0.13 | - |
| cell-box-2d-uniform | lu | 2304 | lu [SuperLU] | 4.90 | 0.19 | 0.12 | - |
| cell-box-2d-uniform | multigrid | 2304 | multigrid [CellMultigrid] | 5.05 | 3.64 | 2.04 | 11 |
| cell-box-2d-uniform | amg | 2304 | amg [AMGSolver] | 5.76 | 2.73 | 2.55 | 7 |
| cell-box-2d-refined | auto | 4840 | auto -> multigrid [CompiledCellSolver] | 0.72 | 1.03 | 0.96 | 8 |
| cell-box-2d-refined | lu | 4840 | lu [SuperLU] | 9.60 | 0.30 | 0.21 | - |
| cell-box-2d-refined | multigrid | 4840 | multigrid [CompiledCellSolver] | 0.58 | 1.01 | 0.98 | 8 |
| cell-box-2d-refined | amg | 4840 | amg [AMGSolver] | 9.50 | 9.00 | 8.81 | 15 |
| cell-box-3d-uniform | auto | 8000 | auto -> lu [SuperLU] | 10.92 | 224.14 | 2.69 | - |
| cell-box-3d-uniform | lu | 8000 | lu [SuperLU] | 240.41 | 2.68 | 2.82 | - |
| cell-box-3d-uniform | multigrid | 8000 | multigrid [CellMultigrid] | 22.75 | 5.53 | 5.30 | 11 |
| cell-box-3d-uniform | amg | 8000 | amg [AMGSolver] | 27.58 | 4.75 | 4.45 | 6 |
| cell-box-3d-refined | auto | 3240 | auto -> lu [SuperLU] | 54.08 | 0.85 | 0.61 | - |
| cell-box-3d-refined | lu | 3240 | lu [SuperLU] | 53.71 | 1.05 | 0.72 | - |
| cell-box-3d-refined | multigrid | 3240 | multigrid [CellMultigrid] | 14.92 | 5.75 | 4.36 | 10 |
| cell-box-3d-refined | amg | 3240 | amg [AMGSolver] | 14.64 | 6.50 | 6.14 | 11 |
| cell-box-3d-large | auto | 21952 | auto -> multigrid [CellMultigrid] | 69.27 | 19.46 | 15.58 | 11 |
| cell-box-3d-large | multigrid | 21952 | multigrid [CellMultigrid] | 68.90 | 17.16 | 16.23 | 11 |
| cell-box-3d-large | amg | 21952 | amg [AMGSolver] | 72.28 | 14.05 | 13.24 | 7 |
| cell-annulus-2d-uniform | auto | 1152 | auto -> lu [SuperLU] | 4.07 | 0.11 | 0.07 | - |
| cell-annulus-2d-uniform | lu | 1152 | lu [SuperLU] | 4.18 | 0.11 | 0.07 | - |
| cell-annulus-2d-uniform | multigrid | 1152 | multigrid [CellMultigrid] | 5.24 | 3.40 | 2.48 | 25 |
| cell-annulus-2d-refined | auto | 896 | auto -> lu [SuperLU] | 4.57 | 0.10 | 0.07 | - |
| cell-annulus-2d-refined | lu | 896 | lu [SuperLU] | 4.60 | 0.10 | 0.07 | - |
| cell-annulus-2d-refined | multigrid | 896 | multigrid [CellMultigrid] | 5.33 | 2.53 | 1.44 | 15 |
| cell-colella-2d-refined | auto | 1008 | auto -> lu [SuperLU] | 2.06 | 0.12 | 0.09 | - |
| cell-colella-2d-refined | lu | 1008 | lu [SuperLU] | 2.00 | 0.13 | 0.09 | - |
| cell-colella-2d-refined | multigrid | 1008 | multigrid [CellMultigrid] | 2.20 | 3.16 | 1.94 | 10 |

## Refused or failed

- `cell-annulus-2d-uniform` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' or 'multigrid' only ('amg' is not built for maps)
- `cell-annulus-2d-refined` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' or 'multigrid' only ('amg' is not built for maps)
- `cell-colella-2d-refined` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' or 'multigrid' only ('amg' is not built for maps)

## Slowest

- Setup: `cell-box-3d-uniform` / `lu` (240.41 ms)
- Repeated solve: `cell-box-3d-large` / `multigrid` (16.23 ms)


## Observations

- The slowest setup is `cell-box-3d-uniform` with `lu`: 240 ms for the SuperLU factorization
  of 8000 cells. `auto` there uses the LU too (8000 is below the 3D limit of 20000), but
  defers the factorization to the first solve (224 ms).
- The slowest repeated solve is `cell-box-3d-large` (21952 cells) with `multigrid`:
  16.2 ms in 11 iterations; `amg` takes 13.2 ms in 7 iterations there and `auto` takes the
  `CellMultigrid` (15.6 ms). Both are well above the 0.7 to 6.2 ms solves of the smaller
  3D boxes.
- Mapped nodal cases take the geometric `CompositeMultigrid`: on the 2D annulus
  (2520 unknowns) it solves in 2.49 ms in 9 iterations on a 9.8 ms setup, against 0.16 ms
  for the LU on a 9.1 ms setup; `auto` above 2000 unknowns takes `DistributedMultigrid` on
  one rank (2.33 ms, 5 iterations). The refined 2D annulus takes 9 iterations and 0.93 ms;
  the 3D mapped cases take 9 to 10 iterations and 1.2 to 2.2 ms on 13 to 20 ms setups.
- Mapped cell cases now take `multigrid` (`CellMultigrid`): 25 iterations and 2.48 ms on
  the 2D annulus (1152 cells), 15 iterations and 1.44 ms on the refined annulus, and 10
  iterations and 1.94 ms on the refined Colella map (1008 cells). The LU is still faster
  per solve for a few solves (0.07 to 0.09 ms, 2 to 4.6 ms setup), so `auto` below the
  threshold keeps the LU; `amg` is still refused on mapped hierarchies.
- The compiled multigrid on the 2D refined cell box (4840 leaf cells) takes 0.98 ms in 8
  iterations, against 8.81 ms in 15 iterations for AMG and 2.04 ms in 11 iterations for
  the general `CellMultigrid` on the unrefined 2304-cell box. The LU is faster per solve
  for a few solves (0.21 ms, 9.6 ms setup) and stays the first choice through `auto` there.
- Uniform boxes take the FFT through `auto`: 0.06 to 0.15 ms per repeated solve.
