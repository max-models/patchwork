# Solver scorecard results

One run on `devel` on 2026-12-30 with

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \
  benchmarks/scorecard/scorecard.py --json results.json --markdown RESULTS.md
```

Times are milliseconds on one rank and one thread; a single run scatters by a few percent.

| Case | Backend | Unknowns | Path | Setup (ms) | First solve (ms) | Repeat solve (ms) | Iterations |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| box-2d-uniform | auto | 2209 | auto -> FFT on a uniform box [FFTSolver] | 3.52 | 0.12 | 0.08 | - |
| box-2d-uniform | lu | 2209 | lu [LaggedLU] | 4.41 | 0.11 | 0.09 | - |
| box-2d-uniform | fft | 2209 | fft [FFTSolver] | 2.34 | 0.11 | 0.07 | - |
| box-2d-uniform | multigrid | 2209 | multigrid [StencilMultigrid] | 4.67 | 0.95 | 0.81 | 9 |
| box-2d-uniform | amg | 2209 | amg [AMGSolver] | 4.86 | 2.10 | 1.86 | 6 |
| box-2d-refined | auto | 2433 | auto -> distributed-multigrid on one rank (large mesh) [DistributedMultigrid] | 21.01 | 2.11 | 1.73 | 6 |
| box-2d-refined | lu | 2433 | lu [LaggedLU] | 6.14 | 0.16 | 0.11 | - |
| box-2d-refined | multigrid | 2433 | multigrid [StencilMultigrid] | 4.37 | 1.16 | 1.05 | 10 |
| box-2d-refined | amg | 2433 | amg [AMGSolver] | 6.27 | 4.08 | 3.77 | 11 |
| box-3d-uniform | auto | 6859 | auto -> FFT on a uniform box [FFTSolver] | 7.16 | 0.23 | 0.16 | - |
| box-3d-uniform | lu | 6859 | lu [LaggedLU] | 64.03 | 1.62 | 1.33 | - |
| box-3d-uniform | fft | 6859 | fft [FFTSolver] | 5.94 | 0.23 | 0.17 | - |
| box-3d-uniform | multigrid | 6859 | multigrid [StencilMultigrid] | 5.91 | 1.84 | 1.70 | 9 |
| box-3d-uniform | amg | 6859 | amg [AMGSolver] | 21.32 | 5.05 | 4.63 | 6 |
| box-3d-refined | auto | 2537 | auto -> distributed-multigrid on one rank (large mesh) [DistributedMultigrid] | 21.46 | 2.44 | 2.00 | 6 |
| box-3d-refined | lu | 2537 | lu [LaggedLU] | 17.07 | 0.42 | 0.26 | - |
| box-3d-refined | multigrid | 2537 | multigrid [StencilMultigrid] | 5.99 | 1.83 | 1.69 | 10 |
| box-3d-refined | amg | 2537 | amg [AMGSolver] | 12.53 | 3.84 | 3.49 | 8 |
| table-2d-refined | auto | 937 | auto -> LU (small operator) [LaggedLU] | 7.17 | 0.11 | 0.08 | - |
| table-2d-refined | lu | 937 | lu [LaggedLU] | 6.76 | 0.11 | 0.08 | - |
| table-2d-refined | multigrid | 937 | multigrid [CompositeMultigrid] | 7.83 | 2.11 | 1.15 | 10 |
| table-2d-refined | amg | 937 | amg [AMGSolver] | 8.26 | 3.29 | 2.85 | 12 |
| annulus-2d-uniform | auto | 2520 | auto -> distributed-multigrid on one rank (large mesh) [DistributedMultigrid] | 18.92 | 3.95 | 3.39 | 15 |
| annulus-2d-uniform | lu | 2520 | lu [LaggedLU] | 13.20 | 0.27 | 0.16 | - |
| annulus-2d-uniform | multigrid | 2520 | multigrid [CompositeMultigrid] | 11.37 | 5.41 | 3.93 | 23 |
| annulus-2d-uniform | amg | 2520 | amg [AMGSolver] | 12.61 | 4.44 | 4.05 | 7 |
| annulus-2d-refined | auto | 840 | auto -> LU (small operator) [LaggedLU] | 6.37 | 0.12 | 0.07 | - |
| annulus-2d-refined | lu | 840 | lu [LaggedLU] | 5.94 | 0.11 | 0.08 | - |
| annulus-2d-refined | multigrid | 840 | multigrid [CompositeMultigrid] | 6.57 | 2.50 | 1.28 | 12 |
| annulus-2d-refined | amg | 840 | amg [AMGSolver] | 6.77 | 1.98 | 1.56 | 6 |
| colella-3d-refined | auto | 1935 | auto -> LU (small operator) [LaggedLU] | 68.22 | 0.46 | 0.28 | - |
| colella-3d-refined | lu | 1935 | lu [LaggedLU] | 71.60 | 0.56 | 0.30 | - |
| colella-3d-refined | multigrid | 1935 | multigrid [CompositeMultigrid] | 63.93 | 2.84 | 2.40 | 10 |
| colella-3d-refined | amg | 1935 | amg [AMGSolver] | 65.29 | 4.98 | 4.21 | 10 |
| annulus-3d-uniform | auto | 1620 | auto -> LU (small operator) [LaggedLU] | 49.13 | 0.31 | 0.18 | - |
| annulus-3d-uniform | lu | 1620 | lu [LaggedLU] | 49.37 | 0.33 | 0.18 | - |
| annulus-3d-uniform | multigrid | 1620 | multigrid [CompositeMultigrid] | 42.71 | 2.77 | 2.05 | 16 |
| annulus-3d-uniform | amg | 1620 | amg [AMGSolver] | 43.49 | 2.51 | 2.12 | 6 |
| annulus-3d-refined | auto | 1456 | auto -> LU (small operator) [LaggedLU] | 48.22 | 0.38 | 0.19 | - |
| annulus-3d-refined | lu | 1456 | lu [LaggedLU] | 49.70 | 0.42 | 0.21 | - |
| annulus-3d-refined | multigrid | 1456 | multigrid [CompositeMultigrid] | 44.03 | 2.68 | 2.23 | 12 |
| annulus-3d-refined | amg | 1456 | amg [AMGSolver] | 42.32 | 2.74 | 2.38 | 7 |
| cell-box-2d-uniform | auto | 2304 | auto -> lu [SuperLU] | 4.49 | 0.17 | 0.12 | - |
| cell-box-2d-uniform | lu | 2304 | lu [SuperLU] | 4.44 | 0.16 | 0.11 | - |
| cell-box-2d-uniform | multigrid | 2304 | multigrid [CellMultigrid] | 4.60 | 3.43 | 1.80 | 14 |
| cell-box-2d-uniform | amg | 2304 | amg [AMGSolver] | 5.32 | 2.50 | 2.29 | 7 |
| cell-box-2d-refined | auto | 4840 | auto -> multigrid [CompiledCellSolver] | 0.83 | 0.96 | 0.80 | 7 |
| cell-box-2d-refined | lu | 4840 | lu [SuperLU] | 10.95 | 0.40 | 0.24 | - |
| cell-box-2d-refined | multigrid | 4840 | multigrid [CompiledCellSolver] | 0.65 | 0.94 | 0.78 | 7 |
| cell-box-2d-refined | amg | 4840 | amg [AMGSolver] | 10.73 | 10.47 | 10.03 | 15 |
| cell-box-3d-uniform | auto | 8000 | auto -> lu [SuperLU] | 12.56 | 273.48 | 3.88 | - |
| cell-box-3d-uniform | lu | 8000 | lu [SuperLU] | 282.29 | 3.35 | 3.26 | - |
| cell-box-3d-uniform | multigrid | 8000 | multigrid [CellMultigrid] | 24.88 | 6.17 | 5.77 | 15 |
| cell-box-3d-uniform | amg | 8000 | amg [AMGSolver] | 30.78 | 5.62 | 5.05 | 6 |
| cell-box-3d-refined | auto | 3240 | auto -> lu [SuperLU] | 58.12 | 1.09 | 0.72 | - |
| cell-box-3d-refined | lu | 3240 | lu [SuperLU] | 58.17 | 1.10 | 0.76 | - |
| cell-box-3d-refined | multigrid | 3240 | multigrid [CellMultigrid] | 15.96 | 6.26 | 5.03 | 14 |
| cell-box-3d-refined | amg | 3240 | amg [AMGSolver] | 16.08 | 7.27 | 6.85 | 11 |
| cell-box-3d-large | auto | 21952 | auto -> multigrid [CellMultigrid] | 68.21 | 19.65 | 15.01 | 15 |
| cell-box-3d-large | multigrid | 21952 | multigrid [CellMultigrid] | 60.51 | 18.10 | 14.68 | 15 |
| cell-box-3d-large | amg | 21952 | amg [AMGSolver] | 73.36 | 16.91 | 15.83 | 7 |
| cell-annulus-2d-uniform | auto | 1152 | auto -> lu [SuperLU] | 4.82 | 0.12 | 0.08 | - |
| cell-annulus-2d-uniform | lu | 1152 | lu [SuperLU] | 4.61 | 0.12 | 0.07 | - |
| cell-annulus-2d-refined | auto | 896 | auto -> lu [SuperLU] | 5.09 | 0.11 | 0.07 | - |
| cell-annulus-2d-refined | lu | 896 | lu [SuperLU] | 5.15 | 0.32 | 0.08 | - |

## Refused or failed

- `cell-annulus-2d-uniform` / `multigrid`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('multigrid' is iterative and not built for maps)
- `cell-annulus-2d-uniform` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('amg' is iterative and not built for maps)
- `cell-annulus-2d-refined` / `multigrid`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('multigrid' is iterative and not built for maps)
- `cell-annulus-2d-refined` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('amg' is iterative and not built for maps)

## Slowest

- Setup: `cell-box-3d-uniform` / `lu` (282.29 ms)
- Repeated solve: `cell-box-3d-large` / `amg` (15.83 ms)

## Observations

- The slowest setup is `cell-box-3d-uniform` with `lu`: 282 ms for the SuperLU factorization
  of 8000 cells. `auto` there uses the LU too (8000 is below the 3D limit of 20000), but
  defers the factorization to the first solve (273 ms).
- The slowest repeated solve is `cell-box-3d-large` (21952 cells) with `amg`: 15.8 ms in 7
  iterations. `auto` and `multigrid` take the `CellMultigrid` there, 14.7 to 15.0 ms in
  15 iterations. Both are well above the 0.8 to 6.9 ms solves of the smaller 3D boxes.
- Mapped nodal cases now take the geometric `CompositeMultigrid`: on the 2D annulus
  (2520 unknowns) it solves in 3.93 ms and 23 iterations, against 0.16 ms for the LU on a
  13 ms setup; `auto` above 2000 unknowns takes `DistributedMultigrid` on one rank (3.39 ms,
  15 iterations). The small mapped 2D refined and 3D cases stay on the LU, whose 3D mapped
  setups take 42 to 72 ms against 5 to 21 ms for the 3D boxes.
- Mapped cell cases still accept only `lu` (`multigrid` and `amg` are refused). The compiled
  multigrid on the 2D refined cell box (4840 leaf cells) takes 0.78 ms in 7 iterations,
  against 10.03 ms in 15 iterations for AMG and 1.80 ms in 14 iterations for the general
  `CellMultigrid` on the unrefined 2304-cell box; the LU is faster per solve for a few
  solves (0.24 ms, 11 ms setup) and stays the first choice through `auto` there.
- Uniform boxes take the FFT through `auto`: 0.07 to 0.17 ms per repeated solve.
