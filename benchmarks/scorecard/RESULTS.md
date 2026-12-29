# Solver scorecard results

One run on `devel` on 2026-12-30 with

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \
  benchmarks/scorecard/scorecard.py --json results.json --markdown RESULTS.md
```

Times are milliseconds on one rank and one thread; a single run scatters by a few percent.

| Case | Backend | Unknowns | Path | Setup (ms) | First solve (ms) | Repeat solve (ms) | Iterations |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| box-2d-uniform | auto | 2209 | auto -> FFT on a uniform box [FFTSolver] | 4.22 | 0.15 | 0.08 | - |
| box-2d-uniform | lu | 2209 | lu [LaggedLU] | 5.26 | 0.13 | 0.10 | - |
| box-2d-uniform | fft | 2209 | fft [FFTSolver] | 2.73 | 0.13 | 0.08 | - |
| box-2d-uniform | multigrid | 2209 | multigrid [StencilMultigrid] | 5.47 | 1.06 | 0.90 | 9 |
| box-2d-uniform | amg | 2209 | amg [AMGSolver] | 6.39 | 2.99 | 2.64 | 6 |
| box-2d-refined | auto | 2433 | auto -> distributed-multigrid on one rank (large mesh) [DistributedMultigrid] | 21.82 | 2.40 | 1.95 | 6 |
| box-2d-refined | lu | 2433 | lu [LaggedLU] | 7.14 | 0.19 | 0.12 | - |
| box-2d-refined | multigrid | 2433 | multigrid [StencilMultigrid] | 5.06 | 1.35 | 1.19 | 10 |
| box-2d-refined | amg | 2433 | amg [AMGSolver] | 7.56 | 4.91 | 4.43 | 11 |
| box-3d-uniform | auto | 6859 | auto -> FFT on a uniform box [FFTSolver] | 8.44 | 0.25 | 0.19 | - |
| box-3d-uniform | lu | 6859 | lu [LaggedLU] | 72.39 | 1.44 | 1.35 | - |
| box-3d-uniform | fft | 6859 | fft [FFTSolver] | 6.84 | 0.25 | 0.18 | - |
| box-3d-uniform | multigrid | 6859 | multigrid [StencilMultigrid] | 6.87 | 2.03 | 1.86 | 9 |
| box-3d-uniform | amg | 6859 | amg [AMGSolver] | 23.59 | 5.47 | 4.99 | 6 |
| box-3d-refined | auto | 2537 | auto -> distributed-multigrid on one rank (large mesh) [DistributedMultigrid] | 23.77 | 2.67 | 2.27 | 6 |
| box-3d-refined | lu | 2537 | lu [LaggedLU] | 18.88 | 0.44 | 0.27 | - |
| box-3d-refined | multigrid | 2537 | multigrid [StencilMultigrid] | 6.60 | 1.96 | 1.79 | 10 |
| box-3d-refined | amg | 2537 | amg [AMGSolver] | 13.54 | 4.35 | 3.67 | 8 |
| table-2d-refined | auto | 937 | auto -> LU (small operator) [LaggedLU] | 10.25 | 0.13 | 0.08 | - |
| table-2d-refined | lu | 937 | lu [LaggedLU] | 9.08 | 0.12 | 0.08 | - |
| table-2d-refined | amg | 937 | amg [AMGSolver] | 10.22 | 3.48 | 3.02 | 12 |
| annulus-2d-uniform | auto | 2520 | auto -> geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'; auto falls back to AMG (pyamg) [AMGSolver] | 20.71 | 4.95 | 4.40 | 7 |
| annulus-2d-uniform | lu | 2520 | lu [LaggedLU] | 20.19 | 0.27 | 0.16 | - |
| annulus-2d-uniform | amg | 2520 | amg [AMGSolver] | 19.45 | 4.75 | 4.25 | 7 |
| annulus-2d-refined | auto | 840 | auto -> LU (small operator) [LaggedLU] | 9.76 | 0.15 | 0.08 | - |
| annulus-2d-refined | lu | 840 | lu [LaggedLU] | 8.90 | 0.13 | 0.08 | - |
| annulus-2d-refined | amg | 840 | amg [AMGSolver] | 9.64 | 2.05 | 1.61 | 6 |
| colella-3d-refined | auto | 1935 | auto -> LU (small operator) [LaggedLU] | 88.44 | 0.62 | 0.28 | - |
| colella-3d-refined | lu | 1935 | lu [LaggedLU] | 86.24 | 0.57 | 0.28 | - |
| colella-3d-refined | amg | 1935 | amg [AMGSolver] | 87.18 | 4.74 | 4.20 | 10 |
| annulus-3d-uniform | auto | 1620 | auto -> LU (small operator) [LaggedLU] | 72.17 | 0.35 | 0.19 | - |
| annulus-3d-uniform | lu | 1620 | lu [LaggedLU] | 73.38 | 0.39 | 0.20 | - |
| annulus-3d-uniform | amg | 1620 | amg [AMGSolver] | 70.43 | 2.96 | 2.52 | 6 |
| annulus-3d-refined | auto | 1456 | auto -> LU (small operator) [LaggedLU] | 76.04 | 0.37 | 0.23 | - |
| annulus-3d-refined | lu | 1456 | lu [LaggedLU] | 76.89 | 0.37 | 0.23 | - |
| annulus-3d-refined | amg | 1456 | amg [AMGSolver] | 73.51 | 3.56 | 2.98 | 7 |
| cell-box-2d-uniform | auto | 2304 | auto -> lu [SuperLU] | 6.27 | 0.34 | 0.15 | - |
| cell-box-2d-uniform | lu | 2304 | lu [SuperLU] | 6.01 | 0.29 | 0.15 | - |
| cell-box-2d-uniform | multigrid | 2304 | multigrid [CellMultigrid] | 6.69 | 4.59 | 2.41 | 14 |
| cell-box-2d-uniform | amg | 2304 | amg [AMGSolver] | 7.41 | 3.39 | 2.80 | 7 |
| cell-box-2d-refined | auto | 4840 | auto -> multigrid [CompiledCellSolver] | 1.11 | 1.23 | 0.99 | 7 |
| cell-box-2d-refined | lu | 4840 | lu [SuperLU] | 12.82 | 0.48 | 0.28 | - |
| cell-box-2d-refined | multigrid | 4840 | multigrid [CompiledCellSolver] | 0.71 | 1.09 | 0.92 | 7 |
| cell-box-2d-refined | amg | 4840 | amg [AMGSolver] | 12.39 | 12.37 | 11.76 | 15 |
| cell-box-3d-uniform | auto | 8000 | auto -> lu [SuperLU] | 15.17 | 312.70 | 3.59 | - |
| cell-box-3d-uniform | lu | 8000 | lu [SuperLU] | 336.01 | 5.09 | 5.16 | - |
| cell-box-3d-uniform | multigrid | 8000 | multigrid [CellMultigrid] | 32.03 | 7.97 | 7.31 | 15 |
| cell-box-3d-uniform | amg | 8000 | amg [AMGSolver] | 36.96 | 6.71 | 6.15 | 6 |
| cell-box-3d-refined | auto | 3240 | auto -> lu [SuperLU] | 80.87 | 1.69 | 1.17 | - |
| cell-box-3d-refined | lu | 3240 | lu [SuperLU] | 75.55 | 1.27 | 0.88 | - |
| cell-box-3d-refined | multigrid | 3240 | multigrid [CellMultigrid] | 20.88 | 7.97 | 6.46 | 14 |
| cell-box-3d-refined | amg | 3240 | amg [AMGSolver] | 20.52 | 9.28 | 8.67 | 11 |
| cell-box-3d-large | auto | 21952 | auto -> multigrid [CellMultigrid] | 99.74 | 31.51 | 28.63 | 15 |
| cell-box-3d-large | multigrid | 21952 | multigrid [CellMultigrid] | 89.35 | 27.99 | 22.34 | 15 |
| cell-box-3d-large | amg | 21952 | amg [AMGSolver] | 100.16 | 21.82 | 21.24 | 7 |
| cell-annulus-2d-uniform | auto | 1152 | auto -> lu [SuperLU] | 8.63 | 0.19 | 0.11 | - |
| cell-annulus-2d-uniform | lu | 1152 | lu [SuperLU] | 8.40 | 0.18 | 0.10 | - |
| cell-annulus-2d-refined | auto | 896 | auto -> lu [SuperLU] | 8.97 | 0.19 | 0.10 | - |
| cell-annulus-2d-refined | lu | 896 | lu [SuperLU] | 8.42 | 0.18 | 0.09 | - |

## Refused or failed

- `table-2d-refined` / `multigrid`: ValueError: geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'
- `annulus-2d-uniform` / `multigrid`: ValueError: geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'
- `annulus-2d-refined` / `multigrid`: ValueError: geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'
- `colella-3d-refined` / `multigrid`: ValueError: geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'
- `annulus-3d-uniform` / `multigrid`: ValueError: geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'
- `annulus-3d-refined` / `multigrid`: ValueError: geometric multigrid on mapped patches is not built yet: use backend='lu', 'petsc' or 'amg'
- `cell-annulus-2d-uniform` / `multigrid`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('multigrid' is iterative and not built for maps)
- `cell-annulus-2d-uniform` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('amg' is iterative and not built for maps)
- `cell-annulus-2d-refined` / `multigrid`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('multigrid' is iterative and not built for maps)
- `cell-annulus-2d-refined` / `amg`: ValueError: CellOperator on a mapped hierarchy takes backend='lu' only ('amg' is iterative and not built for maps)

## Slowest

- Setup: `cell-box-3d-uniform` / `lu` (336.01 ms)
- Repeated solve: `cell-box-3d-large` / `auto` (28.63 ms)

## Observations

- The slowest setup is `cell-box-3d-uniform` with `lu`: 336 ms for the SuperLU factorization
  of 8000 cells. `auto` there uses the LU too (8000 is below the 3D limit of 20000), but
  defers the 313 ms factorization to the first solve because a CuPy source would switch to
  the multigrid above 4096 unknowns.
- The slowest repeated solve is `cell-box-3d-large` (21952 cells) with the `CellMultigrid`,
  about 22 to 29 ms in 15 iterations; AMG takes 21 ms in 7 iterations. Both are well above
  the 0.9 to 2.9 ms solves of the smaller 3D boxes.
- Mapped cases refuse the nodal `multigrid` (`geometric multigrid on mapped patches is not
  built yet`), and mapped cell cases accept only `lu`. Above 2000 unknowns `auto` falls back
  to AMG on the mapped 2D annulus: 4.40 ms per solve in 2520 unknowns against 0.16 ms for
  the LU on the same 20 ms setup, while the small mapped cases stay on the LU
  (0.08 to 0.28 ms). The 3D mapped assemblies take 70 to 88 ms of setup against 6 to 24 ms
  for the 3D boxes.
- The 2D refined cell box (4840 leaf cells) takes the compiled multigrid: 0.92 ms per solve
  in 7 iterations, against 11.76 ms in 15 iterations for AMG and 2.41 ms in 14 iterations
  for the general `CellMultigrid` on the unrefined 2304-cell box. The direct LU is still
  faster for a few solves at 4840 cells (0.28 ms, 13 ms setup).
- Uniform boxes take the FFT through `auto`: 0.08 to 0.19 ms per repeated solve.
