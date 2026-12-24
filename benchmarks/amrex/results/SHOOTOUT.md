# Solver backend shootout (spike 7.4, #1603)

Each cell is setup / median repeated solve (iterations, peak RSS summed over ranks), from `benchmarks/amrex/shootout_solvers.py`; the full rows are in `shootout.jsonl`.

Sources: `devel` = origin/devel `381a140` (with #151); `pr157-9f03083` = PR #157 (split multigrid Chebyshev-f32 + FMG, auto); `pr2.1-917ce40` = branch `max/amrex-cell-operator` (CellOperator iterative backends).

### nodal devel ndim=2 ranks=1 nlevels=3 placement=all

| config | n=32 | n=64 | n=128 | n=256 | n=512 |
|---|---|---|---|---|---|
| amg | 8.5 / 3.8 ms (11 it, 118 MB) | 17.3 / 11.1 ms (12 it, 124 MB) | 67.1 / 46.6 ms (14 it, 146 MB) | 262.1 / 299.1 ms (15 it, 236 MB) | 933.9 / 1091.5 ms (16 it, 589 MB) |
| auto | 7.1 / 0.1 ms (0 it, 119 MB) | 23.8 / 0.4 ms (0 it, 128 MB) | 99.9 / 2.6 ms (0 it, 172 MB) | 610.0 / 15.4 ms (0 it, 369 MB) | 3851.1 / 75.9 ms (0 it, 1255 MB) |
| distributed-multigrid | 17.1 / 1.4 ms (7 it, 126 MB) | 47.4 / 4.3 ms (7 it, 143 MB) | 183.7 / 15.0 ms (7 it, 208 MB) | 782.0 / 106.6 ms (7 it, 468 MB) | 3444.0 / 530.2 ms (7 it, 1512 MB) |
| lu | 7.0 / 0.1 ms (0 it, 138 MB) | 21.1 / 0.4 ms (0 it, 146 MB) | 105.4 / 2.8 ms (0 it, 190 MB) | 626.1 / 20.1 ms (0 it, 388 MB) | 3759.4 / 70.4 ms (0 it, 1273 MB) |
| lu-consistent | 8.6 / 0.1 ms (0 it, 139 MB) | 30.3 / 0.5 ms (0 it, 152 MB) | 179.0 / 5.4 ms (0 it, 199 MB) | 793.3 / 21.8 ms (0 it, 474 MB) | 4518.2 / 100.8 ms (0 it, 1673 MB) |
| multigrid | 11.3 / 2.6 ms (10 it, 119 MB) | 24.7 / 7.0 ms (10 it, 125 MB) | 73.8 / 28.0 ms (10 it, 148 MB) | 267.4 / 152.1 ms (10 it, 240 MB) | 1224.9 / 685.3 ms (10 it, 597 MB) |
| petsc | 22.4 / 1.0 ms (12 it, 135 MB) | 32.4 / 4.0 ms (12 it, 140 MB) | 81.0 / 21.3 ms (14 it, 164 MB) | 345.0 / 199.1 ms (14 it, 258 MB) | 1187.3 / 934.4 ms (16 it, 639 MB) |
| petsc-gamg | 17.1 / 0.8 ms (12 it, 153 MB) | 30.1 / 4.0 ms (12 it, 140 MB) | 85.5 / 24.0 ms (14 it, 164 MB) | 369.2 / 206.6 ms (14 it, 259 MB) | 1270.6 / 1280.2 ms (16 it, 639 MB) |

### nodal pr157-9f03083 ndim=2 ranks=1 nlevels=3 placement=all

| config | n=32 | n=64 | n=128 | n=256 | n=512 |
|---|---|---|---|---|---|
| auto | 467.9 / 1.7 ms (6 it, 126 MB) | 576.6 / 6.9 ms (5 it, 144 MB) | 727.6 / 32.5 ms (5 it, 215 MB) | 1218.5 / 108.8 ms (5 it, 499 MB) | 2926.3 / 545.3 ms (5 it, 1625 MB) |
| distributed-multigrid | 345.7 / 1.7 ms (6 it, 126 MB) | 381.6 / 5.2 ms (5 it, 144 MB) | 479.9 / 28.2 ms (5 it, 215 MB) | 931.2 / 139.7 ms (5 it, 499 MB) | 4307.0 / 713.4 ms (5 it, 1625 MB) |
| distributed-multigrid-zero | 324.2 / 1.7 ms (6 it, 126 MB) | 343.8 / 5.8 ms (6 it, 144 MB) | 445.1 / 25.0 ms (6 it, 215 MB) | 961.9 / 120.0 ms (6 it, 498 MB) | 3161.1 / 644.2 ms (6 it, 1625 MB) |

### nodal devel ndim=3 ranks=1 nlevels=3 placement=all

| config | n=16 | n=32 | n=64 |
|---|---|---|---|
| amg | 40.9 / 9.3 ms (10 it, 127 MB) | 356.4 / 182.3 ms (12 it, 210 MB) | 3450.5 / 2811.7 ms (15 it, 890 MB) |
| auto | 143.8 / 3.4 ms (0 it, 154 MB) | 14582.9 / 63.5 ms (0 it, 1031 MB) | - |
| distributed-multigrid | 82.1 / 6.9 ms (7 it, 168 MB) | 627.4 / 65.1 ms (8 it, 372 MB) | 8730.8 / 1254.7 ms (8 it, 2026 MB) |
| lu | 136.6 / 2.4 ms (0 it, 174 MB) | 11881.3 / 53.3 ms (0 it, 1049 MB) | - |
| lu-consistent | 326.5 / 4.4 ms (0 it, 220 MB) | 39239.8 / 181.7 ms (0 it, 2645 MB) | - |
| multigrid | 38.9 / 6.8 ms (10 it, 129 MB) | 300.6 / 145.6 ms (10 it, 211 MB) | 3161.5 / 1613.2 ms (10 it, 851 MB) |
| petsc | 44.7 / 4.3 ms (11 it, 162 MB) | 290.4 / 48.5 ms (12 it, 239 MB) | 2591.5 / 745.4 ms (14 it, 825 MB) |
| petsc-gamg | 45.7 / 4.3 ms (11 it, 162 MB) | 289.0 / 49.0 ms (12 it, 238 MB) | 2554.6 / 752.1 ms (14 it, 828 MB) |

### nodal pr157-9f03083 ndim=3 ranks=1 nlevels=3 placement=all

| config | n=16 | n=32 | n=64 |
|---|---|---|---|
| auto | 364.6 / 5.9 ms (5 it, 170 MB) | 777.2 / 55.7 ms (5 it, 390 MB) | 4439.7 / 626.3 ms (5 it, 2180 MB) |
| distributed-multigrid | 352.4 / 5.5 ms (5 it, 169 MB) | 751.1 / 69.5 ms (5 it, 391 MB) | 4688.5 / 598.3 ms (5 it, 2176 MB) |
| distributed-multigrid-zero | 339.9 / 6.8 ms (6 it, 151 MB) | 708.6 / 58.5 ms (6 it, 390 MB) | 4459.2 / 618.7 ms (6 it, 2180 MB) |

### cell pr2.1-917ce40 ndim=2 ranks=1 nlevels=3 placement=all

| config | n=128 | n=256 | n=512 |
|---|---|---|---|
| amg | 87.1 / 60.8 ms (16 it, 171 MB) | 303.1 / 288.9 ms (17 it, 339 MB) | 1397.0 / 1475.2 ms (18 it, 983 MB) |
| auto | 76.0 / 35.2 ms (11 it, 213 MB) | 339.8 / 229.2 ms (11 it, 394 MB) | 1810.6 / 888.8 ms (11 it, 1030 MB) |
| lu | 116.0 / 4.5 ms (0 it, 212 MB) | 637.7 / 24.3 ms (0 it, 463 MB) | 3637.1 / 123.3 ms (0 it, 1474 MB) |
| multigrid | 84.0 / 41.0 ms (11 it, 194 MB) | 373.0 / 221.1 ms (11 it, 375 MB) | 1823.1 / 868.2 ms (11 it, 1028 MB) |
| petsc | 101.8 / 20.9 ms (13 it, 205 MB) | 383.0 / 132.0 ms (14 it, 369 MB) | 1684.9 / 674.4 ms (15 it, 988 MB) |

### nodal devel ndim=3 ranks=2 nlevels=3 n=64 placement=balanced

| config | n=64 |
|---|---|
| amg | 3199.2 / 2460.5 ms (15 it, 1746 MB) |
| distributed-multigrid | 6017.1 / 643.8 ms (8 it, 2766 MB) |
| multigrid | 3249.3 / 1310.1 ms (10 it, 1678 MB) |
| petsc | 2604.4 / 633.9 ms (13 it, 1423 MB) |
| petsc-gamg | 2575.0 / 603.1 ms (13 it, 1423 MB) |
| petsc-warm | 2559.5 / 668.7 ms (13 it, 1423 MB) |

### nodal devel ndim=3 ranks=4 nlevels=3 n=64 placement=balanced

| config | n=64 |
|---|---|
| amg | 3962.4 / 3112.8 ms (15 it, 3498 MB) |
| distributed-multigrid | 4823.9 / 407.2 ms (8 it, 4293 MB) |
| multigrid | 4388.2 / 2127.3 ms (10 it, 3369 MB) |
| petsc | 2226.6 / 431.7 ms (13 it, 2383 MB) |
| petsc-gamg | 2245.8 / 444.5 ms (13 it, 2383 MB) |
| petsc-warm | 2094.3 / 592.8 ms (13 it, 2387 MB) |

### nodal pr157-9f03083 ndim=3 ranks=2 nlevels=3 n=64 placement=balanced

| config | n=64 |
|---|---|
| auto | 4139.5 / 483.1 ms (5 it, 2900 MB) |
| distributed-multigrid | 4348.6 / 495.1 ms (5 it, 2909 MB) |
| distributed-multigrid-zero | 5073.7 / 620.6 ms (6 it, 2895 MB) |

### nodal pr157-9f03083 ndim=3 ranks=4 nlevels=3 n=64 placement=balanced

| config | n=64 |
|---|---|
| auto | 3993.7 / 313.2 ms (5 it, 4442 MB) |
| distributed-multigrid | 4064.5 / 313.2 ms (5 it, 4438 MB) |
| distributed-multigrid-zero | 4038.4 / 358.8 ms (6 it, 4439 MB) |

### block devel ndim=2 n=128

| config | n=128 |
|---|---|
| block-fft | 12.4 / 0.5 ms ([] it, 152 MB) |
| block-fft-single | 12.7 / 0.3 ms ([] it, 152 MB) |
| block-multigrid | 347.2 / 5.3 ms ([] it, 174 MB) |
| petsc | 36.5 / 6.0 ms ([] it, 167 MB) |
| petsc-gamg | 38.4 / 6.1 ms ([] it, 167 MB) |

### block devel ndim=3 n=32

| config | n=32 |
|---|---|
| block-fft | 43.1 / 0.8 ms ([] it, 169 MB) |
| block-fft-single | 41.0 / 0.6 ms ([] it, 169 MB) |
| block-multigrid | 643.4 / 21.1 ms ([] it, 246 MB) |
| petsc | 89.1 / 12.3 ms ([] it, 189 MB) |
| petsc-gamg | 92.7 / 12.7 ms ([] it, 189 MB) |

### block devel ndim=3 n=64

| config | n=64 |
|---|---|
| block-fft | 318.9 / 4.9 ms ([] it, 399 MB) |
| block-fft-single | 342.4 / 2.8 ms ([] it, 398 MB) |
| block-multigrid | 1914.2 / 157.0 ms ([] it, 938 MB) |
| petsc | 705.5 / 171.7 ms ([] it, 476 MB) |
| petsc-gamg | 771.7 / 221.2 ms ([] it, 476 MB) |

### nodal devel nlevels=1

| config | n=16 | n=128 |
|---|---|---|
| fft | 7.9 / 0.1 ms (direct, 137 MB) | 8.9 / 0.2 ms (direct, 142 MB) |
| lu | 17.2 / 0.2 ms (0 it, 142 MB) | 26.5 / 0.5 ms (0 it, 154 MB) |
| multigrid | 8.9 / 1.4 ms (10 it, 138 MB) | 17.5 / 5.0 ms (9 it, 146 MB) |
| petsc | 21.1 / 1.2 ms (11 it, 155 MB) | 34.0 / 6.5 ms (13 it, 163 MB) |

### nodal-body devel 

| config | n=128 |
|---|---|
| fft | 16.0 / 0.5 ms (direct, 101 MB) |
| lu | 28.7 / 0.6 ms (0 it, 95 MB) |
| multigrid | 15.4 / 7.9 ms (10 it, 101 MB) |

## Unavailable or failed configurations

- nodal 2D n=32 devel fft (1 ranks): unavailable: FFT/Capacitance need a uniform one-level box; B1/B2 are refined
- nodal 2D n=32 devel capacitance (1 ranks): unavailable: FFT/Capacitance need a uniform one-level box; B1/B2 are refined
- nodal 3D n=16 devel petsc-hypre-l1 (1 ranks): failed: Error: error code 86 [0] KSPSetFromOptions() at /home/lpgp/.cache/uv/sdists-v11/pypi/petsc/3.26.2/p9lqsfeIYw8fAezh/src/src/ksp/ksp/interface/itcl.c:626 [0] PCSetFromOptions() at /home/lpgp/.cache/uv/sdists-v11/pypi/petsc
- nodal 3D n=32 devel petsc-hypre-l1 (1 ranks): failed: Error: error code 86 [0] KSPSetFromOptions() at /home/lpgp/.cache/uv/sdists-v11/pypi/petsc/3.26.2/p9lqsfeIYw8fAezh/src/src/ksp/ksp/interface/itcl.c:626 [0] PCSetFromOptions() at /home/lpgp/.cache/uv/sdists-v11/pypi/petsc
- nodal 3D n=64 devel petsc-hypre-l1 (1 ranks): failed: Error: error code 86 [0] KSPSetFromOptions() at /home/lpgp/.cache/uv/sdists-v11/pypi/petsc/3.26.2/p9lqsfeIYw8fAezh/src/src/ksp/ksp/interface/itcl.c:626 [0] PCSetFromOptions() at /home/lpgp/.cache/uv/sdists-v11/pypi/petsc
- nodal 3D n=64 devel auto (1 ranks): unavailable: devel AutoBackend picks the direct LU on a refined mesh (fixed in PR #157)
- nodal 3D n=64 devel lu (1 ranks): unavailable: direct 3D LU at base 64 exceeds the time/memory budget
- nodal 3D n=64 devel lu-consistent (1 ranks): unavailable: direct 3D LU at base 64 exceeds the time/memory budget


## Environment, commands and failure notes

- Host `lenovo-p16-en` (20 cores, Intel Core Ultra 7 255HX, 60 GB RAM), shared host; all heavy runs under `todo heavy`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, one thread per rank, MPI via `mpirun --oversubscribe`.
- Study venv `/home/lpgp/git_repos/max-models/studies/code_studies/patchwork_amrex/.venv`: Python 3.13, numpy 2.5.5, scipy 1.18.1, petsc4py 3.26.2 (**PETSc built without hypre/MUMPS/SuperLU/ML/GAMG external packages**; `PETSc.Sys.hasExternalPackage("hypre")` is False, so the default `petsc` here is GAMG; explicit `pc_type=hypre` failed with "Unable to find requested PC type hypre"), pyamg 5.4.1; patchwork source chosen with `PYTHONPATH` (`devel` = origin/devel `381a140`; `pr157-9f03083` = PR #157; `pr2.1-917ce40` = branch `max/amrex-cell-operator`).
- Commands: `PYTHONPATH=<src> <study-venv-python> benchmarks/amrex/shootout_solvers.py --problem nodal|cell|block --ndim D --n N --nlevels 3 --config C --source-label S --repeats 2` (`--placement balanced` and `mpirun -n R` for B7; `--nlevels 1` for uniform FFT boxes; `--warm-start` only for the labelled `petsc-warm` row). Tables by `python3 benchmarks/amrex/shootout_report.py benchmarks/amrex/results/shootout.jsonl`.
- Fresh solve rule: every source is a new Gaussian (new sine amplitude in the block case); `PetscSystem.reset()` runs before each solve unless `--warm-start` is given. Warm-started PETSc did not help in these tests (B7 4 ranks: 0.593 s warm vs 0.432 s fresh, same 13 iterations).
- B1/B2/B3 use the same hierarchy, Gaussian source and error as `benchmarks/amrex/bench_solve.py`; B3 uses the 2.1 branch `CellOperator` conservative coarse-fine operator; block uses `-Δu = f` for `u = sin(πx)sin(πy)[sin(πz)]` with zero Dirichlet faces.
- Unavailable/failed rows are preserved in `shootout.jsonl`: FFT/Capacitance refused on refined meshes; 3D LU at base 64 skipped for time/memory; devel `auto` on 3D refined picks LU (fixed only in PR #157) and skipped at base 64; `petsc-hypre-l1` failed because PETSc has no hypre PC; `petsc-warm` recorded; weak 4 not part of this spike (see #1594).

## Decision table and recommendation for `backend="auto"`

| regime | best measured | setup / solve / memory | recommendation |
|---|---|---|---|
| 1D line | not in this shootout; line LU is O(n) | - | keep tridiagonal LU |
| uniform box, no body (FFT applies) | `fft` / `BlockFFT` | 2D 128: 8.9/0.2 ms, 142 MB; block 3D 64 ranks 1/4: 319/4.9 and 128/1.4 ms (single 342/2.8 and 126/1.0 ms) | keep FFT/CapacitanceSolver and BlockFFT; BlockFFT single precision is fastest on 3D ranks |
| uniform box with a body | FFT CapacitanceSolver vs LU | 2D 128 body: 16.0/0.49 ms vs 28.7/0.61 ms, error 8e-12 | keep CapacitanceSolver for boxes >= `CAPACITANCE_MIN_UNKNOWNS` |
| 2D refined nodal (B1) | `lu` (lumped) on 1 rank; `multigrid` only if memory is the limit at 512 | 512: LU 3.76 s/70 ms/1.27 GB; multigrid 1.22 s/685 ms/0.60 GB; amg 0.93 s/1.09 s/0.59 GB; petsc(GAMG) 1.19 s/934 ms/0.64 GB; PR157 distmg 4.31 s/713 ms/1.63 GB | keep LU for 2D refined; **do not** let PR157 `auto` route 2D refined to distributed-multigrid (slower setup and solve than LU at 32-512); if memory dominates use `multigrid` at >=512 |
| 3D refined nodal small (B2 n=16-32) | `petsc` (GAMG) or `multigrid`; LU only <=32 | 32: LU 11.9 s/53 ms/1.05 GB; petsc 0.29 s/49 ms/0.24 GB; PR157 distmg 0.75 s/56 ms/0.39 GB | use `petsc` or `multigrid` for small 3D; never LU above 16 as default |
| 3D refined nodal large (B2/B7 n=64) | solve: PR157 `distributed-multigrid` (5 it); setup/memory: `petsc` | 1 rank: PR157 4.69 s/0.60 s/2.18 GB vs petsc 2.59 s/0.75 s/0.83 GB; 4 ranks: PR157 4.06 s/0.31 s/4.44 GB sum vs petsc 2.23 s/0.43 s/2.38 GB; devel distmg 8.73 s/1.25 s/2.03 GB at 1 and 4.82 s/0.41 s/4.29 GB at 4 | keep PR157 distributed-multigrid for repeated/rank-scaled 3D solves, but keep PETSc for setup/memory-limited cases; narrow PR157 `auto` to 3D/distributed; record the PETSc-without-hypre caveat |
| B3 CellOperator 2D (2.1 branch) | `lu` for <=3 solves; `petsc` best iterative | 512: LU 3.64 s/123 ms/1.47 GB (3 solves 4.0 s), petsc 1.68 s/674 ms/0.99 GB (3.7 s), multigrid 1.82 s/868 ms/1.03 GB (4.4 s), amg 1.40 s/1.48 s/0.98 GB (5.8 s), auto picks multigrid | keep LU default unless solve count is large, or raise `AUTO_LU_UNKNOWNS` / account for reuse; among iterative keep `petsc` then `multigrid`, drop `amg` from the default candidates |
| block-split uniform box | `block-fft` | 3D 64 ranks 1/4: block-fft 319/4.9 and 128/1.4 ms; block-multigrid 1914/157 and 1379/126 ms; petsc 706/172 and 291/82 ms | keep BlockFFT for boxes; BlockMultigrid wins 2D 128 rank 1 (5.3 vs 6.0 ms) but is slower on 3D 64 and scales less; keep for GPU/bodies, do not make it the default over PETSc without kernel tuning |
| B1/B2 refined with FFT/Capacitance | unavailable (reason in JSONL) | - | keep the refusal |

Backends to keep: LU (2D refined/B3 small), FFT/CapacitanceSolver (uniform single rank), BlockFFT (uniform split), PETSc GAMG (3D small, B3 iterative, memory-limited distributed), distributed-multigrid Chebyshev-f32+FMG (large 3D repeated/distributed), multigrid (2D/3D fallback and memory), BlockMultigrid (GPU/bodies). Drop/demote: pyamg `amg` (dominated in every B1-B3 case), hypre option on this PETSc build (recorded), PR157 distributed-multigrid for 2D refined. Fix list for owners: #1594/PR #157 narrow `auto` away from 2D refined and expose setup/memory choice; 2.1 `CellOperator` keep LU for B3-like solve counts / raise threshold; BlockMultigrid vs PETSc on 3D uniform tuning.
