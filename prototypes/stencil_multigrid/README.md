# Matrix-free stencil multigrid prototype

Scratch C++ prototype of a geometric multigrid solver on flat row-major patch
arrays, with no assembled sparse matrices and no `CompositeNodes`/SciPy sparse
layout. It covers the three `patchwork_amrex` solver benchmark cases:

- B1: nodal `-laplacian phi = f`, 2D, `n = 512`, three nested patches;
- B2: the same in 3D, `n = 64`;
- B3: cell-centred `-div(a grad u) + u = f`, 2D, `n = 512`, conservative
  coarse-fine faces.

## Files

- `stencil_mg.cpp`: the prototype C++ kernel, built as a shared library and
  called through `ctypes`. Constants are in `double`; scratch and Krylov vectors
  are `std::vector<double>` heap arrays. No production files are changed.
- `bench_stencil_mg.py`: standard-library benchmark driver. It emits one JSON
  row per run with setup/solve times, iterations, max error and peak RSS.

## Build and run

```sh
g++ -O3 -std=c++17 -shared -fPIC -o /tmp/opencode/libstencil_mg.so \
    prototypes/stencil_multigrid/stencil_mg.cpp
python3 prototypes/stencil_multigrid/bench_stencil_mg.py --case B1
python3 prototypes/stencil_multigrid/bench_stencil_mg.py --case B2
python3 prototypes/stencil_multigrid/bench_stencil_mg.py --case B3
```

The driver uses the study's `repeats = 5` convention: six fresh solves with
source centres `centre(r, 5) = 0.5 + 0.04 * ((5 - r) % 3)`, the first solve
reported separately, the median of the remaining five used for `solve_s`;
the last source is centred at 0.5 for the error. `rtol = 1e-10`.

`build_s = python_setup_s + kernel_build_s`: the Python side loads/binds the
library, parses the configuration and allocates the output buffer (~2-3 ms);
`kernel_build_s` is `mg_create`, which constructs the flat patch maps, boundary
interpolation, coefficients/diagonal, rediscretised hierarchies, transfer maps
and a dense coarsest-level solve. `rhs_prep_s` is the per-source Gaussian
evaluation, timed separately from `solve_s`; `solve_with_rhs_s` adds it back.
`baseline_mb` is taken before loading the shared library, like the study's
post-import baseline; `peak_mb` includes it and all transient buffers.

## Discretisation and verification

- Nodal B1/B2: per-patch uniform grids with spacing `h_l = 2^-l / n` and origin
  `0.5 - 2^-(l+1)`. Leaf-cell edges use the lumped nodal conductance
  `h_l^(d-2) / 2^(d-1)` (0.5 in 2D, `h_l/4` in 3D); domain faces are zero
  Dirichlet; fine-patch boundary nodes are linearly interpolated from the
  coarser patch (P), with the transpose restriction (R = P^T). The operator is
  assembled matrix-free on each apply. Matrix checks against `NodalPoisson`
  (at `n = 16`, eigvals and sparsity pattern; RHS and solution at `n = 16`)
  agreed to ~4e-15. The 2D diagonal is identically 4; the 3D diagonal is
  analytic (6 h_l, with face/edge/corner interface factors 39/8, 11/2, 183/32).
  B1/B2 errors match the patchwork multigrid benchmark baseline:
  1.17788883e-5 and 7.69246289e-4.
- Cell B3: harmonic face means, wall conductance 2a, reaction volume `h_l^2`,
  and conservative coarse-fine faces using the quadratic ghost weights
  (-1/5 on the inner fine cell, 2/3 on the fine cell, 8/15 on the interpolated
  coarse value; along-face coarse weights 5/32, 15/16, -3/32, giving 1/2 on
  the coarse cell and +1/12 / -1/20 on its tangential neighbours). The
  prototype operator solved the same discrete system as `CellOperator` with
  `coarse_fine="conservative"` (solution difference 7e-15 at `n = 16` and
  2e-14 at `n = 32`); B3 error is 3.60487e-6 (baseline 3.60487e-6).
- Multigrid: rediscretised stencils on composite drop-level and uniformly
  halved levels (no Galerkin sparse products), weighted Jacobi smoothing
  (tuned `nu = 1`, `omega = 0.8` in 2D, 0.9 in 3D, with the first pre-sweep
  reduced to the diagonal because the correction starts at zero), PCG for the
  symmetric nodal operators and right-preconditioned restarted GMRES(10) for
  the unsymmetric conservative cell operator.

## Results (representative final run, repeats = 5)

| case | unknowns | build_s | kernel/ python | rhs_prep_s | solve_s | solve+rhs | iters | error | baseline/peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | 653313 | 0.0328 | 0.0305 / 0.0023 | 0.0132 | 0.6723 | 0.6855 | 13 | 1.17789e-5 | 17.6 / 146.7 MB |
| B2 | 690559 | 0.0590 | 0.0560 / 0.0030 | 0.0283 | 0.9673 | 0.9960 | 15 | 7.69246e-4 | 17.6 / 165.8 MB |
| B3 | 655360 | 0.0684 | 0.0650 / 0.0034 | 0.0114 | 0.5597 | 0.5711 | 13 | 3.60487e-6 | 17.7 / 230.2 MB |

Against the 2026-12-24 study baseline: B1/B2 solve times are close to the
patchwork multigrid baseline (0.619 / 0.850 s) and B1 is faster than AMReX;
B3 is slower than AMReX/large sparse LU. Peak RSS is below 1.5x AMReX in all
three cases. Kernel setup is much smaller than the assembled multigrid build,
but is still several times AMReX's operator `build_s` alone; it is within 2x
of AMReX's `data_s + build_s` for these cases (B1 0.72x, B2 1.93x, B3 0.72x),
while per-source RHS evaluation is extra.
