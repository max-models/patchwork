# Cut-cell Poisson against AMReX EB

The same manufactured problem in `CutCellOperator` and AMReX's `MLEBABecLap`:
$-\\nabla^2 u = f$ on the unit square/cube minus a centred disc/sphere of radius
0.25, with $u$ exact on the outer faces and the body, $u = \\sin(\\pi x)\\sin(\\pi y) + 0.3(x + 0.2y)$
in 2D and $u = \\sin(\\pi x)\\sin(\\pi y)\\sin(\\pi z) + 0.3(x + 0.2y + 0.1z)$ in 3D
($f = 2\\pi^2 \\sin(\\pi x)\\sin(\\pi y)$ and $3\\pi^2 \\sin(\\pi x)\\sin(\\pi y)\\sin(\\pi z)$).

Run 2026-12-24 serially (one core): AMReX 26.11 built from the bundled source with
`-DAMReX_SPACEDIM=2/3 -DAMReX_EB=ON -DAMReX_MPI=OFF -DAMReX_OMP=OFF -DAMReX_SIMD=OFF`
and GCC 15.2 (`benchmarks/amrex/eb_cut_cells/eb_poisson.cpp`, `cmake --build`),
patchwork with its cut-cell `CutCellOperator` (`patchwork_rows.py`). The error is the
volume-weighted L2 and max norm on the fluid; patchwork evaluates at the fluid
centroids, AMReX at its cell centers. Both use zero initial guess and a
$10^{-12}$ relative solve tolerance.

## 2D disc

| n | patchwork L2 | patchwork max | AMReX EB L2 | AMReX EB max | patchwork fluid volume | AMReX EB volume |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1.654e-03 | 4.187e-03 | 1.991e-03 | 1.180e-02 | 0.803649699016 | 0.805515365691 |
| 32 | 3.978e-04 | 1.176e-03 | 5.394e-04 | 2.783e-03 | 0.803650365860 | 0.804177775997 |
| 64 | 1.021e-04 | 3.111e-04 | 1.276e-04 | 7.122e-04 | 0.803650447541 | 0.803760112832 |

## 3D sphere

| n | patchwork L2 | patchwork max | AMReX EB L2 | AMReX EB max | patchwork fluid volume | AMReX EB volume |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1.375e-03 | 1.179e-02 | 6.332e-03 | 2.892e-02 | 0.934522247873 | 0.942563602091 |
| 16 | 3.284e-04 | 2.382e-03 | 1.731e-03 | 2.222e-02 | 0.934547535646 | 0.936448425350 |
| 32 | 7.674e-05 | 1.089e-03 | 4.643e-04 | 5.236e-03 | 0.934544340457 | 0.935043942031 |

Both converge at second order in L2; patchwork's errors are smaller on these cases
because its cut-face flux uses the geometry quadrature directly and its fluid volume
is the exact measure ($1-\\pi/16 \\approx 0.8036504475$ in 2D, $1-\\pi/48 \\approx 0.934550$ in
3D) whereas AMReX EB approximates the volume fraction from its EB grid.

## Reproduce

```sh
# AMReX EB builds (per dimension, AMReX_EB=ON)
g++ -O2 -std=c++20 -DAMREX_SPACEDIM=2 -I$AMREX2/include \
  benchmarks/amrex/eb_cut_cells/eb_poisson.cpp \
  -L$AMREX2/lib -Wl,-rpath,$AMREX2/lib -lamrex_2d -o /tmp/eb_poisson2
for n in 16 32 64; do /tmp/eb_poisson2 case.n=$n; done
# ... and the same with -DAMREX_SPACEDIM=3 -lamrex_3d for n=8,16,32
PYTHONPATH=src python benchmarks/amrex/eb_cut_cells/patchwork_rows.py
```
