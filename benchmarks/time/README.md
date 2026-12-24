# Time driver benchmarks

[`compare_amrex.py`](compare_amrex.py) runs the same two-level periodic advection case (16 × 16
base cells, one level-1 patch over the middle half, Gaussian blob, upwind velocity (1, 0.5),
explicit Euler, bilinear coarse–fine fill and flux-register refluxing) in patchwork's
`TimeStepper` and in an AMReX `AmrLevel` driver ([`bench_time.cpp`](bench_time.cpp), first-order
upwind flux in `AmrLevel::advance`, `FillPatcherFill` and `FluxRegister`). The AMReX driver uses
`cell_bilinear_interp`, the bilinear interpolater, to match patchwork's halo fill; both codes
take the same steps, boxes and `dt`. A run compares the final fields cell by cell, the time and
the level step table ([`bench_time.cpp`](bench_time.cpp) prints one JSON line and the cells).

Build the AMReX driver against an installed AMReX (2D, MPI, as in the scorecard study):

```sh
cmake -S benchmarks/time -B /tmp/patchwork-time-amrex \
  -DAMReX_DIR=/path/to/amrex-install2/lib/cmake/AMReX -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/patchwork-time-amrex -j
uv run python benchmarks/time/compare_amrex.py \
  --amrex-bin /tmp/patchwork-time-amrex/bench_time --steps 20
```

[`bench_overhead.py`](bench_overhead.py) times `TimeStepper` against the same subcycling loop
written by hand with `exchange_halos`, `FluxRegister.update`, `reflux` and the same callback on
one rank: `uv run python benchmarks/time/bench_overhead.py --steps 100 --repeats 5`.
