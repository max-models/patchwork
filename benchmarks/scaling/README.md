# patchwork on a cluster

The strong- and weak-scaling cases of patchwork are `scope-profiler jobs` case files in
[`profiling/`](../../profiling): B2 (`poisson_3d.toml`, `NodalPoisson` in 3D), B4
(`halos.toml`, halos and restriction in 2D and 3D), B6 (`markers.toml`, markers with
mpiparticles) and the quadtree PIC cycle (`amr_pic.toml`). On a cluster,

```sh
scope-profiler jobs run profiling/halos.toml --upload               # every variant
scope-profiler jobs run profiling/halos.toml --variant 3d_weak --upload
```

submits one job per run and pushes the profiles to
[max-models/profiling-catalog](https://github.com/max-models/profiling-catalog), from where
the Profiling section of the docs shows them: the scaling charts, the comparison of two runs
and the time per cell or marker of every region (`make profiling` builds it locally). The
drivers profile themselves with `--profile-out` and grow with the ranks with `--weak`
(`benchmarks/amrex/profiled.py`). Their regions (`b2.setup`, `b4.fill`, `b6.migrate`, ...)
carry the names of the AMReX drivers' timers.

## The split multigrid

`bench_multigrid.py` times `DistributedMultigridBackend` on a 3D box with two electrodes (setup, a
new reaction, a V-cycle, a solve); `--serial` times `MultigridBackend` on the same box:

```sh
OMP_NUM_THREADS=1 mpirun -n 4 python benchmarks/scaling/bench_multigrid.py
```

## The MHD step

`bench_mhd.py` times a step of fluidplasma's `MHD2D` (Orszag-Tang, three levels regridded on the
current) and a regrid. It needs fluidplasma, which depends on patchwork, so its profiling case
belongs to fluidplasma's own Profiling section. A profile of one run shows where it spends its time:

```sh
scope-profiler run --enable-tag patchwork --enable-tag fluidplasma -o prof.h5 \
    bench_mhd.py --n 128 --levels 2
scope-profiler inspect prof.h5 --sort total --top 15
```

One core, the quick case of fluidplasma's `examples/plasmoid_reconnection.py` (25 patches,
18k leaf cells): HLLD in NumPy 44% of a step, `FluxRegister.update` (once per conserved
field) 26%, halos and restriction 13%; the refined run then costs 1.6-2x the uniform mesh
of the finest level per step, with 55% of its cells.
