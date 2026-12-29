---
title: Profiling
description: patchwork's own scope-profiler regions, the work they report, and the profiling runs behind the Profiling section.
---

patchwork times its coarse operations with
[scope-profiler](https://max-models.github.io/scope-profiler/): halo exchange, restriction,
regridding, marker migration, deposit and interpolation, refluxing and the setup and solve of
every solver, each a region named `patchwork.<operation>`.

## Turn the regions on

The regions carry the opt-in tag `patchwork`, so an application that profiles itself records only
its own regions until it asks for patchwork's:

```python
import scope_profiler as sp

sp.setup(enable_tags=["patchwork"])  # or sp.session(enable_tags=["patchwork"])
```

or, without editing the code, `SCOPE_PROFILER_ENABLE_TAGS=patchwork`,
`scope-profiler run --enable-tag patchwork script.py`, or `enable_tags` in the TOML
configuration. Switched off, a region costs less than 0.2 µs per call.

```bash
scope-profiler run --enable-tag patchwork -o prof.h5 benchmarks/quadtree/bench_quadtree.py
scope-profiler inspect prof.h5 --sort total --top 15
```

## Time per unit of work

The mesh operations report their work with each call, so a profile gives a time per cell or per
marker beside the time per call (the `work` and `time/work` columns of `scope-profiler inspect`,
and the "Time per unit of work" chart of a run page):

| Regions | Work of a call |
| --- | --- |
| `patchwork.exchange_halos`, `patchwork.restrict`, `patchwork.accumulate_halos`, `patchwork.mesh.regrid` | the cells of this rank (of the level, with `level=`), in `cell` |
| `patchwork.migrate`, `patchwork.deposit`, `patchwork.interpolate` | the markers passed in on this rank, in `marker` |
| `patchwork.locate` | the points located, in `point` |
| `patchwork.cell_key` | the points keyed, in `point` |

Runs of different sizes, rank counts and patch layouts then compare per cell or per marker: a
quadtree mesh and a clustered one cover different numbers of cells, and a weak-scaling series
grows them with the ranks. The counts are taken only while the regions are recorded.

## The Profiling section

The [Profiling](/patchwork/profiling/) section of these docs shows profiles of patchwork in
whole cycles of a simulation, with the patchwork regions turned on, across rank counts and over
time: a page per case, with the scaling charts and a comparison of any two runs, and a page per
run with its hotspots, region table and charts.

The cases are in `profiling/` of the repository, each a
[`scope-profiler jobs`](https://max-models.github.io/scope-profiler/guide/jobs/) case file:

| Case | Script | What it runs |
| --- | --- | --- |
| `amr_pic.toml` | `benchmarks/quadtree/bench_quadtree.py` | A particle-in-cell cycle on three levels that follow a moving beam: tag, regrid, migrate, deposit, halos and gather, from 1 to 64 ranks, with clustered patches, quadtree blocks, and quadtree blocks on a Morton curve weighted by the markers |
| `poisson_3d.toml` (B2) | `benchmarks/amrex/bench_solve.py` | `NodalPoisson` in 3D on three levels with the multigrid split over the ranks: setup and solves |
| `halos.toml` (B4) | `benchmarks/amrex/bench_mesh.py` | Halo exchange and restriction on a fine level of many patches, in 2D and 3D |
| `markers.toml` (B6) | `benchmarks/amrex/bench_particles.py` | mpiparticles markers: migrate, deposit, gather and sort |

B2, B4 and B6 each run strong scaling (the same problem from 1 to 512 ranks) and weak scaling
(`--weak`: the cells per axis grown by `ranks**(1/d)`, the markers by the ranks), as variants
of the case file (`--variant weak`), and patchwork also with 4 threads per rank. Their timed parts are regions of their own (`b2.setup`,
`b2.solve`, `b4.fill`, `b4.restrict`, `b6.migrate`, ...), with patchwork's regions inside, and
are named the same in the AMReX drivers of `benchmarks/amrex/cpp`.

## Against AMReX

The B2, B4 and B6 cases run every rank count twice, with patchwork and with
[AMReX](https://amrex-codes.github.io/amrex/) on the same boxes, as two variants of one run
size (`np4 · patchwork`, `np4 · amrex`), so a case page compares the two codes region by
region: `b4.fill` is `exchange_halos` in one run and `FillPatchTwoLevels` in the other, with
the time per cell of each. The AMReX drivers carry the same scope-profiler regions through its
C API (`cpp/profiled.hpp`); `benchmarks/amrex/run_code.py` starts the driver of either code
and merges the AMReX run's per-rank traces into its profile. On the cluster, build AMReX and
the drivers as `benchmarks/amrex/README.md` says and point `AMREX_BENCH_DIR` at the builds.

On a cluster, with a preset for its partition (`profiling/clusters/pitagora.toml`; without one every
job asks for a single node),

```bash
export SBATCH_ACCOUNT=<account>
PRESET="--cluster-config profiling/clusters/pitagora.toml"
scope-profiler jobs run benchmarks/scaling/smoke.toml $PRESET    # first: every kind of run, small
scope-profiler jobs run profiling/amr_pic.toml $PRESET --upload
scope-profiler jobs run profiling/halos.toml $PRESET --variant 3d_weak --upload
```

submits one job per run, packages the profiles with the machine, the commit and the mesh of
each run, and pushes them to the public results repository
[max-models/profiling-catalog](https://github.com/max-models/profiling-catalog). Every upload
is a new execution of its case, so the section follows the runs without a change here;
`make profiling` fetches them and writes the pages before `make docs-dev` and `make docs-build`.

`python benchmarks/scaling/report.py _profiling_jobs/packaged` prints the same runs as tables: time,
parallel efficiency, ratio to AMReX and the largest memory of a rank.
