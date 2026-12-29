# patchwork on a cluster

The strong- and weak-scaling cases of patchwork are `scope-profiler jobs` case files in
[`profiling/`](../../profiling): B2 (`poisson_3d.toml`, `NodalPoisson` in 3D with the multigrid split over
the ranks), B4 (`halos.toml`, halos and restriction in 2D and 3D), B6 (`markers.toml`, markers with
mpiparticles) and the PIC cycle on an adaptive mesh (`amr_pic.toml`). B2, B4 and B6 run on 1 to 512 ranks,
with AMReX beside patchwork, and patchwork also with 4 threads per rank.

## Run

On the login node, once: load the MPI module of the preset
([`profiling/clusters/`](../../profiling/clusters)), then install patchwork and mpiparticles and build the AMReX drivers
([`benchmarks/amrex/README.md`](../amrex/README.md)).

```sh
uv sync --extra dev --extra mpi
uv pip install "mpiparticles @ git+https://github.com/max-models/mpiparticles@devel"
export AMREX_BENCH_DIR=<folder with drv2/ and drv3/> SBATCH_ACCOUNT=<account>
export SCOPE_PROFILER_CLUSTERS=$PWD/profiling/clusters/pitagora.toml

uv run --no-sync scope-profiler jobs run benchmarks/scaling/smoke.toml     # first: every kind of run, small
uv run --no-sync scope-profiler jobs sweep profiling/{poisson_3d,halos,markers,amr_pic}.toml
uv run --no-sync python benchmarks/scaling/report.py _profiling_jobs/packaged > scaling.md
```

- Start it with `uv run` (or in an activated environment): the job scripts activate the environment they
  were made in.
- The sweep submits one job per run and packages each as it finishes, so it has to stay alive: run it in `tmux`.
- `--scheduler dry-run` of `jobs run` only writes the job scripts. `--upload` pushes the profiles to
  [max-models/profiling-catalog](https://github.com/max-models/profiling-catalog), from where
  the Profiling section of the docs shows them.
- `report.py` lists the runs that failed, and those where MPI saw another number of ranks than were asked for
  (`srun` and the MPI library do not fit; try `export SLURM_MPI_TYPE=pmix`).
- Without `sbatch` the same commands run one after the other on this machine, up to its number of cores.

The drivers grow a case with the ranks with `--weak`, cut the levels into patches with `--box` and spread them
with `--placement` ([`profiled.py`](../amrex/profiled.py)). Their regions (`b2.setup`, `b4.fill`,
`b6.migrate`, ...) carry the names of the AMReX drivers' timers.

## The split multigrid

`bench_multigrid.py` times `DistributedMultigridBackend` on a 3D box with two electrodes (setup, a
new reaction, a V-cycle, a solve); `--serial` times `MultigridBackend` on the same box:

```sh
OMP_NUM_THREADS=1 mpirun -n 4 python benchmarks/scaling/bench_multigrid.py
```

## The MHD step

A step of fluidplasma's `MHD2D` on three levels, and a regrid, is a case of fluidplasma
(`profiling/mhd_amr.toml` there), since fluidplasma depends on patchwork.
