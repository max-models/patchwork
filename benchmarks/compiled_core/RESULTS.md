# Results

Run 2026-12-07 on a 4-core container (Intel Xeon @ 2.10 GHz), one thread, Python 3.13,
GCC 13.3, Rust 1.97, patchwork at 980df55. B4's meshes (`benchmarks/amrex/bench_mesh.py`):
a base of boxes of 64 cells, a fine level over the middle half in tiles, a cell field with
a halo of one. Medians of 5 builds (fewer for Python at 4096 patches), 20 to 50 executions;
single runs, so differences under about 20% are noise. The AMReX column is from
`benchmarks/amrex/RESULTS.md` (2026-11-22, the same kind of container), not rerun.

## Correctness

Both cores give patchwork's halos and restriction exactly (difference 0) in all 24 cases
of `check.py` (2D and 3D, cells and nodes, periodic, L-shaped domain, three levels); the
flat execution agrees to 2.2e-16 (the order of the sums in the cell mean).

## Building the schedules (ms)

| case | fine patches | Python (today) | C++ geometry | Rust geometry | C++ + patchwork objects | Rust + patchwork objects | C++ flat | Rust flat |
|---|---|---|---|---|---|---|---|---|
| 2D, tile 32 | 16 | 11.9 | 0.25 | 0.26 | 6.1 | 6.9 | 0.51 | 0.49 |
| 2D, tile 16 | 64 | 31.8 | 0.29 | 0.29 | 10.6 | 11.5 | 0.66 | 0.72 |
| 2D, tile 8 | 256 | 111 | 0.41 | 0.42 | 31.6 | 38.8 | 1.0 | 1.2 |
| 2D, tile 4 | 1024 | 462 | 0.97 | 0.97 | 122 | 114 | 2.3 | 2.7 |
| 3D, tile 16 | 8 | 22.2 | 1.2 | 1.1 | 11.8 | 18.2 | 1.9 | 2.6 |
| 3D, tile 8 | 64 | 80.1 | 1.7 | 1.6 | 27.3 | 27.3 | 2.6 | 2.4 |
| 3D, tile 4 | 512 | 613 | 3.1 | 3.1 | 154 | 147 | 5.1 | 5.3 |
| 2D, n 256, tile 4 | 4096 | 2260 | 3.8 | 3.7 | 590 | 716 | 8.6 | 9.3 |
| 3D, n 64, tile 4 | 4096 | 6150 | 20.7 | 21.5 | 1790 | 1960 | 53 | 44 |

"geometry" is the compiled call alone (with its arrays out); "+ patchwork objects" adds the
copies, buffers and `CopyPlan` of today's patchwork, built from it; "flat" is the
geometry plus the flat gather/scatter indices and the two flat arrays.

## Filling the halos and restricting (ms): fill / restrict

| case | fine patches | patchwork today | flat (C++ indices) | flat (Rust indices) | AMReX |
|---|---|---|---|---|---|
| 2D, tile 32 | 16 | 0.23 / 0.43 | 0.025 / 0.095 | 0.026 / 0.096 | 0.015 / 0.039 |
| 2D, tile 16 | 64 | 0.55 / 0.91 | 0.029 / 0.098 | 0.030 / 0.096 | 0.044 / 0.054 |
| 2D, tile 8 | 256 | 1.9 / 2.9 | 0.042 / 0.095 | 0.043 / 0.098 | 0.21 / 0.12 |
| 2D, tile 4 | 1024 | 7.0 / 11.3 | 0.066 / 0.097 | 0.077 / 0.106 | 0.66 / 0.29 |
| 3D, tile 16 | 8 | 0.52 / 0.69 | 0.30 / 0.14 | 0.27 / 0.14 | 0.10 / 0.044 |
| 3D, tile 8 | 64 | 1.3 / 1.3 | 0.38 / 0.14 | 0.38 / 0.14 | 0.21 / 0.060 |
| 3D, tile 4 | 512 | 6.6 / 6.5 | 0.61 / 0.16 | 0.63 / 0.15 | 1.3 / 0.20 |
| 2D, n 256, tile 4 | 4096 | 26 / 43 | 0.29 / 0.42 | 0.31 / 0.44 | |
| 3D, n 64, tile 4 | 4096 | 49 / 53 | 4.5 / 1.4 | 3.7 / 1.2 | |

The flat columns run the same NumPy gathers; only the indices come from different libraries.

## Findings

- **C++ and Rust are equally fast.** The geometry takes the same time in both (0.97 ms
  for 1024 patches in 2D, 21 ms for 4096 in 3D), and so does everything built on it.
  The language does not decide the speed; the choice is about the toolchain and the
  ecosystem (cunumpy builds C, and its CUDA kernels are C++).
- **The geometry gets 200-475x faster** (462 ms to 0.97 ms at 1024 patches in 2D, 613
  to 3.1 ms at 512 in 3D), and it grows linearly with the patches (2D: 1024 to 4096
  patches, 1.0 to 3.8 ms).
- **On today's patchwork objects that is only 3.5-4x**: with the compiled geometry,
  98% of the build is the Python that turns it into copies (per-copy tuples,
  `mpa.zeros` per buffer, `mpiarray.CopyPlan` from tuples; 1024 patches in 2D: CopyPlan
  73 ms, rows into box tuples 26 ms, buffers 21 ms, the compiled call 4.5 ms). A compiled
  core pays only together with a `CopyPlan` that takes index arrays and buffers that are
  not one object per copy.
- **The flat end state beats AMReX from about 64 patches on.** With the schedule as flat
  gather/scatter indices, a halo fill of 1024 patches in 2D takes 0.07 ms (AMReX 0.66,
  patchwork today 7.0) and the restriction 0.10 ms (AMReX 0.29, today 11.3); in 3D with
  512 patches 0.61 / 0.16 ms (AMReX 1.3 / 0.20). The build takes 2.3 ms at 1024 patches
  (today 462 ms). The fill costs about the same for any number of patches: it does not
  loop over them. With few large patches AMReX stays ahead (16 patches in 2D: 0.015 against
  0.025 ms; 8 in 3D: 0.10 against 0.30 ms): there a NumPy call's fixed cost and the
  generic fancy indexing lose to AMReX's box loops; a compiled gather kernel would close it.

## Not covered

- MPI: the flat layout is serial. On several ranks each rank would hold its patches' flat
  array and the copies between ranks would go through one Alltoallv of the gathered
  values (mpiarray's `CopyPlan` from index arrays).
- The quadratic interpolation, r-z geometry, `level=` and `below=` schedules, the reuse of
  halo records across a regrid (with a 2 ms build it may no longer be worth keeping).
- GPU: the flat gathers would be CuPy gathers or one cunumpy kernel; not tried.
- A rerun of AMReX on the same day.
