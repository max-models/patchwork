# Compiled core: C++ against Rust

A prototype for the question "would a compiled core make patchwork faster, and in which
language?". The halo and restriction schedules of a hierarchy (the geometry behind
`HaloExchange`, bilinear, and `Restriction`) are computed in one compiled call, written
twice with the same algorithm and the same C ABI:

- `cpp/schedule.cpp`: C++17, `g++ -O3 -march=native`;
- `rust/src/lib.rs`: Rust, release with LTO and `target-cpu=native`, no crates.

Both are loaded with ctypes (`core.py`), so the two differ only in the language. On top:

- `FastHaloExchange`, `FastRestriction`: patchwork's own copies, buffers and
  `mpiarray.CopyPlan` built from the compiled geometry, so that `exchange_halos` and
  `restrict` run unchanged on them;
- `FlatSchedule`: the data-oriented end state. One flat array per field (all patch
  storages, halos included), one for the coarse buffers, and the schedule as
  gather/scatter indices: a halo fill is three NumPy gathers, a restriction one per level.

Serial only (one rank, every patch on it), bilinear interpolation, Cartesian.

## Run

```bash
./build.sh                               # both libraries
python check.py                          # patchwork's values, with each core's schedules
python check.py --flat                   # the flat execution against patchwork's
OMP_NUM_THREADS=1 python bench.py --large   # B4 timings, one JSON line per case
```

`check.py` compares every value (halos included) after `restrict` and `exchange_halos` on
2D and 3D hierarchies with three levels: cells and nodes, periodic or not, an L-shaped
domain. Results in [RESULTS.md](RESULTS.md).
