# Tiled marker spike (7.2, #1601)

Scratch prototype for the 2026-12-24 AMReX plan spike "tiled marker kernels
and buckets". No patchwork API or devel file is changed.

## Files

- `tiled_cpu.cpp`: host C++ (OpenMP) counting-sort buckets (linear tiles,
  Morton tiles, finest cells), flat unique-node deposit with per-thread
  private field copies, and gather.
- `tiled_cuda.cu`: the same geometry and bucket keys on CUDA: histogram +
  CUB exclusive scan + atomic scatter; one-thread-per-marker atomic deposit
  and gather; an experimental one-block-per-tile shared-memory node hash
  deposit (`HSIZE=2048`, only used for the safe tile sizes in the run script).
- `run.py`: B6 hierarchy (3 nested levels, 2D n=64 / 3D n=32), benchmark
  harness and result JSONL writer. It also measures the current patchwork
  path and the validation cases (B6 boundaries, periodic seams, upper faces).
- `nsys_probe.py`: one operation per Nsight Systems capture range, used to
  count CUDA kernel launches, memsets, D2D copies and synchronisations.

The prototype uses a flattened **unique-node** buffer (`CompositeNodes`
numbering) instead of patch-local fields with halos, so a single deposit
kernel has no `accumulate_halos` and a single gather has no `exchange_halos`.
This is a single-rank design; a distributed delivery needs either local
unique nodes plus halo/owner exchange or the block-flat layout of 4.1/4.2.

Positions are component-major `(ndim, n)`, charges `(n,)`, float64. The leaf
lookup, gap-wall crossing and bilinear weights are the ones of
`patchwork.kernels.deposit_nodes_c.c` / `deposit_nodes_cuda.cu`. Only the
single-rank uniform/graded-free path is prototyped (mapped/cylindrical
hierarchies are outside the spike).

## Build

```bash
cd /home/lpgp/git_repos/max-models/worktrees/patchwork-amrex-spike-tiled
uv pip install --python .venv/bin/python -e ".[mpi,amg,pyccel,plot]"
uv pip install --python .venv/bin/python cupy-cuda13x==14.3.0
# mpifield/mpiparticles are needed by the B6 harness
uv pip install --python .venv/bin/python -e /home/lpgp/git_repos/max-models/mpiparticles
g++ -O3 -std=c++17 -fopenmp -fPIC -shared \
    benchmarks/amrex/tiled_spike/tiled_cpu.cpp -o /tmp/opencode/libtiled_cpu.so
nvcc -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler -fPIC \
    benchmarks/amrex/tiled_spike/tiled_cuda.cu -o /tmp/opencode/libtiled_cuda.so -lcudart
# or simply: .venv/bin/python benchmarks/amrex/tiled_spike/run.py --compile ...
```

`TILED_LIB_DIR` (default `/tmp/opencode`) selects where the `.so` files live.

## Run

Main comparison (baseline + prototype, 2D/3D, 1e5/1e6/1e7, CPU and GPU):

```bash
OMP_NUM_THREADS=1 todo heavy -- .venv/bin/python \
  benchmarks/amrex/tiled_spike/run.py --family all --backend all \
  --suites main --counts 100000,1000000,10000000 --repeats 3 \
  --out /tmp/opencode/tiled_main.jsonl
```

Other suites: `--suites validation`, `sweep` (tile sizes/orders at 1e6),
`threads` (CPU 1/2/4/8 at 1e6), `uneven` + `persistent` (edges).
Nsight counts for a selected operation:

```bash
todo heavy -- bash -c 'for op in build deposit_unsorted gather_sorted; do
  nsys profile --force-overwrite=true -o /tmp/opencode/nsys_tiled/${op}_2d \
    --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    .venv/bin/python benchmarks/amrex/tiled_spike/nsys_probe.py \
    --ndim 2 --op $op --tile 8 --repeats 5
done'
```

## Method and notes

- CPU timings are the host clock; GPU timings synchronise the CUDA default
  stream before and after every call and take the median of 3 repeats
  (`--repeats`). One warm call is excluded; workspaces are allocated before
  the timed calls and reused.
- `build` (bucket counting sort) is timed without diagnostics; bucket
  counts/offsets are fetched only once in setup for the load-imbalance
  columns, outside timed operations.
- GPU steady deposit/gather have no host-device copies and no internal host
  synchronisation; the wrapper has two synchronisations per call. Nsight
  confirms the kernel/memcpy/memset counts per call. Build is 4 kernel
  launches (histogram, CUB scan init + scan, scatter), one `cudaMemsetAsync`
  on the counts and one D2D `cudaMemcpyAsync` from offsets to cursors. Reset
  in deposit is one `cudaMemsetAsync` of the node field. Setup (geometry and
  marker upload once, first workspace allocation) is reported separately;
  steady rows have `bytes_to_device = bytes_to_host = 0`.
- `marker_bytes` is the logical marker traffic of one call: build reads
  `(ndim+1)n` doubles and writes `(ndim+2)n` doubles (sorted positions,
  charges, perm); deposit reads `(ndim+1)n`; gather reads `ndim*n` and writes
  `n` result values. It does not include bucket counts/keys workspace traffic
  or the field's corner updates. `setup_bytes_h2d` includes the geometry
  tables plus the markers first upload.
- B6 CPU baseline is measured with `OMP_NUM_THREADS=1` (thread table also
  measures the baseline at 2/4/8 threads in separate processes). CPU timings
  on the shared machine varied up to ~2-3x between passes; GPU timings were
  steady. The current patchwork path is devel `381a140` (includes #151); the
  prototype uses the same hierarchy, markers and field dtypes.
- `tiled_blocks=True` is the experimental tile-block shared hash kernel. It
  is expected to be slower under load imbalance/shared atomics and is kept to
  record the negative result; production candidate is the one-launch
  thread-per-marker flat kernel plus counting-sort buckets.
