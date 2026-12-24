# Spike 7.3 (#1602): compiled and incremental regrid on B5

Branch `max/amrex-spike-regrid` off `origin/devel` `381a140` (includes the merged #151 regrid
kernels for cluster 2D: `gradient_tags_2d`, `new_boxes_2d`, `transfer_cells_2d`, and
`_fast_rebuilt_2d`). No devel API change and no devel PR.

## Commands and environment

```
PYTHONPATH=$PWD/src <study-venv-python> benchmarks/amrex/regrid_spike.py
PYTHONPATH=$PWD/src <study-venv-python> benchmarks/amrex/regrid_spike.py --reference
PYTHONPATH=$PWD/src <study-venv-python> benchmarks/amrex/bench_mesh.py --mode regrid --steps 20
```

Study venv (`/home/lpgp/git_repos/max-models/studies/code_studies/patchwork_amrex/.venv`):
Python 3.13, numpy 2.5.5, scipy 1.18.1, pyamg 5.4.1, petsc4py 3.26.2; one thread, host
`lenovo-p16-en` (shared). `--reference` disables the compiled quadtree and runs the existing
Python `quadtree_boxes`; the cluster path is the same in both.

## Prototype changes in this branch

- `src/patchwork/kernels/quadtree_boxes_2d/quadtree_boxes_2d_cpp.cpp` (+ `__init__.py`,
  `quadtree_boxes_2d_pyccel.py`): C++ bit-matrix quadtree for a full rectangular 2D
  non-periodic hierarchy (`block_size` multiple of ratio 2, no `forbid`): buffers tags per
  level, grows by `buffer`, coarsens the finer nesting margin, checks `block_size/2` blocks
  and emits aligned boxes; fallback to the Python path for every other configuration.
- `src/patchwork/mesh/regrid.py`: `_quadtree_boxes_2d_full` packs tags and calls that kernel
  when applicable, else uses the vectorised Python fallback (same boxes). `quadtree_boxes`
  calls it before the general path.
- `benchmarks/amrex/regrid_spike.py`: phase timing, exactness/edge comparison and table.

## Phase table (median ms per step; B5 moving charge 32x32 base, 20 steps x 3 cycles)

| method | tag | combine | boxes | rebuild+transfer | total | levels | patches | cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cluster (study B5) | 0.020 | 0.005 | 0.033 | 0.033 | **0.092** | 5 | 11 | 5592 |
| cluster (bench_mesh call) | | | | | **0.100** | 5 | 11 | 5592 |
| quadtree, C++ boxes | 0.023 | 0.006 | 0.081 | 0.098 | **0.208** | 5 | 97 | 7168 |
| quadtree, reference Python boxes | 0.025 | 0.006 | 1.111 | 0.101 | **1.246** | 5 | 97 | 7168 |

- Study baseline 2026-12-24: patchwork 5.7 ms/step (at `6d079ba`, before #151); AMReX
  25.11: 0.109 ms (bf=2, 5 levels, 15 patches, 5940 cells) and 0.113 ms (bf=8, 5 levels,
  13 patches, 8768 cells). The B5 box used here is the full study box: 5 levels, 11
  patches, 5592 cells; not a smaller box. Current devel after #151 is 0.100 ms/step, about
  AMReX's 0.11 ms.
- Stationary quadtree example (32x32, block_size=8, 3 tag levels, 373 patches): C++ boxes
  0.167 ms vs reference 0.982 ms; rebuild 0.344 ms; tag 0.179 ms; total 0.690 ms vs 1.575 ms.
- Placement on 96 quadtree patches (Python, 4 ranks): `curve_ranks` 0.155 ms,
  `knapsack_ranks` 0.135 ms; not on the single-rank B5 path (placement bypassed by
  `_fast_rebuilt_2d`), but material for multi-rank 3.3.
- No-change regrid (`mesh.regrid` with the same tags/boxes): 0.049 ms, field values equal.
  A prototype clone (copy flat fields once) was 0.059 ms, slower than the current C++ copy
  path, so no-change cloning is not a win; the current path is already near minimal.
- Shared boxes between consecutive B5 steps: cluster 1.0 of 13 (8 %) — incremental reuse
  has almost nothing to save on the B5 cluster case; quadtree 66.2 of 90.4 (73 %) — an
  incremental quadtree could estimate saving 73 % of its rebuild (0.098 ms -> ~0.027 ms,
  total ~0.14 ms) plus array allocations; needs an API for reusing unchanged patch arrays
  (or an in-place regrid), not present in devel.

## Exactness and edges (prototype vs reference fallback)

All cases below have boxes equal and every field bit-equal (`np.array_equal`), and
conservative integrals equal within 1e-12:

- `quadtree` with `node`, `cell`, `x-face`, `y-face`, `x-edge`, `y-edge`, and conservative
  `cell`; periodic `(True, False)` seam; notched L hierarchy.
- patch add/remove and level creation/removal: separate/overlap blobs, adding level 3,
  removing level 3, empty tags removing all refined levels.
- periodic/notched use the Python fallback (the C++ path refuses them as outside its domain);
  the fields still match current transfer bit for bit.
- boundary of the fast path: `block_size` must be a multiple of ratio 2 and divide the base
  shape by 2, full rectangular non-periodic, no `forbid`; otherwise the general path runs.
- `--reference` comparison on all cases produced identical boxes/fields; the C++ kernel was
  checked against the original Python quadtree boxes on B5 and ring tags (200/200 and all
  cycles equal).

## Is <= 0.15 ms reachable; what is left for 3.3

- **B5 moving charge (cluster): already 0.10 ms** (<= 0.15 ms; equals AMReX 0.11 ms).
  Breakdown: tag 0.020, combine 0.005, boxes 0.033, rebuild+transfer 0.033; wrapper/call
  overhead ~0.01. To reach the plan target **<= 0.08 ms (0.7x AMReX)** the remaining work is
  cutting `new_boxes_2d`/`gradient_tags` wrapper overhead and Python `Patch`/`DistributedArray`
  metadata creation (~0.03 ms); the kernels themselves are a few microseconds.
- **Quadtree B5: 0.21 ms with compiled boxes (was 1.25 ms)** — above 0.15 only because
  rebuild (0.098 ms for 97 patches) dominates; incremental reuse of the 73 % shared blocks
  is the clear next step (estimated ~0.14 ms), requiring reuse of unchanged patch/field
  arrays (or in-place regrid) as a 3.3 design decision. Stationary 373-block quadtree is
  0.69 ms (tag 0.18 + boxes 0.17 + rebuild 0.34), not near 0.15; incremental reuse of boxes
  and a faster `function_tags` would be needed.
- **Placement** is Python (`curve_ranks` 0.155 ms, `knapsack_ranks` 0.135 ms for 96 patches,
  4 ranks) and was not on the single-rank B5 path; compile it in C++ for multi-rank 3.3.
- **Files/changes for 3.3:** port `quadtree_boxes_2d_cpp.cpp` (currently 2D full
  non-periodic, ratio 2, no `forbid`) and extend to 3D octree, periodic/notched cutting
  (`forbid`, min_patch_size), keep the Python fallback; add C++ `curve_ranks`/`knapsack_ranks`;
  add an incremental quadtree path (reuse unchanged boxes/fields; cluster B5 shared boxes
  only 8 %, so do not build incremental for cluster); reduce tag/boxes wrapper/object churn
  for the 0.08 ms cluster target; leave `_fast_rebuilt_2d` metadata for later. No production
  API change was made in this spike.
