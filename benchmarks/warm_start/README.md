# Warm start versus LU

Question: on one fixed refined 2D mesh solved repeatedly for a smooth source that moves
a little each step, which wins, the reused direct LU factorization or the geometric
multigrid with the last solutions as starting guesses (`warm_start`)? `warm_start.py`
times the setup, the first solve and ten solves with the source moved by 0, 0.005, 0.02
or 0.05 domain widths per step, for a box with one centred patch at ratio 2 and sizes
32, 64 and 128 cells per side, on one rank and one thread.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \
  benchmarks/warm_start/warm_start.py --json results.json --markdown RESULTS.md
```

The default run takes a few seconds. It records the unknowns, the path and solver class
that actually ran, the setup, the first and the median of the later solves, the median
iteration count and the total time of setup plus all ten solves. A warm-up on a 64-cell
mesh loads the compiled kernels first.

## Options

- `--cases NAME ...`: case names or glob patterns (default: all six cases).
- `--shifts 0 0.02 ...`: source moves in domain widths per step (default: `0 0.005 0.02 0.05`).
- `--solves N`: repeated solves after the first (default: 10).
- `--json PATH` and `--markdown PATH`: write all rows or the table.
- `--no-warmup`: skip the untimed warm-up.

## Cases

| Case | Operator | Mesh |
| --- | --- | --- |
| `nodal-32`, `nodal-64`, `nodal-128` | nodal | `n x n` box with one centred patch at ratio 2 |
| `cell-32`, `cell-64`, `cell-128` | cell | the same meshes; below 4096 leaf cells `CellMultigrid`, above `CompiledCellSolver` |

## What the run shows

[`RESULTS.md`](RESULTS.md) has the full table. On one run:

- Warm starting cuts the multigrid iterations about in half for a moving source (nodal
  128: 10 -> 5 at shift 0.005, 10 -> 8 with 4 kept or 6 with 8 kept at 0.02; cell 128:
  7 -> 4 at 0.005 and 7 -> 4 to 6 at 0.02) and to zero for the same source twice.
  Keeping 8 solutions instead of 4 rarely helps and costs a little more.
- The multigrid setup is much cheaper than the LU's: at 128 cells 5.4 to 5.7 ms against
  48 to 50 ms for nodal, 0.6 ms against 61 to 73 ms for the compiled cell solver.
- For the same source (`shift = 0`) the warm-started multigrid wins outright at 128
  cells: 0.47 ms per solve against 1.55 ms for nodal LU, and 0.43 ms against 1.71 ms for
  cells.
- For a moving source the reused LU usually has the faster solve: at 64 cells it is 3 to
  4 times faster per solve (nodal 0.21 ms against 0.73 ms; cell 0.25 ms against 0.57 ms)
  and pays back its setup after about 9 to 40 solves. At 128 cells the nodal LU is still
  faster per solve (1.55 to 1.65 ms against 1.86 to 2.80 ms), while the compiled cell
  multigrid is comparable at the slowest shift (1.66 ms against 1.79 ms) and slower at
  faster shifts (1.95 to 2.43 ms against 2.02 to 2.17 ms).
- Counting the whole ten-solve sequence, the warm-started multigrid is cheaper at 128
  cells for all shifts (30 to 37 ms against 64 to 70 ms for nodal; 21 to 28 ms against
  82 to 96 ms for cells), because the LU setup dominates a short sequence.

Verdict: keep the reused LU as the default for long runs on fixed small and medium 2D
refined meshes, and choose the warm-started multigrid for nearly static sources, large
meshes or short sequences where its setup dominates. This is a measured comparison, not
a change to the default backends.
