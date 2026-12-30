# Solver scorecard

`scorecard.py` times `NodalPoisson` and `CellOperator` over a matrix of domains, maps and
refinements, and prints which solve path actually ran. Each row records the unknowns, the
selected backend or solver class, the setup time, the first solve and the median of the
repeated solves. A backend that refuses a case stays in the output with its reason.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --no-sync python \
  benchmarks/scorecard/scorecard.py --json /tmp/scorecard.json --markdown RESULTS.md
```

The default run takes about 10 s on one core. Every row first runs one untimed setup and
solve to load the compiled kernels; pass `--no-warmup` to time that first call as well.
The repeated solves use a slightly moved Gaussian source, so they are new right-hand sides
on the same operator. Timings are for a single rank and one thread.

## Options

- `--solves N`: repeated solves after the first (default 3); the median is reported.
- `--cases NAME ...`: case names or glob patterns (default: all cases).
- `--backends NAME ...`: restrict to these backend names.
- `--no-warmup`: skip the untimed warm-up setup and solve.
- `--json PATH`: write all rows, including failures, as JSON.
- `--markdown PATH`: write the table as Markdown.

## Cases

| Case | Operator | Mesh |
| --- | --- | --- |
| `box-2d-uniform` | nodal | 48 x 48 box, Dirichlet faces |
| `box-2d-refined` | nodal | 32 x 32 box with two nested centred patches |
| `box-3d-uniform` | nodal | 20^3 box, Dirichlet faces |
| `box-3d-refined` | nodal | 12^3 box with one centred patch |
| `table-2d-refined` | nodal | 24 x 24 Colella table map with one patch |
| `annulus-2d-uniform` | nodal | 36 x 72 polar annulus, analytic map |
| `annulus-2d-refined` | nodal | 16 x 32 polar annulus with one patch |
| `colella-3d-refined` | nodal | 10^3 Colella map with one patch |
| `annulus-3d-uniform` | nodal | 10 x 20 x 10 polar annulus, analytic map |
| `annulus-3d-refined` | nodal | 8 x 16 x 8 polar annulus with one patch |
| `cell-box-2d-uniform` | cell | 48 x 48 box, Dirichlet faces |
| `cell-box-2d-refined` | cell | 44 x 44 box with two centred patches (4840 leaf cells) |
| `cell-box-3d-uniform` | cell | 20^3 box, Dirichlet faces |
| `cell-box-3d-refined` | cell | 12^3 box with one centred patch |
| `cell-box-3d-large` | cell | 28^3 box, above the 3D auto LU limit |
| `cell-annulus-2d-uniform` | cell | 24 x 48 polar annulus, analytic map |
| `cell-annulus-2d-refined` | cell | 16 x 32 polar annulus with one patch |
| `cell-colella-2d-refined` | cell | 24 x 24 Colella map with one patch |

[`RESULTS.md`](RESULTS.md) has one run on `devel` and its worst cases.
