# patchwork


<!-- README.md is generated from README.qmd: edit the .qmd and run `make readme`. -->

[![Tests](https://github.com/max-models/patchwork/actions/workflows/test_pytest.yml/badge.svg)](https://github.com/max-models/patchwork/actions/workflows/test_pytest.yml)
[![Static
analysis](https://github.com/max-models/patchwork/actions/workflows/static_analysis.yml/badge.svg)](https://github.com/max-models/patchwork/actions/workflows/static_analysis.yml)
[![Docs](https://github.com/max-models/patchwork/actions/workflows/docs.yml/badge.svg)](https://max-models.github.io/patchwork/)
[![codecov](https://codecov.io/gh/max-models/patchwork/branch/main/graph/badge.svg)](https://codecov.io/gh/max-models/patchwork)
[![PyPI](https://img.shields.io/pypi/v/patchwork-amr.png)](https://pypi.org/project/patchwork-amr/)
[![Python](https://img.shields.io/pypi/pyversions/patchwork-amr.png)](https://pypi.org/project/patchwork-amr/)

Patchwork is a small block-structured adaptive mesh library in 1D, 2D
and 3D. It stores cell-centered or node-centered fields on nested
rectangular patches using
[`mpiarray`](https://github.com/max-models/mpiarray). The same API works
without MPI installed or launched; under `mpiexec`, after installing the
optional `mpi` extra, each patch lives on the ranks you give it (one for
a small patch, several for a large one) with a communicator of its own,
and `exchange_halos` fills every patch’s halo from its neighbours and
the level below, wherever they are. Matplotlib plots make the level
layout and each patch’s cell grid visible.

It provides hierarchy construction, patch validation, mpiarray-backed
field storage, plotting, and composite linear solves:

- `solve_poisson`: cell-centered finite volumes with one constant
  Dirichlet value on the domain boundary;
- `NodalPoisson`: node-centered, the five-point Laplacian wherever the
  mesh is uniform, with Dirichlet and Neumann faces, periodic axes and
  embedded bodies at fixed potentials. It is factorized once and solved
  many times, which is what a particle-in-cell code needs. With
  `backend="petsc"` (the `petsc` extra) every rank assembles only the
  rows of its patches’ nodes and PETSc solves them together (a Krylov
  method with algebraic multigrid). With `coefficient=` it is
  `-div(K grad phi)`, a scalar or a symmetric tensor per leaf cell (the
  implicit particle step’s permittivity plus susceptibility), and
  `backend="multigrid"` solves it by geometric multigrid over the
  patches, in a number of iterations that does not grow with the
  refinement levels or the cell count; `backend="distributed-multigrid"`
  splits that multigrid over the MPI ranks, without PETSc.
- `CellOperator`: cell-centered, `-div(a grad u) + c u = f` with a
  variable diffusion coefficient and a real or complex reaction (a skin
  layer, an inductive field), the same faces, periodic axes and bodies,
  quadratic interpolation along coarse-fine faces (conservative face by
  face, or symmetric), factorized once; fixed and floating bodies
  (`EmbeddedFloating`, one unknown with a given net flux), bodies made
  of cells (`cell_body`), and the gradient and curl of a solution from
  the operator’s own faces.

A hierarchy can also be the axisymmetric r–z plane
(`AMRHierarchy(geometry="cylindrical")`): cells are rings, `integral`,
`restrict` and conservative regridding weight them by their volumes, and
`CellOperator` takes the curl-curl of an azimuthal component
(`component="azimuthal"`), the operator of a magnetoquasistatic field.

`regrid` places the patches itself: tag the cells that need finer cells
(by a field’s change across a cell, a function of the position, or by
hand), and it covers them with properly nested patches (Berger-Rigoutsos
clustering, or the blocks of a quadtree with `method="quadtree"`) and
moves the fields over; `marker_tags` tags the cells that hold too many
markers.

Markers live on the patches too: `locate` finds the finest patch of each
point (a compiled kernel; the NumPy versions run without a compiler),
`owner` and `migrate` put each marker on the rank that holds its cell,
and `deposit` spreads the charge of the markers over the nodes
(cloud-in-cell) patch by patch. `accumulate_halos` then brings it to the
composite nodes: the halos of the blocks and the copies of a node in
several patches are added to one copy, the one
`CompositeNodes.from_patches` reads, so the charge is that of
`CompositeNodes.deposit`, to round-off. `interpolate` is the transpose:
each marker reads a node field in its own patch (after
`exchange_halos`), so a field computed patch by patch is seen as its
patch has it. Both run patchwork’s compiled linear weighting on each
patch block. `regrid` can fill the halos afterwards (`fill_halos`), keep
patches off given cells (`forbid`, for example a periodic seam) and off
one-cell-wide shapes (`min_patch_size`); a patch can be placed by a
function (`placement`) and a large one split over ranks
(`max_cells_per_rank`).

The composite solve is distributed too: with `backend="petsc"` or
`"distributed-multigrid"` no rank holds the whole matrix or numbers all
nodes, and the ranks solve the refined mesh together, in 2D and 3D (see
the [distributed
solve](https://max-models.github.io/patchwork/numerics/solvers-distributed/)).

## Fields on uniform grids

`patchwork.fields` holds `Field`: the values on the nodes of a uniform
1D, 2D or 3D grid (one or more components per node) as an `mpiarray`
distributed array with halo nodes. It interpolates the field at marker
positions (`Field.gather`) and deposits marker values onto the nodes
(`Field.scatter`) with linear (cloud-in-cell), quadratic or cubic
B-spline weights, or a weighting of your own, through kernels compiled
as C++ (CPU, OpenMP), CUDA (CuPy arrays) or Metal (Apple-silicon GPUs),
with NumPy versions as the fallback. `Weighting` holds a pair of deposit
and gather kernels; `splines(p)` returns the matching node and edge
weightings for any degree, `edge_weighting` (`WHITNEY`) handles edge
fields and current paths, `LineGrid` lines of graded nodes, and
`FaceField` a divergence-free magnetic field on faces from its vector
potential. Fields support arithmetic and ufuncs, gradients, smoothing,
reductions, `deposit_density` with `node_volumes`, evaluation to xarray,
plotting through plasma-plots and NetCDF export/load:

``` python
import numpy as np

from patchwork import QUADRATIC, Field

phi = Field(
    ndim=2, lower_bound=(0.0, 0.0), upper_bound=(0.1, 0.05), num_gridpoints=(101, 51)
)
x, y = np.meshgrid(*phi.get_grid_points(), indexing="ij")
phi.set_field_data(1000.0 * np.exp(-((x - 0.05) ** 2 + (y - 0.025) ** 2) / 1e-4))
E = -phi.gradient()
positions = np.random.default_rng(0).random((2, 10_000)) * [[0.1], [0.05]]
E_at_markers = E.gather(positions)
density = Field(
    ndim=2, lower_bound=(0.0, 0.0), upper_bound=(0.1, 0.05), num_gridpoints=(101, 51)
)
density.scatter(positions, np.ones((1, 10_000)), QUADRATIC)
```

The fields and their kernels have a
[Fields](https://max-models.github.io/patchwork/fields/) section and
examples in the docs, and `patchwork.kernels` holds the compiled gather,
scatter, spline, edge and path kernels behind them.

## Quick example

``` python
from patchwork import AMRHierarchy, plot_patches

mesh = AMRHierarchy(base_shape=(32, 24))
fine = mesh.add_patch(level=1, box=((16, 48), (12, 36)))
mesh.allocate_field("density")
fine.field("density").local[:] = 1.0
fig, ax = plot_patches(mesh, field="density")
fig.savefig("mesh.png", dpi=180)
```

![Two-level mesh showing the coarse grid, fine patch, and a sample
density field](docs/public/figures/two_level_mesh.png)

## Node-centered Poisson solve

``` python
import numpy as np
from patchwork import AMRHierarchy, Dirichlet, EmbeddedDirichlet, Neumann, NodalPoisson

mesh = AMRHierarchy(base_shape=(32, 32), periodic=(False, True))
mesh.add_patch(level=1, box=((24, 40), (24, 40)))
solver = NodalPoisson(
    mesh,
    faces={"x_lower": Neumann(0.0), "x_upper": Dirichlet(100.0)},
    embedded=[
        EmbeddedDirichlet(
            inside=lambda p: np.hypot(p[0] - 0.5, p[1] - 0.5) < 0.05, value=-20.0
        )
    ],
)
x, y = solver.nodes.coordinates.T
potential = solver.solve(np.exp(-((x - 0.3) ** 2 + (y - 0.5) ** 2) / 0.01))
```

`solver.solve` can be called again with another source at the cost of
two triangular solves. Nodes of a fine patch in the middle of a coarser
cell’s edge take the interpolated value of the edge’s ends, so the
potential is continuous across patch boundaries.

![Potential around a small electrode, resolved by two nested
patches](docs/public/figures/nodal_electrode.png)

## Domains that are not rectangles

The base level can be several boxes of cells. Their union is the domain,
and the edges inside the bounding rectangle are a boundary of their own,
`"inner"`:

``` python
mesh = AMRHierarchy(
    base_shape=(32, 32),
    bounds=((-1.0, 1.0), (-1.0, 1.0)),
    base_boxes=[((0, 16), (0, 32)), ((16, 32), (16, 32))],  # an L
)
solver = NodalPoisson(mesh, faces={"x_upper": Dirichlet(1.0), "inner": Neumann(0.0)})
```

![Potential on an L-shaped domain with nested patches at its inner
corner](docs/public/figures/l_shaped_domain.png)

Patch boxes use half-open integer cell bounds on their own refinement
level. The default refinement ratio is two; `refinement_ratio=(2, 1)` refines
only across the first axis, and `[2, (4, 1)]` gives the ratio of each
level. For runnable layouts and a manufactured composite solve, see
[`examples/two_level_mesh.py`](examples/two_level_mesh.py),
[`examples/nested_patches.py`](examples/nested_patches.py),
[`examples/composite_poisson.py`](examples/composite_poisson.py),
[`examples/nodal_electrode.py`](examples/nodal_electrode.py),
[`examples/l_shaped_domain.py`](examples/l_shaped_domain.py),
[`examples/t_shaped_domain.py`](examples/t_shaped_domain.py), and
[`examples/regrid_moving_charge.py`](examples/regrid_moving_charge.py).

## Regridding

Tag the cells that need finer cells, and `regrid` covers them with
properly nested patches and moves the fields over:

``` python
# the cells to refine: also function_tags(...), or a boolean array per level
tags = gradient_tags(mesh, "rho", threshold=10.0)
mesh = mesh.regrid(tags, max_patch_size=32)  # a new hierarchy, with the fields
solver = NodalPoisson(mesh)  # numbered and factorized again
potential = solver.solve("rho")
```

A field allocated with `conservative=True` (a density) keeps its
integral through every regrid. In
[`examples/regrid_moving_charge.py`](examples/regrid_moving_charge.py) a
charge crosses a grounded box and the mesh is regridded at every step:
four levels on a 32 x 32 base, about 5,000 unknowns instead of 261,121
for a uniform mesh as fine as the finest patches. Tagging, regridding,
rebuilding the solver and solving take about 21 ms per step on one core
of an Apple M1, as long as one solve on the uniform mesh, which also
needs 0.9 s to factorize; the two potentials agree to 0.13%.

![The potential of a moving charge, with the patches that follow
it](docs/public/figures/regrid_moving_charge.png)

## Output and restart

One HDF5 file holds a hierarchy with its fields, and loads on any number
of ranks (with the `hdf5` extra); a level or a patch is an xarray
dataset (`xarray` is a core dependency):

``` python
mesh.attrs["time"] = 2.5e-7
mesh.save("state.h5")
mesh = AMRHierarchy.load("state.h5")
data = mesh.to_xarray(level=0, length_units="m")  # coordinates, units and names
```

[`tutorials/meshes/17_output_and_restart.ipynb`](tutorials/meshes/17_output_and_restart.ipynb)
shows both.

## Compared with AMReX

[`benchmarks/amrex`](benchmarks/amrex) runs the same problems in
patchwork and in [AMReX](https://amrex-codes.github.io/amrex/). The
numbers below are from [`RESULTS.md`](benchmarks/amrex/RESULTS.md)
(November and December 2026, one core of an Intel Xeon at 2.10 GHz
unless ranks are given; differences under about 20% are within the
noise):

| case                                                    | patchwork | AMReX   |
|---------------------------------------------------------|-----------|---------|
| 2D Poisson, 657k unknowns, one more solve (LU)          | 0.12 s    | 1.15 s  |
| the same, building the solver (LU)                      | 6.5 s     | 0.01 s  |
| 3D Poisson, 752k unknowns, one more solve (`multigrid`) | 1.37 s    | 1.44 s  |
| the same, building the solver                           | 6.3 s     | 0.008 s |
| the same, peak memory                                   | 1.9 GB    | 0.14 GB |
| 3D Poisson on 4 ranks, one solve (`petsc`)              | 2.4 s     | 0.53 s  |
| fill the halos of 1024 fine patches, 2D                 | 0.08 ms   | 0.91 ms |
| fill the halos of 8 fine patches, 3D                    | 0.26 ms   | 0.10 ms |
| tag and regrid a moving charge, one step                | 12 ms     | 0.25 ms |
| deposit 10 million markers, 2D                          | 1.5 s     | 0.20 s  |

Patchwork is faster where one mesh is solved many times in 2D (the LU is
ahead from about the seventh solve) and where a level has many small
patches. AMReX is faster at building a solver, regridding, depositing
and gathering markers, and on a few large patches, and it needed 5 to 14
times less memory on the largest Poisson problems. Only the halo rows
were measured again in December: patchwork’s solvers have needed less
memory since (757 MB in the 3D case, see the [changelog](CHANGELOG.md)).
The runs stop at 4 ranks and leave out GPUs.

## Profiling

patchwork ships
[scope-profiler](https://github.com/max-models/scope-profiler) regions
around its expensive operations (halo exchanges, restriction, deposit
and migration, tagging and regridding, building and solving the Poisson
problems), named `patchwork.<operation>`. They are off by default, so an
application that profiles itself records only its own regions. Turn them
on with the `patchwork` tag:

``` python
import scope_profiler as sp

sp.setup(enable_tags=["patchwork"])  # or sp.session(enable_tags=["patchwork"])
```

or, without editing the code, `SCOPE_PROFILER_ENABLE_TAGS=patchwork`,
`scope-profiler run --enable-tag patchwork`, or `enable_tags` in the
TOML configuration. Switched off, a region costs less than 0.2 µs per
call.

The [Profiling](https://max-models.github.io/patchwork/profiling/)
section of the docs shows profiling runs of patchwork with these regions
on, across rank counts and over time; the cases are
`scope-profiler jobs` case files in `profiling/`.

## Install

With [uv](https://docs.astral.sh/uv/):

``` bash
make install    # uv sync --extra dev, plus the pre-commit hooks
uv run python examples/two_level_mesh.py
```

Install the release from PyPI, where the package is called
`patchwork-amr` (`patchwork` there is an unrelated project); the import
is `import patchwork`:

``` bash
uv add patchwork-amr
```

Or install the code and requirements from a clone with uv:

``` bash
uv sync --extra plot  # add --extra mpi for MPI-enabled runs
```

Run the code with:

``` bash
python examples/two_level_mesh.py
```

The `plot` extra installs Matplotlib and plasma-plots, `mpi` mpi4py for
runs under `mpiexec`, `gpu` CuPy for the CUDA kernels, `metal` MLX for
the Apple-silicon kernels, and `hdf5` h5py for
`AMRHierarchy.save`/`load`. The `test`, `docs` and `dev` extras install
the test runner, documentation tooling and linters. Pyccel and xarray
are core requirements; the CPU kernels compile on first use and cache
under `~/.cache/patchwork/kernels` (`PATCHWORK_KERNEL_CACHE`);
`PATCHWORK_OPENMP=0` builds them serial, and
`cunumpy.kernels.set_host_kernel_implementation("numpy")` runs the NumPy
versions without a compiler:

``` bash
uv sync --extra dev
```

## Development

Formatting and linting use [ruff](https://docs.astral.sh/ruff/), type
checking [pyright](https://microsoft.github.io/pyright/), run by
[pre-commit](https://pre-commit.com/) and in CI:

``` bash
make lint     # the pre-commit hooks on every file, and pyright
make test     # pytest with coverage
mpiexec -n 2 .venv/bin/python -m pytest --with-mpi src/patchwork/tests/fields src/patchwork/tests/kernels
```

Commit messages follow [Conventional
Commits](https://www.conventionalcommits.org/); see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Build docs

The documentation in `docs/` is an Astro + Starlight site: hand-written
pages, the notebooks in `tutorials/` executed and published as pages,
and the API reference generated from the docstrings with
[starlight-pydocs](https://ewels.github.io/starlight-pydocs/). It needs
Node 22 or newer.

``` bash
make docs-install     # npm packages and the Python docs extra
make docs-notebooks   # execute tutorials/**/*.ipynb and convert them to pages
make docs-dev         # live preview at http://localhost:4321/patchwork/
make docs-build       # the static site in docs/dist
```

## Build the README

`README.md` is rendered from `README.qmd` with
[Quarto](https://quarto.org/):

``` bash
make readme
```

## Releases

Before merging a release to `main`, update the version in
`pyproject.toml`, `src/patchwork/__init__.py` and `CITATION.cff`
(including its release date), and add the release notes to
`CHANGELOG.md`. The push to `main` creates a GitHub release with a
`vX.Y.Z` tag and publishes the package to PyPI with trusted publishing
(OIDC). The one-time PyPI and GitHub configuration is described in the
[publishing
guide](https://max-models.github.io/patchwork/development/publishing/).
