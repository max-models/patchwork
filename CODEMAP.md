# CODEMAP: patchwork

patchwork (PyPI name `patchwork-amr`, import name `patchwork`) is a block-structured
adaptive mesh library: nested rectangular patches in 1D, 2D or 3D, fields on them stored
as mpiarray arrays, regridding, halo exchange, and composite linear solves on the leaf
cells (nodal Poisson, cell-centred diffusion-reaction, curl-curl). It builds on mpiarray
(distributed patch arrays and transport), mpifield (per-block deposit and interpolation
weights), cunumpy (kernel dispatch and the Pyccel build cache), maybempi (MPI or a serial
stand-in), scope-profiler (profiling regions) and methodcard (method cards of the
numerics). picnic and fluidplasma (the fluid and MHD models, formerly wellbalanced) use it: fluidplasma builds
on its meshes and spaces.

## Layout

```
src/patchwork/
  __init__.py            re-exports the public names of mesh, spaces, solvers
  _profiling.py          PROFILE_TAGS = ("patchwork",), the opt-in profiling tag
  mesh/                  the hierarchy and what moves data between patches
    hierarchy.py         AMRHierarchy, Patch, IndexBox; fields, markers, deposit
    box_index.py         BoxIndex: which boxes of a set may overlap a box, in bins
    halos.py             HaloExchange, Restriction, coarse-to-fine interpolation
    schedules.py         flat_field (a field's patches in one flat array per rank), Placement, geometry (mesh_schedules rows)
    regrid.py            tagging, Berger-Rigoutsos cluster, quadtree, rank placement
    transfer.py          transfer: the fields of a regrid moved to the new hierarchy, conservative_from_below
    accumulate.py        Accumulation: summing a deposit's halo and duplicate nodes
    reflux.py            FluxRegister for conservative explicit steps (Berger-Colella)
    embedded.py          EmbeddedBody, from_simgeometry, implicit_body, membership_body, measure_boxes, box_surface_measures/quadrature
    grading.py           graded_nodes: base nodes of a non-uniform axis
    mapping.py           CoordinateMap, IdentityMap, AnnulusMap, ColellaMap and CoreDiscMap: F, DF, det, metric
    plotting.py          plot_patches (matplotlib)
  time.py                TimeStepper, AmrLevel: AMR time stepping with subcycling, time-interpolated
                         fill_patch, FluxRegister refluxing and a regrid hook
  spaces/                lowest-order de Rham complex on the leaf cells
    nodes.py             CompositeNodes (H1, Q1), hanging nodes, deposit, evaluation
    edges.py             CompositeEdges (H(curl), Whitney edges), gradient, mass
    faces.py             CompositeFaces (H(div), Raviart-Thomas), curl, divergence
    cells.py             CompositeCells (L2, Q0), cell_body, deposit/gather (Q0, cut_cells=)
    projections.py       interpolate (de Rham interpolants), project (L2 projection)
    cut_cells.py         CutCellGeometry: cut-cell volume fractions, face apertures, centroids, interface measures/quadrature, markers
    transfer.py          StaggeredTransfer: edge and face values to and from patch fields
    owned.py             owned entities, Fetch, RankSum, OwnedDeposit (distributed spaces)
    mass.py              per-cell mass and stiffness blocks, lumped or consistent
    boundaries.py        Dirichlet, Neumann, EmbeddedDirichlet, EmbeddedFloating, faces_of
  solvers/               operators on the spaces and their linear solves
    nodal_poisson.py     NodalPoisson, solve_nodal_poisson
    cell_operator.py     CellOperator: -div(a grad u) + c u = f on leaf cells
    cut_cell_operator.py CutCellOperator: conservative cut-cell diffusion, floating conductors, LU/GMRES/PETSc/AMG/distributed, small-cell redistribution
    curl_curl.py         CurlCurl on the edges (LU or hypre AMS via PETSc)
    backends.py          LinearSystem and backends: LU, PETSc, FFT, AMG, auto
    multigrid.py         CompositeMultigrid, MultigridBackend (geometric MG over patches)
    distributed.py       PetscSystem: rows split over ranks, Krylov + AMG
    poisson.py           solve_poisson: the older cell-centred 2D solve
  kernels/               compiled kernels, one folder each (see below)
    locate_points/  cell_keys/  owner_points/  owner_masks/  deposit_nodes/
    deposit_nodes_1d/  deposit_nodes_3d/
    scatter_blocks/  gather_blocks/  multigrid_vcycle/
    (the fused patch kernels scatter_patches_* and gather_patches_* live in mpifield)
  tests/unit/            pytest suite (plus _mpi_*_job.py scripts run under mpirun)
examples/                short scripts, each saves a PNG next to itself
tutorials/               01..23 Jupyter notebooks, published as the docs' examples
docs/                    Astro/Starlight site; hand pages in docs/src/content/docs/
benchmarks/              amrex/ (vs AMReX), time/ (time driver vs AMReX and the explicit loop),
                         quadtree/, scaling/ (fluidplasma MHD step)
profiling/               scope-profiler jobs cases of the Profiling section (docs)
verification/            Dafny proofs of the box helpers (`make verify`)
README.qmd               source of README.md (`make readme`)
```

## Main objects

Mesh (`src/patchwork/mesh/`):

- `AMRHierarchy` (`mesh/hierarchy.py`): the patch hierarchy. Constructor takes
  `base_shape`, `bounds`, `refinement_ratio`, `periodic`, `base_boxes` (L/T domains),
  `placement`, `max_cells_per_rank`, `base_ranks`, `comm`, `geometry`
  (`"cartesian"` or `"cylindrical"` r-z), `axis_nodes` (graded axes). Key methods:
  `add_patch`, `allocate_field` (centering `cell`, `node`, `x-face`, ..., `z-edge`),
  `exchange_halos`, `restrict`, `regrid` (returns a new hierarchy), `rebalance`,
  `integral`, `gather`, geometry helpers (`spacing`, `cell_volumes`, `face_areas`,
  `to_physical`, `to_logical`, `node_positions`), markers (`locate`, `owner`,
  `migrate`, `deposit`, `interpolate`, `accumulate_halos`, `wrap`).
- `Patch` (`mesh/hierarchy.py`): dataclass with `level`, `box`, `ranks`, `comm`;
  `field(name)` gives the patch's mpiarray array (only where `is_local`).
- `IndexBox`: type alias, half-open integer cell bounds per axis on the patch's level.
- `HaloExchange`, `Restriction` (`mesh/halos.py`): schedules built once per field from the
  rows of the C++ kernel `kernels/mesh_schedules` (`mesh/schedules.py`: `geometry`,
  `Placement`), executed as gathers and scatters on the field's flat array per rank
  (`flat_field`; the patch arrays live in it) with one Alltoallv (`mpiarray.IndexPlan`).
  Used by `exchange_halos` and `restrict`.
- `gradient_tags`, `function_tags`, `marker_tags`, `marker_counts`, `cluster`,
  `quadtree_boxes`, `curve_ranks`, `knapsack_ranks`, `box_costs` (`mesh/regrid.py`);
  `transfer` (`mesh/transfer.py`) moves the fields from the old to the new hierarchy.
- `Accumulation` (`mesh/accumulate.py`): behind `AMRHierarchy.accumulate_halos`. It
  starts every patch's halo exchange with `wait=False`, moves copies owned by this rank
  directly in the host flat field, and packs only the copies whose owner is another rank
  into one `mpiarray.migrate` on a cached symmetric neighbour graph (one-time peer build);
  serial/GPU paths keep the flat or per-move schedule.
- `FluxRegister` (`mesh/reflux.py`): `update`, `reflux`, `reset`.
- `graded_nodes` (`mesh/grading.py`), `plot_patches` (`mesh/plotting.py`).
- `EmbeddedBody`, `from_simgeometry`, `implicit_body`, `membership_body`, `embedded_body`,
  `measure_boxes` (`mesh/embedded.py`): embedded bodies (simgeometry shapes, signed level-set
  callbacks, membership callbacks) and Gauss/root-integrated box measures.

Time stepping (`src/patchwork/time.py`):

- `TimeStepper`: `advance(dt)`, `run(steps)`, `fill_patch(level, name, time=)`, `regrid(tags)`,
  `time`, `max_level`, `levels`, `level(n)`, `reflux_fields`; a callback `advance(level, dt)` per
  level (or a mapping/sequence of callbacks). `subcycle`, `ratio`, `reflux`, `interpolation`,
  `regrid` hook and `regrid_options` in the constructor. It adds hidden time-snapshot fields
  `__time_old__<field>` and `__time_between__<field>` to the hierarchy while it exists, removes
  them around a regrid, and leaves the hierarchy and `FluxRegister` untouched when unused.
- `AmrLevel`: view of one level in a callback: `patches`, `fields`, `time`, `dt`, `new_time`,
  `step_count`, `hierarchy`, `register`, `update(name, fluxes, dt, scale=)` and `fill_patch`.

Spaces (`src/patchwork/spaces/`), all built from a hierarchy, numbering unknowns on
the leaf cells (cells not covered by a finer patch):

- `CompositeNodes` (`spaces/nodes.py`): nodes on the finest lattice, `hanging`,
  `reduction` (the matrix `T` that fills hanging nodes), `volumes`, `node_ranks`,
  `deposit`, `evaluation`, `mass` (Cartesian or `metric="cylindrical"`),
  `from_patches`, `to_patches`, `from_level`, `to_level`, `face_nodes`; distributed:
  `owned`, `owned_index`, `fetch`, `node_sum`, `deposit_owned`.
- `CompositeEdges` (`spaces/edges.py`): `gradient`, `reduction`, `mass` (with
  `metric`), `evaluation`, `deposit`, `deposit_paths`, `gather`, `to_patches` /
  `from_patches` (`x-edge`... fields, means), `edge_ranks`, `owned`, `fetch`,
  `edge_sum`.
- `CompositeFaces` (`spaces/faces.py`): `divergence`, `curl` (3D), `cell_curl` (2D),
  `reduction`, `mass` (with `metric`), `evaluation`, `gather` (compiled), `deposit`,
  `to_patches` / `from_patches` (`x-face`... fields), `face_ranks`, `owned`,
  `fetch`, `face_sum`.
- `interpolate(space, f)`, `project(space, f, lumped=, metric=)`
  (`spaces/projections.py`): given fields onto any of the four spaces.
- `CompositeCells` (`spaces/cells.py`): leaf cells, volumes, `faces(axis)`,
  `boundary(axis)`, `face_metric`, `locate`, `evaluate`, `from_patches`,
  `to_patches`, `deposit` / `gather` (Q0 markers, with `cut_cells=` and MPI `comm`);
  `cell_body` makes a body out of leaf cells.
- `Dirichlet`, `Neumann`, `EmbeddedDirichlet`, `EmbeddedFloating`
  (`spaces/boundaries.py`).
- `CutCellGeometry` (`spaces/cut_cells.py`): per-leaf-cell fluid volume fractions and volumes,
  fluid centroids, face apertures/open areas/centroids, cut-face lists, body normals,
  body-interface area/centroid/vector area/quadrature samples, marker fluid/body
  membership, and `deposit` / `gather` (fluid-only Q0 marker field, optional MPI sum);
  Cartesian hierarchies only (mapped and cylindrical refused).

Solvers (`src/patchwork/solvers/`):

- `NodalPoisson` (`solvers/nodal_poisson.py`): `-div(K grad phi) (+ reaction) = f`
  on `CompositeNodes`. Options `faces`, `embedded`, `cut_cells`/`cut_boundary`,
  `backend`, `mass` (`lumped`/`consistent`), `coefficient` (scalar or tensor per
  leaf cell), `metric` (`cartesian`/`cylindrical`). Methods
  `solve(source | charge=...)`, `set_coefficient`, `set_reaction`, `set_conditions`,
  `solve_reduced`. `solve_nodal_poisson` is the one-call wrapper.
- `CellOperator` (`solvers/cell_operator.py`): `-div(a grad u) + c u = f` per leaf
  cell, real or complex `c`, `component="azimuthal"` for the r-z curl-curl,
  `coarse_fine` `conservative` (default) or `symmetric` (the only one, and the
  default, on a mapped hierarchy). Options `cut_cells=`/`cut_boundary=` (and the
  cut-cell backend options) delegate to `CutCellOperator`. Methods `solve`, `apply`,
  `set_diffusion`, `set_reaction`, `set_conditions`, `floating_values`,
  `face_gradients`, `gradient`, `curl`.
- `CutCellOperator` (`solvers/cut_cell_operator.py`): `-div(a grad u) + c u = f` on the
  fluid leaf cells of a Cartesian hierarchy with `CutCellGeometry`, Dirichlet/Neumann
  domain and embedded conditions (`EmbeddedFloating` adds one conductor unknown whose
  row is the net flux set to its `source`), second-order gradient-corrected cut/coarse-fine
  fluxes, conservative small-cell merging (`redistribution="merge"`, sliver conditioning),
  variable real/complex coefficients, 1D/2D/3D, `coarse_fine` conservative/symmetric;
  backends `lu`, `gmres`/`iterative`, `petsc`, `amg`/`multigrid` (PETSc GAMG),
  `auto`, `distributed` (row-split GMRES) with GMRES fallback; methods `solve`
  (`source`/`integrated`/`charge`), `apply`, `residual`, `boundary_flux`,
  `energy_balance`, `set_reaction`, `set_diffusion`, `set_conditions`, `group_values`,
  `group_to_cells`, `gradient`, `floating_values`; mapped/cylindrical hierarchies and
  disconnected fluid pieces in a cell are refused.
- `CurlCurl` (`solvers/curl_curl.py`): `curl(nu curl A) + beta A = J` on
  `CompositeEdges`; `solver` `lu`/`ams`/`auto`; `metric` `cartesian`/`cylindrical`
  (r–z rings); methods `load`, `solve`, `solve_owned` (rows on the owned edges), `flux`.
- `Backend` subclasses (`solvers/backends.py`): `LUBackend`, `PetscBackend`,
  `FFTBackend`, `AMGBackend` (`AMGSolver`), `AutoBackend`; each has
  `unsupported(system)` and `setup(system)` returning an object with `solve(rhs)`.
  `backend_of` maps a name to a backend. `MultigridBackend` / `CompositeMultigrid`
  live in `solvers/multigrid.py`, `DistributedMultigridBackend` /
  `DistributedMultigrid` (the same V-cycle, its rows split over the ranks) in
  `solvers/distributed_multigrid.py`.
- `PetscSystem` (`solvers/distributed.py`): row-distributed PETSc matrix and KSP.
- `solve_poisson` (`solvers/poisson.py`): cell-centred, 2D, uniform axes, one constant
  Dirichlet value; kept for the early examples and tutorials.

## How it fits together

Three layers, each importing only the ones below it: `mesh` -> `spaces` -> `solvers`
(`mesh/reflux.py` builds a `CompositeCells` lazily, the one upward import).

A typical particle-in-cell step (the full marker cycle is timed in
`benchmarks/quadtree/bench_quadtree.py`; `examples/regrid_moving_charge.py` shows the
regrid and solve parts):

1. Build `AMRHierarchy(base_shape, bounds, ...)`, add patches with `add_patch` or let
   `regrid` place them, and `allocate_field(name, centering=...)`. Each field is one
   mpiarray array per patch, on the patch's ranks, with a halo.
2. Markers: `locate` (kernel `locate_points`) finds each point's finest patch, `owner`
   and `migrate` move markers to the rank holding their block (`mpiarray.migrate`).
3. Deposit: `AMRHierarchy.deposit` spreads the linear charge in one fused
   `mpifield.kernels.scatter_patches_*` call over the flat blocks of all patches (with a
   patch map of the finest lattice; degrees 2 and 3 use `scatter_blocks`);
   `accumulate_halos` (`mesh/accumulate.py`) sums
   halos and duplicate node copies into the copy `CompositeNodes.from_patches`
   reads, moving local copies in the flat field and only remote copies over the
   sparse neighbour graph. Alternatively `CompositeNodes.deposit` deposits directly on the composite
   nodes (kernels `deposit_nodes_1d`, `deposit_nodes`, `deposit_nodes_3d`).
4. Solve: `NodalPoisson(hierarchy, faces=..., backend=...)` builds `CompositeNodes`,
   assembles the operator cell by cell (blocks from `spaces/mass.py`), eliminates
   hanging nodes with `T`, wraps it in a `LinearSystem` and calls `backend.setup` once.
   `solve` then reuses the factorization / preconditioner. With `backend="petsc"`
   every rank assembles only the rows of `node_ranks` it owns and `PetscSystem`
   solves them; the result is gathered to every rank.
5. Back to patches: `CompositeNodes.to_patches` or `solve(..., potential=name)` writes
   the node field; `exchange_halos` fills halos (same level, else interpolation from
   below via `HaloExchange`); `AMRHierarchy.interpolate` reads it at markers (kernel
   `gather_blocks`).
6. Regrid: tag (`gradient_tags`, `marker_tags`, ...), `regrid(tags, method=...)`
   returns a new hierarchy, built level by level with `cluster` or `quadtree_boxes`,
   ranks from `placement`/`curve_ranks`, fields moved by `transfer`. Migrate the
   markers again onto the new hierarchy.

Fluid-style explicit steps use cell fields, `exchange_halos`, and `FluxRegister.update`
/ `reflux` to keep `integral` conserved across coarse-fine faces with subcycling.

Multigrid (`solvers/multigrid.py`): `coarser_hierarchies` drops levels and then halves
the base level; prolongations come from `CompositeNodes.evaluation`, coarse operators
are Galerkin products; Chebyshev or Gauss-Seidel smoothing, LU on the coarsest level;
the V-cycle preconditions CG (GMRES with embedded bodies). The cycle itself can run as
the `multigrid_vcycle` kernel. `solvers/distributed_multigrid.py` splits the levels above
`GATHERED_UNKNOWNS` over the ranks (`Bisection` of the unknowns, `_Level` per level, ghosts by
persistent messages in `_Halo`, kernels `csr_relax` and `csr_apply`) and runs the levels
below on every rank (`VCycle`).

Kernels (`src/patchwork/kernels/`): each folder has `__init__.py` defining
`kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=...)`, plus
`<name>_pyccel.py`, `<name>_numpy.py` and `<name>_cuda.cu` (`deposit_nodes` and
`locate_points` also have a C file, `<name>_c.c`, used for C-contiguous arrays). cunumpy picks CUDA for CuPy
arrays, else the Pyccel build (compiled on first call, cached under
`PATCHWORK_KERNEL_CACHE`, default `~/.cache/patchwork/kernels`), else NumPy. Callers
import the kernel lazily inside the method: `AMRHierarchy.locate`, `.deposit`,
`.interpolate`, `CompositeNodes.deposit` (`_deposit_kernel` in `spaces/nodes.py`),
`CompositeMultigrid.cycle`.

MPI: every rank builds the same hierarchy with the same calls in the same order. A
patch lives on `Patch.ranks` with its own communicator (`_communicator`, a split of the
hierarchy's `comm`); off those ranks it holds no data. Halo exchange, restriction,
accumulation and migration are each one Alltoallv over the hierarchy's communicator.
Without MPI, maybempi supplies a serial communicator and the same code runs.

## Where to look for ...

- Add a field centering or change field allocation -> `CENTERINGS`, `staggering`,
  `AMRHierarchy.allocate_field` in `mesh/hierarchy.py`.
- Halo filling, coarse-fine interpolation (bilinear, quadratic, conservative) ->
  the halos: `HaloExchange` in `mesh/halos.py`; the new patches of a regrid: `transfer` and
  `conservative_from_below` in `mesh/transfer.py`.
- Averaging fine onto coarse -> `Restriction` in `mesh/halos.py`, `AMRHierarchy.restrict`.
- Refinement criteria -> `gradient_tags`, `function_tags`, `marker_tags` in `mesh/regrid.py`.
- Patch placement (clustering, quadtree, nesting, forbidden cells) -> `cluster`,
  `quadtree_boxes`, `new_boxes`, `AMRHierarchy.regrid`.
- Load balance across ranks -> `curve_ranks`, `knapsack_ranks`, `box_costs` in
  `mesh/regrid.py`; `AMRHierarchy._new_patch`, `rebalance`.
- Particle location, migration -> `AMRHierarchy.locate`, `owner`, `owner_mask`,
  `migrate`; kernels `kernels/locate_points/`, `owner_points/`, `owner_masks/`. Marker
  sort keys -> `AMRHierarchy.cell_key`, kernel `kernels/cell_keys/`.
- Charge deposit / field gather on patches -> `AMRHierarchy.deposit`, `interpolate`,
  `node_grid`; kernels `scatter_patches_*` (mpifield, linear), `scatter_blocks`,
  `gather_blocks`; `mesh/accumulate.py`.
- Composite-node deposit, hanging nodes, node numbering -> `CompositeNodes` in
  `spaces/nodes.py`.
- Mass or stiffness matrices (lumped vs consistent) -> `spaces/mass.py`.
- Boundary conditions and embedded electrodes -> `spaces/boundaries.py`
  (`_surface_crossing` for where a body cuts an edge), assembly in `NodalPoisson` /
  `CellOperator`.
- The nodal Poisson operator, coefficients, r-z metric -> `solvers/nodal_poisson.py`.
- Cell-centred diffusion, coarse-fine face treatment, floating bodies ->
  `solvers/cell_operator.py`.
- Magnetoquasistatic / Maxwell curl-curl -> `solvers/curl_curl.py`, with
  `spaces/edges.py` and `spaces/faces.py`.
- Add a linear-solver backend -> subclass `Backend` in `solvers/backends.py`, register
  it in `BACKENDS`.
- Multigrid tuning (smoother, coarsest size) -> constants at the top of
  `solvers/multigrid.py`.
- PETSc options and fallback -> `solvers/distributed.py` (`FALLBACK`, prefix `patchwork_`).
- Conservation with subcycling -> `mesh/reflux.py`; the level loop, subcycling and
  time-interpolated halos -> `time.py` (`TimeStepper`, `AmrLevel`).
- Refining or coarsening a box, and what is proven about it -> `_refine_box`,
  `_coarsen_box` in `mesh/hierarchy.py`; `verification/index_box.dfy` and
  `tests/unit/test_index_box_properties.py`.
- Graded (non-uniform) axes -> `mesh/grading.py`, `AMRHierarchy(axis_nodes=...)`,
  `to_physical` / `to_logical`.
- Profiling regions -> `_profiling.py`; regions are named `patchwork.<operation>`.

## Tests, examples and docs

- `src/patchwork/tests/unit/`: one `test_<topic>.py` per area (`test_mesh`, `test_halos`,
  `test_regrid`, `test_nodal`, `test_cells`, `test_edges`, `test_faces`,
  `test_curl_curl`, `test_multigrid`, `test_backends`, `test_kernels`, `test_device`,
  `test_3d`, `test_cylindrical`, ...). `test_mpi.py`, `test_distributed.py`,
  `test_distributed_multigrid.py` and
  `test_curl_curl.py` launch `_mpi_*_job.py` under `mpirun` and skip without mpirun and
  mpi4py. `test_method_cards.py` runs methodcard's `method_suite("patchwork")`, which
  checks every `@method` card (convergence problems are defined next to the code, e.g.
  `_nodal_problem` in `solvers/nodal_poisson.py`); pytest marker `convergence`.
- CI (`.github/workflows/`): `test_pytest.yml` (Python 3.10-3.13 plus a PETSc/MPI job
  from conda-forge), `static_analysis.yml`, `docs.yml`, `pyodide.yml` (wheel and live
  demo in the browser with the NumPy kernels), `release.yml`.
- `examples/*.py`: standalone scripts, each writes the PNG of the same name.
- `tutorials/01_...23_*.ipynb`: executed and converted by starlight-notebooks into the
  docs' examples section (`make docs-notebooks`). `test_time.py` runs the time driver
  under MPI too (`test_mpi.py`).
- `docs/src/content/docs/`: quickstart, installation, live demo
  (`docs/src/components/charges_demo.py`, runs in Pyodide), MPI communication guide
  (`HaloExplorer.astro`, figures from `docs/mpi_figures.py`), numerics; the API
  reference is generated from docstrings.
- `benchmarks/`: comparisons with AMReX (C++ drivers in `benchmarks/amrex/cpp/`), the time
  driver (`benchmarks/time/compare_amrex.py` and `bench_overhead.py`, with the AMReX
  `AmrLevel` driver `benchmarks/time/bench_time.cpp`), quadtree vs clustered patches, and
  fluidplasma's MHD step; the last numbers are in
  `benchmarks/amrex/RESULTS.md` and `benchmarks/quadtree/RESULTS.md`. `--profile-out`
  profiles a driver (`benchmarks/amrex/profiled.py`).
- `profiling/`: the `scope-profiler jobs` case files of the Profiling section of the docs
  (`profiling.yaml`, `make profiling`): the quadtree PIC cycle, B2, B4 and B6, strong and weak.

## Conventions and gotchas

- Boxes are half-open integer cell ranges on the patch's own level,
  `((i0, i1), (j0, j1))`; a child box is in its level's indices (parent index times the
  ratio). Refinement ratio is 2 by default.
- Point arguments are positional per axis: `locate(x)`, `locate(x, y)`,
  `locate(x, y, z)`; `deposit(x, y, charge, name=...)`. Composite arrays are
  `(n, ndim)`.
- Composite spaces address nodes on the finest lattice of the whole domain; a periodic
  axis wraps, so its last node is its first.
- `AMRHierarchy.regrid` returns a new hierarchy; the old one stays valid. Markers must
  be migrated again onto the new one. A `TimeStepper` keeps the new one in
  `stepper.hierarchy`; use that attribute in hook closures after a regrid.
- Collective calls (`add_patch`, `exchange_halos`, `regrid`, solver construction) must
  be made by every rank in the same order. Halo schedules are cached per field until a
  patch is added.
- Composite solves return the full solution on every rank, also with PETSc.
- `geometry="cylindrical"`: axis 0 is r (>= 0, not periodic), 2D only; cells are rings
  and fields are totals over the ring.
- Face names are `"x_lower"`, `"x_upper"`, `"y_lower"`, ...; an unlisted face of
  `NodalPoisson` is grounded Dirichlet; `"inner"` is the domain edge inside the
  bounding box of an L/T domain.
- Kernels need the `pyccel` extra to compile; the first call compiles and caches. The
  `*_pyccel.py` files use Pyccel's array annotations and are excluded from pyright.
- Profiling regions are off unless the application enables tag `"patchwork"` in
  scope-profiler.
- Distribution name is `patchwork-amr` (the PyPI name `patchwork` is another project).
- README.md is generated from README.qmd; edit the .qmd.
- Docstrings use Google style (ruff `D` rules); ssort orders module statements.
