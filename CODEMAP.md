# CODEMAP: patchwork

patchwork (PyPI name `patchwork-amr`, import name `patchwork`) is a block-structured
adaptive mesh library: nested rectangular patches in 1D, 2D or 3D, fields on them stored
as mpiarray arrays, regridding, halo exchange, and composite linear solves on the leaf
cells (nodal Poisson, cell-centred diffusion-reaction, curl-curl). It builds on mpiarray
(distributed patch arrays and transport), its `fields` subpackage (per-block deposit and interpolation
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
    schedules.py         HierarchyStorage, flat_field (a field's patches in one flat array per rank), Placement, geometry (mesh_schedules rows)
    node_fields.py       NodeCopies (the owner of a node that patches share), node_volumes, NodeGradient: for Field on patches
    output.py            save and load (one HDF5 file, restart on any number of ranks), to_xarray
    regrid.py            tagging, Berger-Rigoutsos cluster, quadtree, rank placement
    transfer.py          transfer: the fields of a regrid moved to the new hierarchy, conservative_from_below
    accumulate.py        Accumulation: summing a deposit's halo and duplicate nodes
    reflux.py            FluxRegister for conservative explicit steps (Berger-Colella)
    embedded.py          EmbeddedBody, from_simgeometry, implicit_body, membership_body, measure_boxes, box_surface_measures/quadrature
    grading.py           graded_nodes: base nodes of a non-uniform axis
    line.py              Line: a 1D mesh of sorted nodes; graded_toward, from_tags
    plotting.py          plot_patches (matplotlib)
  maps/                  coordinate maps and their compiled tables (imports nothing from mesh or solvers)
    mapping.py           CoordinateMap (bounds, periodic, kinks, singular_corners; derived DF and inverse; parameters), register_map,
                         Extruded, Torus, Shaped (compose 2D maps by the chain rule), IdentityMap, AnnulusMap, ColellaMap,
                         CoreDiscMap, TokamakMap and SquareRingMap: F, DF, det, metric
    polar_map.py         PolarDiscMap, PolarSplineMap (the shaped disc) and polar_disc: the polar splines' map
    miller_map.py        MillerMap: a Miller D-shaped ring from one formula, and its torus
    flux_surface_map.py  FluxSurfaceMap and FluxSurfaceTorus: nested flux surfaces from a table or a polarfeec equilibrium
    table.py             TableMap: one bicubic polynomial of F per cell from physical alone, with NumPy, C++ and CUDA
                         kernels and a Newton inverse from a lookup grid
    fast_inverse.py      FastInverse: what a hierarchy inverts a map with, its table corrected by the map after table_after points
    table.hpp            the shared host/device table evaluation, DF^-1, geometry and Newton inverse header
    formulas.hpp         the shared host/device formulas of the built-in 2D maps (F alone), of `kernels/map_points`
    torus.hpp            the shared host/device torus conversion of `kernels/torus_points`
    core_disc.hpp        the shared host/device core-disc point and Jacobian header of `kernels/core_disc_map`
    spline.hpp           the shared host/device cubic tensor-product B-spline header of `kernels/spline_map_eval`
  time.py                TimeStepper, AmrLevel: AMR time stepping with subcycling, time-interpolated
                         fill_patch, FluxRegister refluxing and a regrid hook
  spaces/                lowest-order de Rham complex on the leaf cells
    nodes.py             CompositeNodes (H1, Q1), hanging nodes, deposit, evaluation
    edges.py             CompositeEdges (H(curl), Whitney edges), gradient, mass
    faces.py             CompositeFaces (H(div), Raviart-Thomas), curl, divergence
    cells.py             CompositeCells (L2, Q0), cell_body, deposit/gather (Q0, cut_cells=)
    polar.py             PolarSplines: splines on a disc-like domain with an axis, deposit and gather
    field_lines.py       FieldLines: poloidal planes of a torus joined along B, derivative, deposit and gather
    polar_integrals.py   PolarIntegrals: mass matrices and loads of the polar splines
    projections.py       interpolate (de Rham interpolants), project (L2 projection)
    cut_cells.py         CutCellGeometry: cut-cell volume fractions, face apertures, centroids, interface measures/quadrature, markers
    transfer.py          StaggeredTransfer: edge and face values to and from patch fields
    leaf_lattice.py      LeafLattice: leaf cells, nodes, hanging nodes and interpolation at any lattice points, from the patch boxes
    distributed_nodes.py DistributedNodes: the nodes and leaf cells of a rank's patches and halos, deposit and transfers on them
    owned.py             owned entities, Fetch, RankSum, OwnedDeposit (distributed spaces)
    mass.py              per-cell mass and stiffness blocks, lumped or consistent
    boundaries.py        Dirichlet, Neumann, EmbeddedDirichlet, EmbeddedFloating, faces_of
    ghosts.py            ghost_extension: values behind a body's surface (mapped or centered); CutEdges: its penalty
  solvers/               operators on the spaces and their linear solves
    nodal_poisson.py     NodalPoisson, solve_nodal_poisson
    joined_poisson.py    JoinedPoisson: several hierarchies joined at shared nodes
    cell_operator.py     CellOperator: -div(a grad u) + c u = f on leaf cells;
                         CellMultigrid, CellMultigridBackend, CellAutoBackend (backend="auto");
                         cut_cells=/cut_boundary= delegate to CutCellOperator
    cut_cell_operator.py CutCellOperator: conservative cut-cell diffusion, floating conductors, LU/GMRES/PETSc/AMG/distributed, small-cell redistribution
    curl_curl.py         CurlCurl on the edges (LU or hypre AMS via PETSc)
    backends.py          LinearSystem and backends: LU, PETSc, FFT, AMG, auto
    reuse.py             hierarchy layout signatures, cache invalidation, coefficient shapes
    multigrid.py         CompositeMultigrid, MultigridBackend (geometric MG over patches)
    stencil_multigrid.py StencilMultigrid: the nodal multigrid without matrices (plain Cartesian cases)
    warm_start.py        SolutionHistory: a starting guess from the last solutions (warm_start= of the multigrids)
    device_cycle.py      DeviceCycle: the Chebyshev V-cycle on the GPU, a list of bound launches
    device_krylov.py     gmres_cycle: GMRES on the device with one read per iteration (CellMultigrid)
    distributed.py       PetscSystem: rows split over ranks, Krylov + AMG
    poisson.py           solve_poisson: the older cell-centred 2D solve
  fields/                Field on any mesh, and the uniform grid: field.py, mesh.py, uniform.py, weighting.py, edges.py,
                         splines.py, bsplines.py, faces.py, line.py, evaluate.py, prescribed.py,
                         _types.py, _method_checks.py
  kernels/               compiled kernels of the fields and of the AMR spaces, one folder each
    locate_points/  cell_keys/  owner_points/  owner_masks/  deposit_nodes/
    deposit_nodes_1d/  deposit_nodes_3d/  scatter_blocks/  gather_blocks/  multigrid_vcycle/  csr_cg_step/
    csr_apply/  csr_relax/  csr_smooth/  cg_update/  (the multigrid split over the ranks)
    stencil_nodes/  stencil_apply/  stencil_cycle/  stencil_cg/  (the nodal multigrid without matrices; shared code
                         in stencil_levels.hpp, stencil_levels.cuh and _stencil_numpy.py, which documents the arrays)
    gather_linear_*  scatter_linear_*  gather_quadratic_* ...  scatter_patches_*  gather_patches_*
                         (catalog.py lists the field kernels)
  tests/unit/            pytest suite (plus _mpi_*_job.py scripts run under mpirun)
examples/                short scripts, each saves a PNG next to itself
tutorials/               Jupyter notebooks, published as the docs' examples; one folder per topic: first_steps,
                         meshes, solvers, cut_cells, spaces, markers, applied_fields, kernels
  showcase/              animated examples (plasma, beams, fluids, waves, patterns) of the docs' home and Showcase pages
docs/                    Astro/Starlight site; hand pages in docs/src/content/docs/
benchmarks/              amrex/ (vs AMReX), time/ (time driver vs AMReX and the explicit loop),
                         quadtree/, scaling/ (smoke test and tables of the cluster runs, split multigrid)
profiling/               scope-profiler jobs cases of the Profiling section (docs); clusters/ has the SLURM presets
verification/            Dafny proofs of the box helpers (`make verify`)
README.qmd               source of README.md (`make readme`)
```

## Main objects

Mesh (`src/patchwork/mesh/`):

- `AMRHierarchy` (`mesh/hierarchy.py`): the patch hierarchy. Constructor takes
  `base_shape`, `bounds`, `refinement_ratio`, `periodic`, `base_boxes` (L/T domains),
  `placement`, `max_cells_per_rank`, `base_ranks`, `comm`, `geometry`
  (`"cartesian"` or `"cylindrical"` r-z), `axis_nodes` (graded axes). Key methods:
  `add_patch`, `allocate_field` (centering `cell`, `node`, `x-face`, ..., `z-edge`;
  `num_components` for a trailing component axis), `storage` (the `HierarchyStorage` of a field), `field` (a node field as a `Field`),
  `exchange_halos`, `restrict`, `regrid` (returns a new hierarchy), `rebalance`,
  `integral`, `gather`, geometry helpers (`spacing`, `cell_volumes`, `face_areas`,
  `to_physical`, `to_logical`, `node_positions`), markers (`locate`, `owner`,
  `migrate`, `deposit`, `interpolate`, `accumulate_halos`, `wrap`; physical positions, or
  logical ones of a mapped hierarchy with `logical=True`).
- The refinement ratio (`mesh/ratios.py`: `normalized_ratio`): an integer, a tuple per axis or
  either per level. Code asks for `level_ratio(level)` (to the level below) and
  `level_scale(level, below)`, both per axis; `uniform_ratio(what)` gives the one integer or
  refuses (`LeafLattice`, `solve_poisson` and the compiled 2D fast paths need it).
  The spans of leaf cells are one number per cell, or one per axis where not `isotropic`:
  `span_along(span, axis)` and `span_rows(span)` of `spaces/leaves.py` read both.
- `Patch` (`mesh/hierarchy.py`): dataclass with `level`, `box`, `ranks`, `comm`;
  `field(name)` gives the patch's mpiarray array (only where `is_local`).
- `IndexBox`: type alias, half-open integer cell bounds per axis on the patch's level.
- `HierarchyStorage` (`mesh/schedules.py`): a field's values on a rank, one flat array over its
  patches, components last; `like` makes an unregistered one on the same points. The operations
  of `AMRHierarchy` take one instead of a name (`FieldLike`). Schedules and marker tables are
  shared by all fields of one geometry and count points; `component_rows` turns them into the
  indices of values.
- `HaloExchange`, `Restriction` (`mesh/halos.py`): schedules built once per field from the
  rows of the C++ kernel `kernels/mesh_schedules` (`mesh/schedules.py`: `geometry`,
  `Placement`), executed as gathers and scatters on the field's flat array per rank
  (`flat_field`; the patch arrays live in it) with one sparse exchange: `_FastIndexPlan` on
  whole-domain non-periodic hierarchies (`fast_capable`), else `mpiarray.IndexPlan`.
  Used by `exchange_halos` and `restrict`. On one rank the host applies plans made once per mesh
  (`kernels/fast_restrict_plan`, `kernels/fast_halo_plan`). On the device, one rank and float64, `_DeviceRows` runs
  each as one bound launch of the kernel `kernels/flat_rows` (C++, NumPy, CUDA).
- `gradient_tags`, `function_tags`, `marker_tags`, `marker_counts`, `cluster`,
  `quadtree_boxes`, `curve_ranks`, `knapsack_ranks`, `box_costs` (`mesh/regrid.py`);
  `transfer` (`mesh/transfer.py`) moves the fields from the old to the new hierarchy.
- `Accumulation` (`mesh/accumulate.py`): behind `AMRHierarchy.accumulate_halos`. The moves
  of all patches are index arrays into the flat field, found at once with `Placement`. It
  starts every patch's halo exchange with `wait=False`, moves copies owned by this rank
  directly in the host flat field, and packs only the copies whose owner is another rank
  into one `mpiarray.migrate` on a cached symmetric neighbour graph (one-time peer build);
  one rank adds in the flat field, the GPU with an `mpiarray.IndexPlan`.
- `FluxRegister` (`mesh/reflux.py`): `update`, `reflux`, `reset`.
- `graded_nodes` (`mesh/grading.py`), `plot_patches` (`mesh/plotting.py`).
- `CoordinateMap.show`, `AMRHierarchy.show` (`_show.py`): the domain or the cells in physical space, drawn by plasma-plots.
- `Line` (`mesh/line.py`): `graded_toward`, `from_tags`.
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
- `PolarSplines` (`spaces/polar.py`), not on a hierarchy: `num_dofs`, `extraction(form)`, `gradient`,
  `curl`, `divergence`; `extend`/`restrict` to and from the tensor grid; markers with `deposit`,
  `evaluate`, `gather`, `gather_gradient`; `evaluation`, `edge_evaluation` (matrices at logical points).
  `PolarIntegrals` (`spaces/polar_integrals.py`): `mass(form)`, `volumes`, `load(f)` and their factors;
  `net_charge(f)`, the integral of a function that may jump, with a bound of its error.
- `FieldLines` (`spaces/field_lines.py`), on a `FluxSurfaceMap` with a straight field line angle, not on a hierarchy:
  values `(planes, surfaces, angles)`; `derivative` (b . grad half-way between planes), `derivative_transpose`; markers in
  $(s, \theta, \varphi)$ with `deposit`, `gather`, `gather_gradient`; `pitch`, `shear`, `volumes`.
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
  `backend`, `mass` (`lumped`/`consistent`/`centered`, the last for strongly
  anisotropic tensors), `coefficient` (scalar or tensor per leaf cell), `metric` (`cartesian`/`cylindrical`). Methods
  `solve(source | charge=...)`, `set_coefficient`, `set_reaction`, `set_conditions`,
  `solve_reduced`. `solve_nodal_poisson` is the one-call wrapper.
- `CellOperator` (`solvers/cell_operator.py`): `-div(a grad u) + c u = f` per leaf
  cell, real or complex `c`, `component="azimuthal"` for the r-z curl-curl,
  `coarse_fine` `conservative` (default) or `symmetric` (the only one, and the
  default, on a mapped hierarchy). Options `cut_cells=`/`cut_boundary=` (and the
  cut-cell backend options) delegate to `CutCellOperator`; `backend` is `auto`
  (default; the compiled multigrid where it fits, else LU up to `AUTO_LU_UNKNOWNS`, in 3D
  `AUTO_LU_UNKNOWNS_3D`, else multigrid), `lu`, `multigrid`
  (`CellMultigrid`), `amg` or `petsc`. On several ranks rank 0 runs the compiled multigrid
  (`CompiledCellSolver`) for all where its mesh fits, else every rank its LU. A CuPy source is solved on the device by the
  multigrid; next to the compiled solver a general operator is made for it, and `auto` leaves its LU for the multigrid above
  `AUTO_LU_UNKNOWNS_ON_DEVICE`. Methods `solve`, `apply`, `set_diffusion`,
  `set_reaction`, `set_conditions`, `floating_values`, `face_gradients`,
  `gradient`, `curl`, `close`, `rebuild`; reuse counters `solver_setups`,
  `solver_updates`, `condition_updates`. The layout signature and invalidation
  helpers are in `solvers/reuse.py`.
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
- `JoinedPoisson` (`solvers/joined_poisson.py`): one 2D problem on several hierarchies, each a `NodalPoisson`
  that only assembles; `joins` are pairs of `(block, face or faces)`; a sparse LU of the joint matrix; `solve`,
  `set_coefficient`, `flux`; all blocks Cartesian or mapped, or all cylindrical `(r, z)`.
- `FluxSurfacePoisson` (`solvers/flux_surface_poisson.py`; `saturation` takes the Padé polarization, `averaged=False` leaves the average out): `-div(eps grad phi) + kappa (phi - <phi>) = rho` on one level whose
  second axis runs along the flux surfaces (the gyrokinetic field equation of a plane); a `NodalPoisson` with the averages
  as extra unknowns of its LU; `toroidal` rings; `solve(source | charge=)`, `surface_average`, `response`.
- `PolarPoisson` (`solvers/polar_poisson.py`): `-div(eps grad phi) = rho` on `PolarSplines`, a sparse LU per
  mode of the third axis; `wall` a `Dirichlet` or `Neumann()` (a neutral source only); `solve(source | charge=)`.
- `CurlCurl` (`solvers/curl_curl.py`): `curl(nu curl A) + beta A = J` on
  `CompositeEdges`; `solver` `lu`/`ams`/`auto`; `metric` `cartesian`/`cylindrical`
  (r–z rings); methods `load`, `solve`, `solve_owned` (rows on the owned edges), `flux`.
- `Backend` subclasses (`solvers/backends.py`): `LUBackend`, `PetscBackend`,
  `FFTBackend`, `AMGBackend` (`AMGSolver`), `AutoBackend` (resolves by size and
  rank count, `resolve`/`reason` saying which path and why); each has
  `unsupported(system)` and `setup(system)` returning an object with `solve(rhs)`.
  `backend_of` maps a name to a backend. `MultigridBackend` / `CompositeMultigrid`
  live in `solvers/multigrid.py`, `DistributedMultigridBackend` /
  `DistributedMultigrid` (the same V-cycle, its rows split over the ranks;
  Chebyshev in single precision with FMG by default, `gauss-seidel` and `zero`
  optional) in `solvers/distributed_multigrid.py`.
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
   `patchwork.kernels.scatter_patches_*` call over the flat blocks of all patches (with a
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
the `multigrid_vcycle` kernel (Gauss-Seidel, single-precision matrices, and vectors for CG on the host: `VCycle._scaled_cycle`), with the CG steps in `csr_cg_step`, or on the GPU as `DeviceCycle` (Chebyshev; kernels
`csr_chebyshev` and `csr_combine`). `solvers/distributed_multigrid.py` splits the levels above
`GATHERED_UNKNOWNS` over the ranks (`Bisection` of the unknowns, each rank's box of every level
from `LeafLattice` without any `CompositeNodes`, `_Level` per level, ghosts by
persistent messages in `_Halo`; kernels on each rank's threads: `csr_smooth`, single-precision Chebyshev, by
default or `csr_relax` for Gauss--Seidel, `csr_apply` for products and transfers, `cg_update`) and runs the levels below on every rank
(`VCycle`).

`NodalPoisson(backend="multigrid")` takes `StencilMultigrid` (`solvers/stencil_multigrid.py`) instead where `why_assembled`
returns `None`: lumped, Cartesian, 2D or 3D, ratio 2, one coefficient, a reaction that is not negative, no bodies, Chebyshev
smoothing, and a compiler (`matrix_free=True` forces the NumPy kernels). Its vectors hold every node of every patch, its operators are stencils on the patches plus lists of the other nodes
(`StencilLevels`), and `stiffness`, `matrix` and `system` of the solver are assembled when first read (`NodalPoisson.__getattr__`).
`MultigridBackend(matrix_free=False)` always assembles.

Kernels (`src/patchwork/kernels/`): each folder has `__init__.py` defining
`kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=...)`, plus
`<name>_cpp.cpp`, `<name>_pyccel.py`, `<name>_numpy.py` and `<name>_cuda.cu`. cunumpy picks CUDA for CuPy
arrays, else the C++ build, or the Pyccel one (compiled on first call, cached under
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
  sort keys -> `AMRHierarchy.cell_key`, kernel `kernels/cell_keys/`. The three share
  `kernels/fine_lattice.hpp` (C++) and `fine_lattice.cuh` (CUDA).
- Charge deposit / field gather on patches -> `AMRHierarchy.deposit`, `interpolate`,
  `node_grid`; kernels `scatter_patches_*` (patchwork, linear), `scatter_blocks`,
  `gather_blocks`; `mesh/accumulate.py`.
- One marker inside a kernel of your own (also of another package) -> `kernels/patch_markers.hpp`
  and `.cuh` (`MeshView`, `locate`, `gather`, `scatter`), arguments from
  `AMRHierarchy.kernel_arguments`. The C++ `scatter_patches_*` and `gather_patches_*` run them.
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

### Fields layout

```
src/patchwork/fields/
  __init__.py            public API: Field, UniformMesh, Weighting, LINEAR/QUADRATIC/CUBIC, EdgeWeighting,
                         WHITNEY/QUADRATIC_EDGES/CUBIC_EDGES, Splines, splines, SPLINES,
                         CLAMPED_SPLINES, BlockGrid, Bounds, bsplines, prescribed fields
  field.py               Field: values on the nodes of a mesh; the algebra, marker checks, reductions, smoothing, I/O
  mesh.py                Mesh, FieldStorage: the interfaces Field needs from a mesh and from the storage of its values
  uniform.py             UniformMesh (an mpiarray Grid that does not change, with block_grid and layouts) and
                         UniformStorage (the DistributedArray: elementwise, gather, scatter, halos, gradient)
  weighting.py           Weighting (node deposit + gather), LINEAR, QUADRATIC, CUBIC; the kernel convention
  edges.py               EdgeWeighting (edge gather + path deposit), WHITNEY, QUADRATIC_EDGES, CUBIC_EDGES
  splines.py             Splines (nodes/edges/faces/cells of one degree), splines(), SPLINES, CLAMPED_SPLINES
  bsplines.py            clamped 1D B-splines: knots, evaluation, quadrature, mass matrices, incidence
  evaluate.py            Field -> xarray.DataArray (evaluate_field) and the plot (plot_field)
  line.py                LineGrid: sorted nodes with any spacing and the cell table of the *_line_1d kernels
  faces.py               FaceField: B on the faces of a uniform or graded grid from a vector potential
  prescribed.py          axial_potential, electric_field_from_potential (fixed E for test particles)
  _types.py              BlockGrid, Bounds, typing aliases
  _method_checks.py      SymPy rules and convergence problems of the method cards (for the tests)
  _profiling.py          PROFILE_TAGS = ("patchwork",), the opt-in scope-profiler tag
  kernels/
    __init__.py          KERNEL_PACKAGE = cunumpy.kernels.KernelPackage("patchwork")
    catalog.py           KERNEL_NAMES, KERNELS (KernelCatalog), METAL_KERNEL_NAMES, metal_kernel()
    <name>/              one folder per kernel: __init__.py, <name>_cpp.cpp, <name>_pyccel.py,
                         <name>_numpy.py, <name>_cuda.cu, and for some <name>_metal.py
    linear_cell*.{py,cuh}, quadratic_cell.{py,cuh}, spline_cell*.{py,cuh},
    spline_edges*.{py,cuh}, whitney_cell*.{py,cuh}, line_cell*.{py,cuh}, spline_forms.py
                         shared per-axis cell/weight arithmetic: *_pyccel.py inlined into the
                         Pyccel kernels, *.cuh included by the CUDA ones, *.py used by the NumPy ones
    linear_cell.hpp      C++: the linear cell of an axis without a branch, for vectorised loops (picnic's pushes)
    whitney_cell.hpp     C++: the functions of whitney_cell.cuh, also for grid_paths.hpp and other packages
    grid_cells.hpp       C++: cells and weights of an axis (Linear, Spline<DEGREE>, LineAxis)
    grid_markers.hpp     C++: threaded gather and scatter of nodes, forms and edges in 1D to 3D
    grid_paths.hpp       C++: the path deposits (Whitney and spline edges)
    deposit_nodes.hpp, block_rows.hpp, csr_rows.hpp, threads.hpp, multiply_add.hpp
                         C++: the deposit on composite nodes, stencils on blocks, sparse rows
    patch_bins.hpp       C++: the 2D patches of a level over a rectangle (`transfer_cells_2d`)
    _metal_grid.py       Metal (MLX) helpers: float32 cell header, scatter with float atomics
  tests/unit/            Field, weightings, edges, splines, clamped, density, evaluate, method cards
  tests/kernels/         catalog/Pyccel builds, C++ against NumPy, CUDA emulated on the CPU, Metal, threaded and C scatters
  tests/parallel/        test_field_mpi.py: results independent of the number of ranks
examples/                mpi/deposit_on_ranks.py
tutorials/               notebooks on fields: markers/ (deposits, gathers, filters), applied_fields/, kernels/ (and MPI),
                         spaces/ (edges, faces), first_steps/getting_started
docs/                    Astro/Starlight site; hero.py; live demo
scripts/check_pypi_dependencies.py   CI check that main pulls max-models deps from PyPI
```

Kernel folders (46 in the catalog, plus 2 host-only): `gather_/scatter_` x `linear_`,
`quadratic_`, `spline_` x `1d/2d/3d`; `gather_edges_{1,2,3}d`, `deposit_paths_{1,2,3}d`
(Whitney); `gather_edges_spline_*`, `deposit_paths_spline_*` (degree 1-3 edges);
`gather_forms_spline_*`, `scatter_forms_spline_*` (faces and cells); `scatter_patches_1d/2d/3d`
(linear deposit into the flat node arrays of many patches from a finest-lattice patch map, also for
markers on the GPU; `patch_cell.cuh` has the shared CUDA code;
C++, Pyccel, NumPy, CUDA) and `gather_patches_1d/2d/3d` (its transpose, reading the same
arrays); `*_line_1d` (node and
edge kernels on a line of sorted nodes, their last arguments a `LineGrid.geometry`); and the host-only
`scatter_rows_2d` (C, Pyccel, NumPy) and `scatter_rows_3d` (C++, NumPy), not in the catalog. Nor is
`push_polar_covectors` (C++, NumPy, CUDA), which turns the logical field at the markers of `PolarSplines`
into the physical one, and are `scatter_field_lines`, `gather_field_lines` and `gather_line_gradient`
(C++, NumPy, CUDA; the markers of `FieldLines`, with the shared `field_line_cell` and, per point, `field_line_markers`).

### Fields objects

| Object | File | What it is | Key members |
|---|---|---|---|
| `Field` | `field.py` | A `mesh`, which fields share, and a `FieldStorage` the mesh creates. On an `AMRHierarchy` a `HierarchyStorage`: also `on_patch`, `storage`, `name`; what needs one array (`set_inside`, `to_numpy`, `smooth*`, ...) raises `NotImplementedError`. On a `UniformMesh` an `mpiarray.DistributedArray` of shape `num_gridpoints + (num_components,)` (`field_data`); component axis never split | `__init__(mesh, num_components, dtype)`, `mesh`, `on_grid`, `from_array`, `set_field_data`, `get_field_data`, `local`, `local_with_halos`, `to_numpy`, `fill_halos`, `exchange_halos`, `gather`, `scatter`, `deposit_density`, `node_volumes`, `gradient`, `cross`/`dot`/`magnitude`, `smooth*`, `sum/mean/min/max`, `set_inside`, `evaluate`, `plot`, `export`/`load` |
| `UniformMesh` | `uniform.py` | An `mpiarray.grid.Grid` with `num_ghost_points` halos that does not change (`with_node_cuts` makes another); equal meshes combine | `on_grid`, `layout`, `block_grid`, `node_cuts`, `with_node_cuts`, `distributed`, and the `Mesh` interface `create_storage`; `node_volumes`, `mismatch` |
| `Mesh`, `FieldStorage` | `mesh.py` | Protocols: all that `Field` asks of a mesh and of its values, for another mesh to implement. Implemented by `UniformMesh` with `UniformStorage`, `AMRHierarchy` with `HierarchyStorage` | `current`, `mismatch`, `like`, `block`, `on_patch`, `values`, `with_values`, `elementwise`, `update`, `copy`, `astype`, `gather`, `scatter`, `fill_halos`, `accumulate_halos`, `reduce`, `gradient`, `export` |
| `Weighting` | `weighting.py` | Frozen dataclass: `scatter` and `gather` dicts `{ndim: kernel}`, `halo`, `degree`, `clamps` | `scatter_block`, `gather_block`, `scatter_kernel`, `gather_kernel` |
| `LINEAR`, `QUADRATIC`, `CUBIC` | `weighting.py` | Built-in node weightings, degree 1/2/3, halo 1/2/2. CUBIC runs the `*_spline_*` kernels with degree 3 (`_WithDegree`) | |
| `EdgeWeighting` | `edges.py` | Edge gather and path deposit on edge fields `num_nodes + (ndim,)` (line integrals) | `gather_block`, `deposit_paths_block`, `gradient_block` (discrete G), `divergence_block` (G^T) |
| `WHITNEY`, `QUADRATIC_EDGES`, `CUBIC_EDGES` | `edges.py` | Edge weightings of degree 1/2/3, each conserving the charge of the node weighting of the same degree | |
| `Splines`, `splines(p, clamped=False)` | `splines.py` | One degree's de Rham set: `nodes`, `edges`, `faces` (3D), `cells`; `halo`, `require_edges()` | `SPLINES`, `CLAMPED_SPLINES` dicts for p = 1..3 |
| `BlockGrid`, `Bounds` | `_types.py` | The grid of one stored block as kernels see it: `geometry = (*lower, *cell_size, *num_nodes, *periodic_code)`, `index` into `local_with_halos`, `clamped` | `BlockGrid.from_geometry` for plain arrays |
| `LineGrid` | `line.py` | A line of sorted nodes with any spacing, bounded or periodic, for the `*_line_1d` kernels | `from_nodes`, `geometry`, `num_cells`, `num_nodes` |
| `FaceField` | `faces.py` | The mean normal component of a field on every face, `num_nodes + (3,)`, with zero discrete divergence; plain arrays, no MPI | `from_vector_potential`, `component`, `centres`, `fluxes`, `divergence`, `lines` |
| `bsplines` | `bsplines.py` | Module of clamped 1D spline FE tools (NumPy/SciPy sparse) | `clamped_knots`, `num_functions`, `evaluate`, `quadrature`, `mass_matrix`, `incidence` |
| `KERNELS`, `metal_kernel` | `kernels/catalog.py` | Every kernel by name; the Metal version of one | |
| `axial_potential`, `electric_field_from_potential` | `prescribed.py` | Piecewise-linear potential table along one axis; E = -grad(phi) as a `Field` | |

### How the fields fit together

1. **Construction.** `UniformMesh(ndim, lower_bound, upper_bound, num_gridpoints,
   num_ghost_points, comm, domain_decomposition, periodic)` is the grid; `Field(mesh,
   num_components, dtype)` calls `mesh.create_storage`, which allocates
   `mpa.zeros(layout=mesh.layout(num_components))`: halos on the grid axes
   only. `Field.on_grid(grid)` (`UniformMesh.on_grid`) builds one from an mpiarray grid, split only when the grid's
   decomposition has more than one process (then `num_ghost_points=1` by default).
2. **Setting data.** `set_field_data` takes a scalar, a global array (each rank copies its
   own nodes), a `DistributedArray` with the same split, or an array of the stored block's
   shape. `set_inside(shape, value)` uses simgeometry's `contains_points`.
3. **Deposit.** `Field.scatter(positions, values, weighting=LINEAR)`:
   - `_marker_positions`/`_marker_values` normalise shapes, except of float64 NumPy `(ndim, N)` /
     `(ncomp, N)` arrays, which are ready;
   - `UniformStorage.scatter` checks the halo (`_check_halo`: a split field needs
     `num_ghost_points >= weighting.halo`) and calls `Weighting.scatter_block(positions, values,
     values[grid.index], grid)` on the mesh's cached `block_grid(inside_domain=True)`; CuPy arrays
     stay on the GPU, else everything is copied to the host and back;
   - `scatter_block` converts arrays with `cunumpy.kernels.as_kernel_array`, opens
     `kernel_output(field)` and calls `kernel(positions, values, buffer, *grid.geometry)`.
   Then, on a split field, the caller runs `exchange_halos()` (mpiarray `accumulate_halos`).
   `deposit_density` does scatter + exchange + division by `node_volumes()` in one call.
4. **Gather.** The caller first runs `fill_halos()` (mpiarray `update_halos`), then
   `Field.gather(positions, weighting)` returns `(ncomp, N)` via `Weighting.gather_block`,
   which calls `kernel(positions, field, result, *grid.geometry)`.
5. **Kernel dispatch.** Each kernel folder's `__init__.py` is
   `kernel = KERNEL_PACKAGE.from_folder(__name__)` (a `cunumpy.kernels.Kernel`). It runs the
   CUDA source for CuPy arrays and the C++ version for NumPy ones (compiled on first call,
   cached), else the Pyccel version, or the NumPy version without a compiler or when selected.
   The C++ kernels that are not templates (`extern "C"`) take C-contiguous arrays only. `weighting.py` wraps some
   kernels: `_scatter_linear_1d` loops over components (GPU: shared-memory grid, NumPy fallback
   when it does not fit), `_scatter_linear_2d`/`_scatter_linear_3d` route one-component host
   deposits to `scatter_rows_2d`/`scatter_rows_3d` (C++) when that version is selected, and the
   3D linear kernels take the field as rows `(nx*ny*nz, ncomp)` (`_rows`). The linear kernels
   take float32 markers as they are (`_marker_dtype`); the others get float64 copies. Metal versions are
   not dispatched automatically: get them with `catalog.metal_kernel(name)`.
6. **Threading.** The C++ and Pyccel scatters split markers into contiguous chunks per OpenMP thread,
   each depositing into its own buffer (a band of x-rows/planes when markers are sorted by
   cell), summed in thread order: no atomics, reproducible per thread count. Below
   `MIN_PARALLEL_SCATTER` (`MIN_PARALLEL_MARKERS` in Pyccel; 20000) they run serially. CUDA uses atomic adds; Metal float32 atomics.
7. **Edges and splines.** Edge fields are plain arrays, not `Field`s: a code (patchwork,
   picnic's implicit movers) gets a `Splines` with `splines(p)`, and calls
   `shape.nodes.scatter_block`, `shape.edges.deposit_paths_block`, `shape.edges.gather_block`
   on its blocks with a `BlockGrid`. `EdgeWeighting.divergence_block` of the path deposit
   equals the change of the node deposit (charge conservation), tested in `test_edges.py`
   and `test_spline_edges.py`.
8. **Output.** `evaluate()` (`evaluate.py: evaluate_field`) returns an `xarray.DataArray` with
   dims `x, y, z` (and `component`), interpolating with xarray/SciPy for off-node coordinates;
   `plot()` (`plot_field`) draws it with plasma-plots; `export`/`load` write/read NetCDF
   (rank 0 writes).
9. **Arithmetic.** `+ - * / **`, comparisons and NumPy ufuncs (`__array_ufunc__`) act on the
   distributed data and return new fields; a one-component field broadcasts over a vector
   field's components (`_stretched`). Reductions are global over ranks.

### Where to look for fields ...

- Change the linear/quadratic deposit or gather arithmetic: the per-axis cell in
  `kernels/grid_cells.hpp`, `linear_cell_pyccel.py`, `linear_cell.cuh`, `linear_cell.py` (and
  `quadratic_cell.*`); all must agree, `tests/kernels/test_cpp_kernels.py` and
  `test_cuda_emulated.py` compare them.
- Optimise one kernel on the CPU: `kernels/<name>/<name>_cpp.cpp` and its header.
- Add a kernel: a new folder `kernels/<name>/` with `__init__.py` and the versions, add the
  name to `KERNEL_NAMES` in `kernels/catalog.py` (and the Metal exclusion list if needed).
- Add a weighting: `Weighting(name, scatter={...}, gather={...}, halo, degree)` in
  `weighting.py`; to pair it with edges, a `Splines` in `splines.py`.
- Degree 0 or higher-degree splines: `kernels/spline_cell*.{py,cuh}` (degrees 0-3), `SPLINES`
  in `splines.py` (only 1-3 there).
- Edge/Whitney and path deposit: `edges.py`, `kernels/whitney_cell*`, `kernels/spline_edges*`.
- Lines with cells of different widths: `line.py`, `kernels/line_cell*`, `kernels/*_line_1d/`.
- A divergence-free B from a vector potential: `faces.py`, `tests/fields/test_faces.py`.
- Faces and cells (2-forms, top form): `splines.py` (`_faces`, `_cells`), `kernels/spline_forms.py`,
  `kernels/{gather,scatter}_forms_spline_*`.
- Clamped knots / FEEC spaces: `bsplines.py`, `clamped_cell` in `kernels/spline_cell*.py`,
  `BlockGrid.from_geometry(clamped=...)`, `tests/fields/test_clamped.py`.
- Halo handling, block geometry under MPI: `UniformMesh.block_grid`, `UniformMesh.layout`
  in `uniform.py`, `Field.fill_halos`, `exchange_halos`; mpiarray does the communication.
- Node volumes and densities: `UniformMesh.node_volumes`, `Field.deposit_density`.
- Smoothing filters: `Field.smooth`, `_smooth_with_halos`, `_convolve_axis`.
- Gradient: `UniformStorage.gradient` in `uniform.py` (one halo exchange). Operators, ufuncs, cross/dot/magnitude:
  `Field._elementwise` and below in `field.py`. Fields on another mesh: implement `Mesh` and `FieldStorage` (`mesh.py`).
- `Field` on patches: `HierarchyStorage.elementwise`, `mismatch`, `current` in `mesh/schedules.py`, `AMRHierarchy.field` and
  `create_storage`; tests in `tests/fields/parallel/test_field_algebra.py` (both meshes) and `test_field_hierarchy.py`.
  `gather`, `scatter`, `reduce` there go through `AMRHierarchy.interpolate`, `deposit` and `NodeCopies`; gradient and node volumes
  in `mesh/node_fields.py`, `evaluate.py: _on_patches`; tests in `test_field_on_patches.py`. `stale_halos` and `open_deposit` of
  the storage say what an exchange or a deposit still has to do.
- xarray output, plotting: `evaluate.py`; files: `Field.export`, `Field.load` (NetCDF, or HDF5 of `mesh/output.py` on patches).
- Prescribed potentials: `prescribed.py`.
- Metal kernels: `kernels/<name>/<name>_metal.py`, `kernels/_metal_grid.py`.
- Method cards (equations, assumptions, references attached with `@method`): decorators in
  `field.py`, `weighting.py`, `edges.py`, `splines.py`, the `kernels/*_cell.py` files; their
  checks in `_method_checks.py`.
- Profiling regions: `@sp.profile("patchwork.Field.<name>", tags=PROFILE_TAGS)` in `field.py`.

### Fields tests, examples and docs

- Tests live in the package, `src/patchwork/fields/tests/` (`pytest` collects `src`):
  `unit/` (Field API, weightings, edges, spline edges and forms, clamped splines, density,
  evaluate, prescribed, periodic layout, profiling, method cards via
  `methodcard.testing.method_suite`, the PyPI dependency script), `kernels/` (catalog and
  Pyccel builds, CUDA kernels compiled as C++ with stubs and run on the CPU, Metal kernels,
  threaded scatter), `parallel/test_field_mpi.py` (marked `mpi`; run with
  `mpiexec -n 2 python -m pytest --with-mpi`). CI runs serially and under `mpiexec -n 2` and
  `-n 4`, plus `examples/mpi/deposit_on_ranks.py` under MPI.
- `tutorials/**/*.ipynb` (including the field notebooks): executed and converted into docs pages by starlight-notebooks
  (`make docs-notebooks`).
- `docs/`: hand-written pages under `docs/src/content/docs/` (getting started, development,
  `numerics/index.mdx`); the other Numerics pages are generated from the method cards; the API
  reference from the docstrings; `docs/src/components/fields_demo.py` is the Pyodide live demo.

### Fields conventions and gotchas

- Array layouts: positions `(ndim, N)` and per-marker values `(ncomp, N)` (component-major);
  fields `num_gridpoints + (ncomp,)`, C-contiguous; edge fields `num_nodes + (ndim,)`. Marker
  arrays may be row views with gaps (`storage[:, :n]`).
- Kernel argument convention: `scatter(positions, values, field, *geometry)` adds into
  `field`; `gather(positions, field, result, *geometry)` overwrites `result`; spline kernels
  take `degree` after the geometry. Exceptions: `scatter_linear_1d` takes one component
  (`(N,)`, `(nx,)`), the 3D linear kernels take rows `(nx*ny*nz, ncomp)`.
- `geometry` periodic codes: 0 bounded, 1 periodic, 2 clamped (clamped axes only for weightings
  with `clamps=True`; on a clamped axis an array of degree p has `num_nodes + p - 1` entries).
- On a periodic axis `num_gridpoints` nodes cover `num_gridpoints` cells (spacing
  `L / N`); on a bounded axis spacing is `L / (N - 1)`.
- With halos, the kernels see a bounded block: a periodic axis is periodic for the kernels
  only when unsplit (no halos). On a split periodic axis markers must already be wrapped into
  the domain. `inside_domain=True` leaves out halo nodes beyond a bounded wall.
- A marker whose values are all zero deposits nothing and its position is not read (it may be
  NaN): dead markers can stay in storage. The gather reads every position.
- Bounded edges: positions are clamped; the quadratic/cubic stencils fold onto the edge node,
  so the deposit keeps all charge and the gather extrapolates flat.
- Deposits do not divide by the cell volume; `deposit_density` does (half volume at bounded
  boundary nodes).
- Collective calls: `fill_halos`, `exchange_halos`, `deposit_density` on a split field,
  `gradient`, `get_value`, gathered reductions, `export`.
- Kernel builds: cunumpy compiles the C++ or Pyccel version on the first host call into `PATCHWORK_KERNEL_CACHE`
  (default `~/.cache/patchwork/kernels`); `PATCHWORK_OPENMP=0` builds serial. CUDA headers are
  included as `"patchwork/kernels/<x>.cuh"`, relative to the source root, C++ ones as
  `"patchwork/kernels/<x>.hpp"`. The wheel ships the `*.hpp`, `*.cuh`, `*.cu` and `*_cpp.cpp`
  sources (`package-data` in `pyproject.toml`).
- Metal computes in float32 (relative error about 1e-5) and is only for the linear and
  quadratic node kernels.
- The `*_pyccel.py` inline helpers (`linear_cell_pyccel.py`) have no local variables on
  purpose (Pyccel would share them between OpenMP threads) and use comparisons instead of
  `min`/`max`; `spline_cell_pyccel.py` is a plain function for the same reason.
- Profiling regions record nothing unless the application enables the tag:
  `scope_profiler.setup(enable_tags=["patchwork"])`.
- Units: none are imposed, except `prescribed.py` (potentials in V, positions in m).

## Tests, examples and docs

- `src/patchwork/tests/unit/`: one `test_<topic>.py` per area; `tests/fields/` covers `Field`, weightings, edges, splines, clamped splines, density, evaluate, prescribed, profiling and method cards, with parallel MPI tests in `tests/fields/parallel/`; `tests/kernels/` covers the compiled field kernels (`test_mesh`, `test_halos`,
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
- `tutorials/**/*.ipynb`: executed and converted by starlight-notebooks into the
  docs' examples section (`make docs-notebooks`). `test_time.py` runs the time driver
  under MPI too (`test_mpi.py`).
- `docs/src/content/docs/`: quickstart, installation, live demo
  (`docs/src/components/charges_demo.py`, runs in Pyodide), MPI communication guide
  (`HaloExplorer.astro`, figures from `docs/mpi_figures.py`), numerics; the API
  reference is generated from docstrings.
- `benchmarks/`: comparisons with AMReX (C++ drivers in `benchmarks/amrex/cpp/`), the time
  driver (`benchmarks/time/compare_amrex.py` and `bench_overhead.py`, with the AMReX
  `AmrLevel` driver `benchmarks/time/bench_time.cpp`), quadtree vs clustered patches, and
  the tables of a scaling campaign (`benchmarks/scaling/report.py`); the last numbers are in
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
- Kernels compile as C++, or with Pyccel (a core dependency), on first call and cache; the
  `*_pyccel.py` files use Pyccel's array annotations and are excluded from pyright. Without
  a compiler the NumPy kernels run instead. The wheel ships the `.h`, `.hpp`, `.cuh`, `.cu`
  and `_cpp.cpp` kernel sources.
- Profiling regions are off unless the application enables tag `"patchwork"` in
  scope-profiler.
- Distribution name is `patchwork-amr` (the PyPI name `patchwork` is another project).
- README.md is generated from README.qmd; edit the .qmd.
- Docstrings use Google style (ruff `D` rules); ssort orders module statements.
