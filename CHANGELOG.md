# Changelog

All notable changes to this project are documented in this file and maintained manually. The
format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The kernels `gather_linear_2d`, `gather_linear_3d` and `scatter_linear_1d` say that they take strided arrays on purpose
  (`strided=True`): with `CUNUMPY_CHECK_LAYOUT=1`, cunumpy's check for the tests of a code, such a call may run Pyccel.
- The `Torus` conversion is compiled in both directions (the `torus_points` kernel in C++, CUDA and NumPy), around any
  map: on 8 threads `logical_points` on the 3D tokamak is 1.5 to 1.8 times faster. The inverse of `CoreDiscMap`, and
  of the tokamak made of it, no longer runs all its Newton steps because of a point in the Cartesian core: a batch
  with one took 18 ms, now 0.5 ms, with the same results.
- The formulas of the built-in maps are compiled (the `map_points` kernel in C++, CUDA and NumPy), also below a
  `Shaped` or `Torus` map: on 8 threads `physical` takes 3 to 6 ns per point, where the maps without a kernel took 25
  to 130. They take CuPy arrays, which `SquareRingMap` did not. The kernel `map_table_correct` corrects the table's
  inverse and checks its points for every map, one of your own too: on 8 threads the inverse of the built-in 2D maps
  is 1.2 to 2.3 times faster.
- `show()` on every coordinate map and on `AMRHierarchy` draws the domain, or the cells of all levels, in physical space:
  `TokamakMap(3).show()`, `mesh.show("phi")`. 3D domains are surfaces to rotate, a torus open for a quarter. plasma-plots
  draws them (the `plot` extra, now with plotly). The tutorial "Show a domain" has interactive figures of them.
- `JoinedPoisson` on cylindrical `(r, z)` hierarchies, cut in the radius or along the axis, also with one
  side of the join finer: second order in a manufactured solve with a varying coefficient, and the potential of one
  hierarchy with the same cells to round-off. A body may cross a join; give both sides the same nodes there.
- The compiled `dense_apply` kernel (C++, CUDA and NumPy, 32- or 64-bit floats) multiplies a
  dense matrix and a vector. The assembled multigrid applies its dense coarsest inverse with it
  on the GPU instead of with cuBLAS, so a whole V-cycle is one CUDA graph: a solve on an RTX PRO
  4000 takes 5 to 14 % less time (256 x 256 cells: 2.26 to 2.00 ms).
- The compiled `map_table_geometry` kernel (C++, CUDA and NumPy) evaluates the determinant,
  metric, inverse metric and cofactor of a `TableMap` in one pass over its polynomials:
  `TableMap.cofactor` is 2.2 times faster (120 to 54 ns per point of 100,000), `metric` 1.2
  times, and a mapped nodal or cell solve assembles 12 % or 24 % faster on a 48 x 96
  core-disc table. `CoordinateMap.geometry` gives the four together for any map.
- `FluxSurfacePoisson` on refined hierarchies, with any per-axis refinement ratio and
  mapped flux surfaces: the average is that of the conforming field, hanging nodes' weights
  joining the unknowns they interpolate from. `surface_lattice` gives the finest-lattice
  coordinate of each surface; `saturation` still takes one level. The refined manufactured
  torus converges at second order, also with ratio `(3, 2)`.
- `CellOperator` on non-orthogonal maps takes hierarchies where a patch leaves a coarse strip
  one cell wide at a wall, at a corner or beside another patch, as adaptive regrids often
  make; it refused them. The tangential difference takes the finer or coarser cells across
  the strip there: exact for linear fields on affine maps, conservative and second order on
  Colella, core-disc, tokamak, Miller and square-ring maps, also extruded to 3D.
- `CutCellGeometry` on mapped hierarchies: body fractions, face apertures, centroids,
  interface measures and marker membership are integrated in the map's logical coordinates
  weighted by the Jacobian and cofactor, for 2D and 3D maps such as the annulus and Colella
  domains (circle area and circumference to 1e-5 on the annulus and 1e-3 on Colella at 32
  cells). `CutCellOperator` and `CellOperator(cut_cells=...)` still refuse mapped hierarchies.
- The compiled `spline_map_eval` kernel (C++, CUDA and NumPy) evaluates the cubic
  tensor-product B-spline of `FluxSurfaceMap` and its Jacobian: `physical` is 8.5 times
  faster on one CPU thread (144 to 17 ns per point of 1,000,000) and 1.3 ns per point on the
  GPU, `jacobian` 7 times and `det` 14 times faster; `physical`, `jacobian` and `det` accept
  CuPy arrays too.
- The compiled `core_disc_map` kernel (C++, CUDA and NumPy) evaluates the point and
  Jacobian of `CoreDiscMap` and so of `TokamakMap`: `CoreDiscMap.physical` is 4 times faster
  on the CPU (172 to 42 ns per point of 100,000) and 2 ns on the GPU, the hierarchy's table
  inversion of physical positions is 1.7 times faster, and a `TableMap` of the tokamak
  builds 2.2 times faster (68 to 31 ms). The core-disc `jacobian`, `det` and `metric` accept
  CuPy arrays too.
- `MillerMap` (`map="miller"`): a Miller D-shaped ring in 2D and its torus in 3D, written as
  one `physical` formula with the derived Jacobian and inverse, registered for files, with a
  second-order Poisson solve and the tutorial "A Miller D-shaped domain".
- CUDA versions of the matrix-free nodal multigrid kernels `stencil_apply`, `stencil_cg` and
  `stencil_cycle`, matching the C++ and NumPy ones to round-off in 2D and 3D (also with a reaction
  and in single precision); `kernels/stencil_levels.cuh` holds the shared device code.
- A mapped hierarchy inverts physical positions by a compiled table on its own, in `deposit`, `interpolate`, `locate`, `owner`
  and wherever else it takes them: 2.5 (`ColellaMap`) to 50 times (`TokamakMap`, `CoreDiscMap`) faster on one thread, 7 to 70 times on
  eight. One Newton step with the map takes the table's error to rounding, and points on cell faces and walls keep the inverse
  of the map, so cells and owners are the same as before. The table takes 30 to 80 ms and is built after `table_after` points,
  a number of each map; `AnnulusMap` and other maps with a cheap inverse get none (`table_after = None`). The maps
  inside `Shaped`, `Extruded` and `Torus` get it too.
- `kernels/linear_cell.hpp` (the cell of a position on a uniform axis, without a branch, for vectorised loops in float or double)
  and `kernels/whitney_cell.hpp` (the edge weights of `whitney_cell.cuh` in C++), for C++ kernels of other packages.
- `patchwork_open_cell` in `kernels/linear_cell.cuh`: the cell without a clamp of the fraction, which continues the field beyond the ends.
- `project` on a mapped hierarchy: the L2 projection of nodes, edges and faces with the mapped
  mass, consistent or lumped, and of cells by their mapped integrals, in 2D and 3D and on refined
  patches. It reproduces a field of the space to the mapped mass' three-point quadrature.
- Geometric multigrid on mapped patches: `"multigrid"` and `"distributed-multigrid"` keep the
  coordinate map in their coarse spaces, and `"auto"` now uses them on mapped meshes instead of
  pyamg. On the annulus, tokamak and core-disc maps with one refined patch, solves are 1.7 to
  8.8 times faster than AMG (0.10 s against 0.038 s at 65k nodes), with setup 0.7 to 1.0
  times AMG's.
- `kernels/patch_markers.hpp` and `.cuh`: the patch of one marker, the linear gather and the deposit there, for kernels of
  other packages that do several things with a marker in one pass; `AMRHierarchy.kernel_arguments` gives them the patches.
  New tutorial `Your own marker kernel`. The gather on 2D and 3D meshes with a periodic axis takes less than half the time.
- `patchwork.maps`: the coordinate maps moved out of `patchwork.mesh` into a package that imports
  no mesh or solver. Every map declares `bounds`, `periodic`, `kinks` and `singular_corners`;
  `AMRHierarchy` takes its bounds and periodic axes from the map when they are not given; a map
  that gives only `physical` gets its Jacobian by 6th-order differences (respecting bounds, kinks
  and periods) and its inverse by Newton's method; `CoreDiscMap` and `TokamakMap` take scalar
  points. `Extruded`, `Torus` and `Shaped` compose maps by the chain rule: the 3D annulus,
  Colella, core disc and tokamak are the extrusion or torus of their 2D map, and the tokamak is
  the shaped core disc; every map takes its geometry from the map it wraps. `FluxSurfaceMap`
  and `PolarSplineMap` are 2D maps too: `FluxSurfaceTorus` and `Extruded`/`Torus` give their 3D
  forms, and `PolarSplines` composes them.
- `TableMap`: one bicubic polynomial of any 2D map's `physical` per cell, rebuilt deterministically,
  with `F`, `DF`, `DF^-1` (also applied to vectors) and Newton inverse from a lookup grid in
  NumPy, C++ and CUDA (`patchwork/maps/table.hpp` is the shared device header that other packages
  can include). Kinks must be table cell faces; tables at 128 x 256 or 192 x 192 cells match the
  analytic maps to 1e-7 in `DF^-1 v` and to the printed digits of the Poisson errors; `DF^-1 v` is
  10.3 to 10.6 ns per sorted marker on one CPU core (0.33 ns double on the RTX PRO 4000 GPU) and
  the inverse 102 to 134 ns (2.3 to 2.6 ns on the GPU).
- `register_map`: a file written by `AMRHierarchy.save` keeps every registered map, with arrays and maps among its parameters,
  and `load` builds it again without `map=`. `FluxSurfaceMap` and `TableMap` are registered; a table comes back from its
  coefficients, also when it was made from a plain function. A map says what is kept in `parameters()`.
- `FluxSurfacePoisson.solve` keeps CuPy charges on the device, by a block LU with a dense block per flux surface, and takes
  the charges of several planes at once, `(planes, nodes)`. The factors of the host and of the device are made at the first solve.
- `kernels/field_line_markers.hpp` and `.cuh`: the gradient and the deposit at one point on a field line, for kernels with
  several points per marker; `FieldLines.kernel_arguments` gives them the lines.
- `FluxSurfacePoisson(averaged=False)`: the reaction acts on the whole potential, for the waves around the torus, whose
  average over a flux surface is zero also where they have `m = 0` on a plane.
- `LineModes`: operators on a uniform box, Dirichlet along one axis and periodic along the others, whose coefficients vary
  along the first only. Every Fourier mode is a small dense matrix, which the caller combines and inverts (`stiffness`,
  `diagonal`, `apply`). 20 x 40 x 10 cells take 0.1 ms per application, where an LU takes 90 ms to factorize.
- `FluxSurfacePoisson(saturation=...)`: the polarization of ions with Larmor circles in the Padé form,
  `lambda b / (1 + b)` with `b = k^2 rho_i^2`, instead of that of long waves. One LU as before.
- `FieldLines`: fields on a few poloidal planes of a torus, joined along the magnetic field lines. `derivative` is the
  second-order derivative along B with its transpose, `deposit`, `gather` and `gather_gradient` move markers between two planes
  to where their line meets them (kernels in C++, CUDA and NumPy). `FluxSurfaceMap.straight_field_lines(field)` gives the map
  the angle in which the lines are straight, `field_line_pitch` their pitch. New tutorial `Planes along field lines`.
- Refinement ratios per axis and per level: `AMRHierarchy(refinement_ratio=(2, 1))` refines only across the first axis,
  `[2, (4, 1)]` gives the ratio of each level. Halos, restriction, regrid, markers, output, time steps, refluxing, the
  composite spaces (nodes, cells, edges, faces) and their solvers take them; `level_ratio` and `level_scale` give them
  per axis. A wall layer refined twice across it only has the error of isotropic refinement with 0.3 to 0.4 times the
  unknowns. The backend `distributed-multigrid` and `solve_poisson` still need one ratio for all axes and levels and
  refuse others when they are built. `cell_span`, `CompositeCells.span` and `CompositeFaces.span` have one column per
  axis where a level is refined unlike along the axes (`AMRHierarchy.isotropic` is false).
- `FluxSurfacePoisson`: `-div(eps grad phi) + kappa (phi - <phi>) = rho` on a mesh along flux surfaces (`FluxSurfaceMap`), with
  `<phi>` the average over a surface and the volume of the torus. This is the gyrokinetic field equation of long waves with
  adiabatic electrons on a poloidal plane. The averages are unknowns of one sparse LU. New tutorial `Flux surface averages`.
- `Field` on an `AMRHierarchy`: `Field(mesh, 3, name="E")` registers a node field, `mesh.field("E")` returns it, and `E.cross(B)`,
  `E.dot(B)`, the operators and NumPy ufuncs run on the nodes of all patches of a rank at once. Results are temporary fields
  without a name. `field.on_patch(patch)` gives the array of a patch, `field.storage` what the methods of the hierarchy take in
  the place of a name.
- `gather`, `scatter`, `deposit_density`, `node_volumes`, `sum`, `mean`, `min`, `max`, `gradient`, `evaluate`, `plot`, `export` and
  `load` of a `Field` on an `AMRHierarchy`, on any number of ranks. A node that several patches share counts once, with the
  value of the finest patch. The gradient is second order, at coarse-fine edges too. `gather` fills stale halos first.
  `gather` and `scatter` take a `Splines` too, and `evaluate` and `plot` the axis `r`.
- `allocate_field(name, num_components=3)` on an `AMRHierarchy`: vectors and tensors on a last axis that is never split. Halo
  exchange, restriction, accumulation, regridding, rebalancing, deposit, interpolation, integrals, files and `to_xarray` treat
  each component as a scalar field, to the last bit, and one exchange sends as many messages as for a scalar field.
- `AMRHierarchy.storage(name)`: a field's values on a rank as one array over all its patches (`HierarchyStorage`). The methods of the
  hierarchy take a storage instead of a name, also one that is registered nowhere (`HierarchyStorage.like`).
- `UniformMesh`: the uniform grid of a `Field`, which several fields share. It is an mpiarray `Grid` that does not change.
  `patchwork.fields.mesh` has the interfaces `Mesh` and `FieldStorage` with all that `Field` asks of a mesh.
- The scaling campaign is ready for a cluster: a SLURM preset for Pitagora (`profiling/clusters/`), a smoke test of every kind
  of run (`benchmarks/scaling/smoke.toml`), runs with 4 threads per rank, and `benchmarks/scaling/report.py` with time,
  efficiency, ratio to AMReX and peak memory of a rank. The Poisson case runs the multigrid split over the ranks instead of PETSc.
- `warm_start=k` of `MultigridBackend`, `DistributedMultigridBackend` and `CellMultigridBackend`: each solve starts from the
  combination of the last `k` solutions with the smallest residual (`patchwork.solvers.warm_start`). A smooth source that
  moves 0.2 cells per step takes 2 iterations instead of 5 with `k=6`; the noise of particles gains 0 to 1. Off by default.
- Showcase notebooks with particle beams: ion extraction from a plasma, an einzel lens, a virtual cathode, a Pierce gun and the field at an emitter tip.
- Showcase notebooks of other fields and of the numerical methods: heat along magnetic field lines around an X-point
  (`NodalPoisson(mass="centered")`), cut-cell heat around a cylinder, heat in a composite material with a refined patch
  following the gradient, mantle convection with a refined patch at the plume, and two-slit wave interference. Each film
  shows the grid and the outlines of the patches, and each notebook checks the result against theory or a convergence
  order.
- `AMRHierarchy.cell_share(level)`: the cells of all patches over those of a uniform grid at that level. The showcase
  notebooks collect their films with `plasma_plots.Movie` instead of a class of their own.
- `nodes_of_patches(patches)` of `CompositeNodes` and `DistributedNodes`: the node numbers of any number of patches in one
  exchange. `patch_nodes` of `DistributedNodes` is collective, so ranks with different numbers of patches waited for each other.
- `AMRHierarchy.to_xarray(level=..., composite=True)`: the whole domain on the grid of one level, each cell with the value of
  the finest patch around it, for pictures of a solution. `AMRHierarchy.corners` gives the corners of all patches, their
  outlines in plasma-plots.
- Eighteen tutorials on fields in `tutorials/fields/`, with interactive figures: deposits, weightings, filters, velocity
  moments, test particles, edge currents, fields on faces and the kernels. They replace the numbered scripts of `examples/`
  and the Scripts pages of the docs.
- The docs have a Showcase page: sixteen notebooks with interactive films (wildfire, milk in coffee, Kelvin-Helmholtz,
  Rayleigh-Taylor, a smoke ring at a wall, a drop splash, shock diamonds, a tsunami, Turing patterns, a snowflake, a
  Mandelbrot zoom, a shock through a bubble, the Orszag-Tang vortex, the two-stream instability, lightning and a black
  hole), each with its NumPy solver on patches and a check of the result.
- Four plasma films for the Showcase, which now opens the docs with plasma physics: magnetic reconnection with merging
  islands, blobs at the edge of a tokamak, the diocotron instability of a ring of electrons and an explosion in a
  magnetized plasma, with checks of the resistive decay, the start of a blob and the growth rate of the ring.
- `NodalPoisson` takes bodies at a fixed potential (`EmbeddedDirichlet`) on mapped hierarchies, and with
  `mass="centered"` on any, together with a tensor coefficient. The nodes behind the surface get mirrored
  values (`patchwork.spaces.ghosts`). It is second order in `TokamakMap`, also where a patch ends on the
  surface (volume-weighted L2 error). With a tensor coefficient a penalty for the
  misfit at the surface (`CutEdges`) keeps the scheme stable: at a conductivity ratio of 1e6, for 200 random places of a
  circle and 48, 96 and 144 cells, the error was at most 1.8 times that of the mesh without a body in `TokamakMap` and 1.5 times
  on a Cartesian mesh. Without it a few percent of the places had errors 5 to 100 times larger.
- `PolarPoisson`: a direct solver of $-\nabla\cdot(\varepsilon\nabla\phi) = \rho$ on `PolarSplines`, 4th order with cubic
  splines, with a given potential or no flux at the wall. On a column or a torus it solves mode by mode along the
  third axis. It solves on the host, the whole system on every rank. `PolarIntegrals` has the mass matrices of the 0- and
  1-forms and the loads.
- `PolarSplines`: B-splines of degree 2 or 3 on a disc, a D-shaped cross-section, a straight column or a
  torus with a singular axis, where the potentials are $C^1$ and the electric fields continuous (the first-order
  construction of arXiv:2611.09292), with their exact sequence (`gradient`, `curl`, `divergence`).
  `deposit` and `evaluate` take markers on the potentials, `gather` and `gather_gradient` give the physical field, on
  the CPU and the GPU. It is one block on its own, without refinement; under MPI every rank holds all
  coefficients. `PolarSplineMap` is its map.
- `AMRHierarchy.deposit` and `interpolate` work on mapped hierarchies (annulus, core disc, tokamak and
  any `CoordinateMap`), with splines of degree 1 to 3 and under MPI. They take physical positions, or
  logical ones with `logical=True`, which `locate`, `owner` and `migrate` take as well. Physical positions on
  the GPU are refused there, since the inverse maps run on the host.
- `TokamakMap` (`map="tokamak"`): a D-shaped cross-section given by its major and minor radius, elongation
  and triangularity, on the logical square of `CoreDiscMap`, so without a singular axis; in 3D the full
  torus with a periodic toroidal angle. The boundary is the D, but the mesh inside does not follow flux surfaces.
- `NodalPoisson(mass="centered")` for strongly anisotropic coefficients, such as heat conduction along a
  magnetic field: the tensor acts on the gradient at the cell centre. At $k_\parallel/k_\perp = 10^9$ around an
  X-point the numerical diffusion across the field is 0.7 % of $k_\perp$ with 256 x 256 cells, where the lumped
  and consistent schemes have 1e4 times $k_\perp$. It takes tensors on mapped hierarchies, in physical
  components, which the other two still refuse. LU solves it up to a ratio of 1e9, PETSc to about 1e4 on
  128 x 128 cells. `backend="auto"` takes the LU for a strong anisotropy (in 3D up to 40 000 unknowns), else PETSc;
  on several ranks a 2D mesh at a strong anisotropy gets PETSc with an LU on every rank.
- `JoinedPoisson`: one 2D nodal Poisson problem on several hierarchies whose nodes coincide along joined faces, with a
  coefficient, conditions and bodies per block. One side of a join can be refined. It is second order, and the flux
  through a join is the same from both sides to round-off. `SquareRingMap` (`map="square_ring"`) is a ring
  between two squares with a circle in the middle, to join a round core to Cartesian meshes. Tutorial 27.
- `FluxSurfaceMap`: a mesh whose angular lines lie on the flux surfaces of an axisymmetric equilibrium, in the
  poloidal plane or as the full torus, with a small hole at the magnetic axis. It is made from a table of points
  of the surfaces, joined by cubic splines, or with `FluxSurfaceMap.from_polarfeec` from an equilibrium of
  `polarfeec`, which is not a dependency. Points beyond the last surface or in the hole are found
  outside the domain. Section "Flux surfaces" of the tutorial "Mapped domains".
- C++ versions of the 55 kernels that only had Pyccel and NumPy ones on the host: the gathers,
  scatters, edge gathers and path deposits on uniform grids and lines, the deposit on composite
  nodes, and the kernels of the block, multigrid, sparse and line solvers. They are the default
  where a C++ compiler is available. The spline path deposits and the 1D deposit on composite
  nodes now use threads, and a non-finite or far away position no longer indexes outside the field.
- `NodalPoisson.rebuild` and `CellOperator.rebuild` keep most of the setup when a regrid moves only
  some patches: the numbering, the rows of the operator and the interpolations and Galerkin
  operators of the geometric multigrid away from the patches that came or went are taken over,
  and the result is the operator of a fresh solver. With one ring of patches moved around a
  refined disc on a 512 x 512 base (1.6 % of the patches, 0.5 million unknowns) a rebuild takes
  0.23 (nodal) and 0.21 (cells) of a fresh setup, with 8 % moved 0.28 and 0.24; on a 128 x 128 base
  (6.5 % moved) 0.42 and 0.36. `assembled_rows` counts the rows that were built. A fresh setup is
  made when the levels change or more than `MAX_MOVED_SHARE` = 40 % of the base cells moved.

### Changed

- The full CI runs measure the coverage of all tests together, with the ranks and fake-GPU processes that they start, and
  fail below 95 %. Six tests under `mpirun` that no CI job ran are in it now. The suite of the method cards checks
  those of all modules again: in CI it had seen only the cards of the fields and kernels (76 of 225 tests). The unused Python loop of the
  compiled cell solver (`_bicgstab`) and `AMRHierarchy._marker_tables` are removed.
- `FFTSolver` solves a CuPy right-hand side by one real FFT over all axes of its odd (Dirichlet)
  or even (Neumann) extension instead of a sine or cosine transform per axis: 0.16 to 0.07 ms on
  250 x 32 cells, 0.20 to 0.07 ms on 32^3, the same on large grids. With two or three axes between
  walls and more than 2^18 points in the extension the transforms still go one axis after the other.
- `NodalPoisson.solve_plain_into` takes CuPy arrays, for the FFT on a uniform grid.
- `to_xarray` always has the positions of the nodes (`x_node`, ...; on a mapped hierarchy `xi_node`, ... too), also
  without a nodal field, so a mesh with only cell-centred fields can be written for ParaView with
  `plasma_data.write_vtk` without gaps between its patches.
- The quadratic and cubic spline deposit and gather on patches add and read each row of nodes
  with vector instructions unless it is folded at the patch's edge. For 200,000 markers in 3D
  `interpolate` takes 12 to 19 % less time, `deposit` 19 to 24 % (cubic) or 5 % (quadratic) less.
- `measure_boxes` keeps boxes without interior breakpoints whole instead of sorting and
  forming an interval product for every box. Mapped cut-cell geometry setup falls from 121 to
  57 ms on the 32 x 64 annulus (2.1 times) and from 78.5 to 46.4 ms on 32 x 32 Colella (1.7
  times), with unchanged Cartesian timing and identical measures, centroids and operators.
- The Chebyshev smoother of the mapped nodal multigrid solves along the strongly coupled
  lattice lines when one axis dominates: on the annulus the solve of 128 x 128 cells takes
  12 instead of 52 iterations and 23.7 instead of 50.9 ms, on 64 x 64 cells 10 instead of
  46 iterations and 5.4 instead of 11.2 ms, and on a refined 64 x 64 annulus 14 instead of
  40 iterations and 10.7 instead of 16.7 ms (median of 5 alternating rounds, setup 47.4 to
  61.9 ms at 128 x 128, no change on isotropic levels or the 3D and tokamak cases).
- Mapped mass blocks invert the symmetric metric in closed form instead of `np.linalg.inv` and
  contract the quadrature points with `optimize=True`, and mapped `project` loads sum over the
  quadrature points before scattering and skip the Jacobian on nodes. On a refined 3D annulus
  (568 cells) the consistent edge mass falls from 5.1 to 2.2 ms, the face mass from 2.0 to
  1.6 ms and the node mass from 1.0 to 0.7 ms; `project` of nodes falls from 7.8 to 3.4 ms at
  order 4 and from 3.7 to 2.8 ms at order 3, of edges from 6.1 to 5.0 ms and of faces from 3.7
  to 3.2 ms at order 3, with the same values and 2D edge mass from 1.0 to 0.6 ms.
- `box_surface_quadrature` and `box_surface_measures` skip boxes that cannot hold the
  interface, using the body bounds and, with a known Lipschitz constant, the level-set bound
  times the half-diagonal at the box centre; requested candidates are always kept. Cut-cell
  geometry setup falls from 1.21 to 0.73 s on a 24^3 3D sphere (1.7 times) and from 85.8 to
  55.8 ms on a 128^2 2D disc (1.5 times) with identical operators and solutions.
- `interpolate` evaluates its Gauss points and the map's Jacobian in one call per axis
  instead of one Python call per point, and mapped faces take the cofactor column from the
  Jacobian rather than calling `cofactor()`, which formed it twice. On refined 3D meshes with
  4912 faces it falls from 16.8 to 6.6 ms on the annulus and from 17.8 to 7.4 ms on Colella,
  on Cartesian 3D faces from 2.7 to 1.5 ms, and mapped edges by 1.2 to 1.7 times, with the
  same values.
- Mapped space assembly evaluates only the map derivatives a block needs, and building the
  boundary nodes skips the empty boundary pieces instead of integrating them. On a refined 3D
  annulus (568 cells) the consistent node mass falls from 4.1 to 0.66 ms (6 times), the face
  mass from 6.0 to 2.2 ms (2.7 times), the edge mass from 6.9 to 6.0 ms (1.15 times), the
  cell volumes from 3.7 to 0.27 ms (14 times) and `CompositeNodes` setup from 9.7 to 3.5 ms
  (2.8 times); mapped `project` of the nodes falls from 10.7 to 7.7 ms and of the faces from
  7.6 to 5.1 ms, and `CurlCurl` setup from 37.5 to 29.5 ms, with the same masses and
  projections.
- `project` solves the mass system with a Jacobi-preconditioned conjugate gradient and falls back
  to the sparse LU. On the mapped annulus it is 1.2 to 1.5 times faster at 512 cells in 2D and
  1.9 to 2.8 times faster at 1031 cells in 3D, where the edges go from 47 to 17 ms.
- Geometric multigrid on mapped patches evaluates the coarse interpolant in the prolongation
  at the fine nodes' logical lattice positions instead of inverting the map there: on the
  tokamak and core-disc maps with one refined patch the setup falls from 0.85 to 0.26 s
  (3.3 times) and from 0.73 to 0.18 s (4.1 times), with the same solves and iterations; on the
  annulus the setup and the solve are unchanged.
- `CutCellOperator` builds its least-squares gradients, interface records and reaction weights for all groups at once
  instead of looping over groups and quadrature samples in Python, and skips the surface root search where the recorded
  surface point and distance are not read. On a 2D 128 x 128 disk the operator setup falls from 760 to 205 ms and the
  total setup from 849 to 295 ms; on a 3D 24 x 24 x 24 sphere from 2731 to 1185 ms and 4140 to 2594 ms, with the same
  solution to 7e-18 and an unchanged LU solve (backend `lu`).
- `import patchwork` loads the mesh, the spaces, the solvers and SciPy on first use. The kernels of the halos load
  when a mesh allocates its first field, not at import: a code without patches does not load them.
- `NodalPoisson(backend="multigrid")` assembles no matrix for the lumped scheme of a Cartesian hierarchy in 2D or 3D with one
  coefficient and no bodies: the operator and the coarse ones are stencils on the patches (`patchwork.solvers.stencil_multigrid`,
  the compiled kernels `stencil_*`), equal to the assembled operator to round-off. On three levels of 512² cells the setup is
  seven times faster and so is a solve, with half the peak memory. `stiffness` and `matrix` are assembled when first read;
  `MultigridBackend(matrix_free=False)` keeps the matrices, and so does an installation without a compiler by default.
- `CompositeNodes` numbers its nodes one cell corner at a time, with a lower peak of the memory; `reduction` is built when first
  read, and `hanging_rows` has the rows of the hanging nodes alone.
- `AMRHierarchy.accumulate_halos` and `CompositeNodes.from_patches` find their index arrays for all patches at once and run on
  one rank without a loop over the patches, with the same values bit for bit. On a quadtree of 3438 patches the first call after a
  regrid takes 48 instead of 298 ms and 33 instead of 139 ms, later calls 1.2 instead of 9.5 ms and 0.4 instead of 12.8 ms.
  `CompositeNodes.nodes_of_patches` looks up the patches of one level and shape together. `from_patches` raises when patches were
  added since the nodes were numbered.
- `AMRHierarchy.save` with an h5py built for MPI writes the description of the patches once, on rank 0, before the ranks open the
  file together; it wrote it twice, first into a trial file and then on every rank. A full disk at that
  point raises on every rank and no longer ends the job. The arrays of the description come from NumPy and not from a loop over
  the patches per field, with every h5py.
- `Field` has a mesh instead of being a grid: `Field(UniformMesh(ndim, lower_bound, ...), num_components=3)`, and
  `field.mesh.grid_spacing`, `field.mesh.get_grid_points()`, `field.mesh.block_grid()`, `field.mesh.comm`, ... for what was on the field.
  `Field.on_grid` and `Field.from_array` take the same arguments as before. `Field.set_node_cuts` gives the field a new mesh.
- Every operation on fields checks that their meshes are equal and names the difference: arithmetic between fields with other bounds or periodic
  axes raises, where it went through before. Bounds are equal within 1e-6 of the side length, no longer within an absolute 1e-8.
- `Field.gradient` of a split field exchanges one layer of halo nodes instead of gathering the whole field on every rank, with the
  same bits. `gradient` and `magnitude` of a float32 field are float32.
- NumPy ufuncs broadcast a scalar field over a vector field, as the operators do.
- `Field.deposit_density` and `node_volumes` also exchange the halo nodes of an undivided periodic grid that has them; the charge in
  them was lost.
- `CellOperator(backend="auto")` counts the iterations of the compiled multigrid for each coefficient and goes on with the LU
  once its setup would have been paid for, on one rank and on several; at a new coefficient it goes back if the last one had too few solves for that.
  Before, it stayed with the multigrid on one rank and, on several, with the LU from the first solve of more than 11 iterations on.
- `backend="auto"` of `NodalPoisson` takes the FFT with its body correction for every uniform box with bodies of more than
  `AUTO_LU_UNKNOWNS` (2000) unknowns. It took the multigrid below 65,536 unknowns, which is 6 to 30 times slower: 256 x 256
  cells with two electrodes 14.0 against 2.6 ms per solve. `CAPACITANCE_MIN_UNKNOWNS` is gone;
  `CAPACITANCE_MAX_ROWS_PER_ROOT` limits the corrected rows on small boxes.
- `CellOperator` solves operators whose diagonal a negative reaction cancels (-40000 on 100 x 100 cells with no flux on one
  side), which `"auto"` called singular ("neither diffusion nor reaction"). `backend="multigrid"` refuses them with the reason.
- The LU of `CellOperator` (without cut cells) refuses a negative reaction that is minus an eigenvalue of the diffusion (`ValueError`, from an
  estimate of the condition number at each factorization), where it returned values of 1e9 and more.
- The LU of `CellOperator` (without cut cells) orders with `COLAMD` where a negative reaction takes more than 1 % of a diagonal:
  setup and first solve at -40000 on 100 x 100 cells take 0.03 instead of 7 s and the factors 0.8 instead of 30 million entries.
- `CellOperator` with `"auto"` on one rank takes the LU up to 700000 unknowns in 1D and 2D and 20000 in 3D (4096 before)
  where the compiled multigrid does not fit: bodies, a varying reaction, off-centre or several patches. With a
  varying reaction on 500 x 500 cells a solve takes 32 instead of 470 ms and the setup with the first solve 0.74 instead of 1.08 s.
  Above 4096 unknowns the factorization is made by the first solve. A CuPy source is solved by the multigrid on the device above 4096 unknowns, as before.
  For a source with NaN the LU returns NaN, where the multigrid raised an error.
- The LU of `CellOperator` solves a real source once, not a second time for an imaginary part of zeros: half the time.
- The compiled multigrid of `CellOperator` solves its coarsest level with a banded factorization where that level has more
  than 16 cells per axis (a base size like 100, 180 or 228, which can be halved only twice), instead of a dense inverse. On
  228 x 228 cells a solve takes 4.6 instead of 65 ms and the setup with the first solve 0.01 instead of 2.1 s; the LU takes 7.8 ms.
  Sizes that end at 16 or less, such as 128, 240 or 512, keep their results bit for bit, and so do negative reactions up to 64. On several ranks `"auto"` takes the
  multigrid at these sizes too, and the limit `AUTO_DENSE_ENTRIES` is gone.
- `CellOperator` on several ranks solves with the compiled multigrid on rank 0 and sends the solution to the others, where
  every rank had solved with its own LU: on one centred `n x n` patch per level with constant conditions and reaction and
  without bodies, with `backend="multigrid"` (refused before) and with `"auto"` above `AUTO_LU_UNKNOWNS_ON_RANKS` cells. With
  0.66 million cells on three levels a solve on 2 ranks with 4 threads each takes 75 instead of 165 ms and the setup with
  the first solve 0.3 instead of 4.8 s. Building the operator and `solve` are collective there: every rank calls them, and the source of rank 0 counts.
  The solution meets the multigrid's tolerance (1e-10) instead of the LU's rounding. More ranks do not make it faster.
- The tutorials are in one folder per topic (`tutorials/solvers/`, `tutorials/markers/`, ...), which are the categories of the
  docs' Examples, and the home page starts with films of the showcase. The addresses of the pages are the same.
- CI: a pull request into `devel` runs the tests not marked `slow` on Python 3.13, the MPI tests on two ranks, the tests that
  start `mpirun` on one number of ranks if it touches the solvers or the mesh, and only the notebooks it changes. All tests
  run every night on `devel` and on pull requests into `main`. A failure of the nightly run opens an issue.
- CI: the tests of a pull request into `devel` are split over three jobs that keep the compiled kernels,
  built for any processor with AVX2. The mesh tests under MPI run in one `mpirun` per number of ranks, not one per file.
- CI: a push to `devel` runs only the notebooks that changed and shows the last outputs of the others; all of them run every
  night.
- The file of `AMRHierarchy.save` holds one dataset per field (`fields/<name>`, with the start of every
  patch in `offsets/<name>`), not one per patch and field. With five fields on
  4160 patches of 8 x 8 cells a save takes 0.055 s instead of 0.89 s and a load 0.33 s instead of 1.4 s.
  The version of the format is 2; files of version 1 are refused. The ranks send rank 0 runs of 4 MB
  instead of one patch at a time.
- `NodalPoisson` with `"distributed-multigrid"` (the choice of `"auto"` on several ranks, and on one for refined meshes above
  `AUTO_LU_UNKNOWNS`) uses the threads of each rank also with its default smoother, whose products ran on one thread. A solve
  of 0.86 million nodes on three levels takes, on 2 ranks with 4 threads each, 175 instead of 405 ms in 3D and 120 instead of
  298 in 2D; on one rank with 4 threads 202 instead of 573 and 143 instead of 489; with one thread it is 1.6 to 1.9 times
  faster. The V-cycle runs in single precision, or in double for nearly singular operators and extreme diagonals; iterations
  and errors stay the same. On the smallest meshes (2700 nodes on 2 ranks) a solve is 0.05 to 0.07 ms (4 to 6 %) slower.
- `AMRHierarchy.load` names the file when it is cut short or its header is damaged.
- Halo fills and restrictions of host fields on one rank are faster, with the same values up to round-off. A fill of
  48³ cells with two finer levels takes 136 instead of 264 µs on 4 threads and 381 instead of 477 on one, of its nodes 152
  instead of 612 and 361 instead of 1141; the restriction in 2D takes 12 instead of 48 µs (256² cells) and 10 instead of 89
  (nodes) on 4 threads. The restriction finds the patches that lie over each other once per mesh, which makes the first
  call 40 to 60 µs longer. After 20 fills of a mesh its schedule is brought into a shorter form, which takes 0.5 to 3 ms once.
- `regrid` of 2D cell-centered float64 fields is faster on large meshes, with the same patches and the same bits: with
  4320 patches on 11 levels it takes 51 instead of 220 ms with the field on an RTX PRO 4000. The
  clustering keeps masks of the part of a level around its tags instead of the whole level (tags in opposite corners still
  need all of it), and the move of the fields finds the patches over a new one without comparing all pairs.
- The compiled solver behind `CellOperator(backend="multigrid")` on nested 2D patches makes fewer passes over the
  memory: a solve with 655 360 cells takes 74 instead of 104 ms on 4 threads and 138 instead of 181 on one. On a mesh of
  5760 cells it is 8 to 10 % (0.07 ms) slower. The arithmetic is the same up to rounding, which can move the end of the
  iterations by one.
- `NodalPoisson` with `MultigridBackend(smoother="gauss-seidel")` solves faster on the host, and `CellOperator` with
  `CellMultigridBackend(smoother="gauss-seidel")` uses the same cycle: the matrices of the
  V-cycle have 4-byte columns and single-precision values, and the conjugate gradients run in a compiled kernel on the
  same threads. The iterations and the solution stay the same. Double values are kept for a diagonal outside 1e-30 to 1e30
  and with bodies that leave coarse nodes without a fine one. On several threads the sums of the conjugate gradients
  round differently for each number of threads. The default smoother uses the same kernel for the conjugate gradients, on
  one thread, and takes the same time as before. The cycle of the conjugate gradients also has single-precision
  vectors: with 0.75 million nodes in 3D the solve takes 237 instead of 270 ms on 4 threads, with the same iterations.
  Double vectors are kept where the coefficient jumps by more than about 10 to 50, on r-z meshes that reach the axis, for
  a nearly singular operator, with bodies (GMRES), on the GPU and in `CellOperator`.
- `NodalPoisson` refuses a coefficient that is not positive (a tensor that is not positive definite), not finite or
  complex, and checks the symmetry of a tensor relative to its size, also for entries as small as a permittivity.
- `accumulate_halos` on the GPU with several ranks adds the copies of a node on the device and sends
  only the values owned by other ranks. It copied every moving node through the host, with
  its patch and node numbers, at each call.
  On one rank it does the same, instead of a loop over the patches.
- The CUDA versions of `cell_keys`, `owner_masks` and `owner_points` (`cell_key`, `owner_mask`, `owner`)
  divide only next to a lattice plane, with the same result. The `finest_spacing` argument of these kernels
  holds the inverse spacings after the spacings; the host versions read only the spacings.
- `CellOperator.solve` takes a CuPy source and gives a CuPy solution; before, it raised. The multigrid solves it on
  the GPU, by CG or a GMRES of its own, also in 1D and 3D, with bodies and with several patches: 0.66 million cells in
  2D take 21 ms on an RTX PRO 4000. The first such solve assembles the operator on the host. The other backends,
  complex values and cut cells are solved on the host, with copies.
- `NodalPoisson(backend="multigrid")` runs its default V-cycle (Chebyshev smoothing) on the GPU for a CuPy source,
  with the new kernels `csr_chebyshev` and `csr_combine`; before, every iteration cycled on the host. A solve
  with 0.65 million unknowns in 2D takes 15 instead of 670 ms on an RTX PRO 4000, with 0.69 million in 3D 21 instead of 970.
- `gradient_tags` and `regrid` of 2D cell-centered float64 fields on the GPU take the compiled path of host fields: each
  field is copied to the host as a whole and the new one back, instead of patch by patch. A regrid of 11 patches on 5
  levels takes 0.19 instead of 6.5 ms on an RTX PRO 4000. `regrid` also takes its `tags`, `cost` and `forbid` as CuPy
  arrays, which raised.
- The halo fill and the restriction (per level) of float64 fields on the GPU are one kernel launch each on one
  rank, instead of six: 20 to 26 µs per call on an RTX PRO 4000 instead of 39 to 63.
- `AMRHierarchy.deposit` and `interpolate` at the linear degree take markers on the GPU in one CUDA
  kernel call, as on the host, and on one rank they do not wait for the device: 4 to 12 times as fast
  for 1 to 4 million markers. The `spacing` argument of the kernels `scatter_patches_*` and
  `gather_patches_*` holds the inverse spacings after the spacings, which the CUDA versions multiply with.
- The halo fill and the restriction on the GPU make their stencils and weights once instead of at
  every call, and sum the samples of a point in one reduction instead of a matrix product.
- The setup of a `CellOperator` on many patches is about three times as fast (860 to 250 ms
  on 4949 patches over a 256 x 256 base): the leaf cells are found level by level instead of patch
  against patch.
- `CompositeCells.faces(axis)` lists the faces by plane and position along the face; in 2D they
  were ordered by the numbers of their cells within a plane.
- The compiled cell solver's assembly and V-cycle loops vectorise: the build of a 2D
  `CellOperator` with 655 360 cells takes about 27 % less time.
- The compiled cell solver behind `CellOperator(backend="multigrid")` and its kernels run on all
  OpenMP threads (`OMP_NUM_THREADS`) on levels of at least 16384 cells. The iteration counts and
  the tolerance hold at every thread count; the solution differs by round-off between them.
- The setup of `NodalPoisson` with `"distributed-multigrid"` or `"auto"` on several ranks is
  distributed: a rank numbers the nodes of its own patches (`DistributedNodes`, before only with
  `"petsc"`) and finds its part of every split multigrid level from the patch boxes. The
  nodes of `solver.nodes` are then numbered rank by rank; pass `nodes=CompositeNodes(hierarchy)`
  for the numbering of the whole mesh on every rank. `set_coefficient` works on several ranks, with
  a value per leaf cell of the rank's `solver.nodes`, and an error on one rank during the setup
  is raised on all. `solve("rho", "phi")` reads the field from the rank's own patches.
  `DistributedNodes.deposit`, `deposit_owned`, `fetch`, `node_sum`, `evaluation` and `reduction`
  work from the rank's part too, without the whole numbering, and are collective: on that 3D
  mesh with 64^3 base cells the first `deposit_owned` and `fetch` on 4 ranks add 49 MB to the
  peak memory of a rank, before 419 MB. A wrong node number on one rank is raised on all.
  On a 3-level 3D mesh of 0.75 million nodes (64^3 base) the largest peak memory of one rank falls
  from 861 to 529 MB on 4 ranks and from 1209 to 913 MB on 2, and the build takes 1.8 instead of
  2.2 s on 4 ranks; with 3.2 million nodes on 4 ranks 1.7 instead of 3.3 GB and 14 instead of 23 s.
  With thousands of small patches the build takes about as long as with the whole numbering, and the
  first `solve("rho", "phi")` after a new layout no longer grows with the square of the patches.
- The compiled halo exchange and restriction kernels run on all OpenMP threads
  (`OMP_NUM_THREADS`) from about 10,000 values on, with the same values to the last bit at every
  thread count. Smaller ones stay on one thread.
  On one thread the restriction of large meshes takes 25 to 70 % less time; that of a few small
  patches takes no longer than before.
- `scatter_rows_3d`, the one-component 3D deposit of `LINEAR` on the host, is C++ instead of C, at
  the same speed; its Pyccel version is gone and the NumPy one runs without a compiler. A marker
  with a value at a NaN position gives NaN on nodes of the grid, as in `scatter_linear_3d`, where it
  went to the last node.
- The eight remaining C host kernels (`cell_keys`, `deposit_nodes`, `diagonal_solve`, `locate_points`,
  `owner_masks`, `owner_points`, `scatter_linear_1d`, `scatter_rows_2d`) are C++, with the same results to the
  last bit.
- The multigrid of `CellOperator` coarsens the base level down to 1000 instead of 65536 cells by default (`coarsest_unknowns`).
  The LU of a 3D base level took nearly all of the first solve: with 90112 cells that one takes 0.45 instead of 23 s, the next 0.44
  instead of 1.5 s. 2D solves with smooth coefficients keep their structured multigrid.
- `NodalPoisson(backend="auto")` takes the matrix-free stencil multigrid on one rank of a refined
  Cartesian mesh instead of the distributed multigrid, above the LU's size. On a 192 x 192 base
  with one refined patch (44,257 nodes, 4 threads) the setup falls from 0.122 to 0.0115 s
  (10.6 times) and a solve from 6.2 to 4.0 ms; on a 32 x 32 x 32 base with one refined patch
  (40,121 nodes) the setup falls from 0.138 to 0.0166 s (8.3 times) and a solve from 6.5 to
  5.5 ms (median of 5 alternating rounds).

### Removed

- The Metal kernels: `patchwork.kernels.catalog.metal_kernel`, `METAL_KERNEL_NAMES`, the `*_metal.py` modules and the
  `metal` extra. `Field.scatter` and `CompositeNodes.deposit` no longer look at `cunumpy.kernels.use_metal()`: float32
  markers on Apple-silicon Macs are deposited by the C++ kernels, as on other CPUs.

### Fixed

- The table-map inverse starts Newton's method from an interior table sample, so points near the degenerate corners of the core disc and tokamak invert back instead of stalling at a corner where the Jacobian vanishes.
- `Extruded`, `Torus` and `Shaped` of a map that leaves out its bounds, periodic axes or kinks have those of the unit box.
- `PolarPoisson.solve(source)` with a natural wall refused neutral sources with a jump or a narrow peak, such as a uniform beam
  less its mean. The net charge is now taken on finer points, with a bound of its error at jumps (`PolarIntegrals.net_charge`).
  A net charge above about 2 % of the absolute one is still refused (a few percent on the coarsest meshes), and so is a source that
  the mesh does not resolve; the messages say what to do.
- `curve_ranks` (`placement="morton"` and `"hilbert"`) no longer leaves the rest of the curve to the last rank, which on
  512 ranks held up to 3.3 times the mean number of cells. Every rank now takes an equal share of what is left.
- Kernels built without OpenMP (Apple clang on macOS) skipped their loops when more than one thread was asked for: the multigrid of
  `NodalPoisson` returned a wrong potential without an error, or did not converge. They now run on one thread.
- The halo fill gives the same bits at every number of threads also with GCC 15 for Haswell and Sapphire Rapids processors,
  where the last bit of an interpolated value depended on which thread computed it.
- `NodalPoisson(coefficient=...)` with `backend="fft"`, and with `"auto"` on a uniform 2D or 3D box, solved without the coefficient: the
  potential was wrong by its size. The FFT now takes a coefficient that is one number everywhere and refuses any other, for which `"auto"` takes the LU or the multigrid.
- `NodalPoisson` with a body and only two unknowns raised `unexpected array size` with the LU.
- `CellOperator` with `backend="auto"` solves strongly indefinite operators (a large negative reaction, such as -1000 on 100 x 100
  cells): once its multigrid does not converge it goes on with the LU, also for CuPy sources, where it raised. A source with NaN
  or infinity still raises and no longer replaces the compiled solver on one rank.
- `BlockFFTBackend` solves a 3D grid with fewer than two nodes per rank along the axis of its lines, where the blocks' own cut
  of that axis has them: 65 x 64 x 64 nodes were refused from 33 ranks on. `refuses` takes the blocks' process grid (`grid`).
- `CellOperator` with no flux on all sides and a tiny reaction (1e-6 on 96 x 96 cells) stopped with `Singular matrix` when it
  took the compiled multigrid. It goes on with the general one.
- `CompositeNodes.deposit` on 3D meshes takes the first points of an array with more columns than charges, as documented and as in
  1D and 2D. Its C++ version read the y and z of other points there, so the charge went to wrong nodes (since #191, unreleased).
- `CellOperator(backend="multigrid")` on nested 2D patches needs at most 11 iterations with no flux on some or all sides (160 x 160 cells, 3
  levels, a reaction of 1), not 19 to 60; without a fixed side a small reaction still takes more, 15 at 1e-4. The cause: the correction of the coarser levels was mirrored at every side as for a fixed value. A solve also
  ends where rounding stops the residual above the tolerance, as in the general multigrid. It used to go on to 60 iterations
  and then solve again with the general one; with 3 levels of 512 x 512 cells such a solve takes 0.10 s instead of 0.87 s.
- `AMRHierarchy.to_xarray`, `Patch.local_cell_centers` and the other coordinates of a patch compute only the nodes of the patch: they built
  all nodes of its level, which for 30 nested levels are more than fit in memory.
- `CellMultigridBackend(smoothing_steps=0)` on nested 2D patches starts each cycle at zero, not at what the last one
  left; and the NumPy version of the solver kernel takes the arithmetic mean at coarse-fine faces when asked to.
- A solve with `MultigridBackend(smoother="gauss-seidel")` on several threads in a process forked from Python waited forever if the parent had solved before.
  It now runs on one thread there.
- The halo fill of nodes, faces and edges on the GPU left it open which copy a shared halo node kept where several
  patches write it. Now the last one counts, as on the host. Only patches that disagreed at a node gave a different value.
  On several ranks the copies within a rank still have no fixed order on the GPU.
- `CompositeNodes.deposit(..., logical=True)` takes float32 points on a mapped hierarchy: they reached the host kernel
  unconverted, which raised a `TypeError`.
- The lumped masses and `NodalPoisson(mass="lumped")` converge at second order on `CoreDiscMap`, `TokamakMap` and any
  map with `kinks`. A cell corner on a kink took the Jacobian of one side for the cells of both, which made it first order.
- Options of the solvers inside a PETSc preconditioner (`PetscBackend(options={"pc_type": "asm", "sub_pc_type": "lu"})`)
  take effect; they were deleted before PETSc read them.
- The PETSc backend checks the true residual of its solution. With a strongly anisotropic coefficient its fallback
  solver could stop at a wrong solution whose preconditioned residual was small, and return it.
  Where the true residual is too large it goes on from the solution it has, before the fallback solver.
- `CompositeCells.locate` finds the cells of physical points on a mapped hierarchy with a periodic angle;
  it gave -1 for about half of them. Single-precision points on a wall of a mapped hierarchy are inside.
- `AMRHierarchy.deposit` and `interpolate` choose the cell of a marker by the rule of `locate` and `owner`, to the
  last bit. A marker on the upper wall keeps its charge for every mesh size (49 or 98 cells on [0, 1] lost it), and
  one within round-off of a face of blocks or refinement levels gives the same nodal values on any number of
  ranks; some mesh sizes gave the error "markers must be on the rank that owns them".
- A refined mesh without periodic axes can be used on a GPU on several ranks: allocating a field
  raised a `TypeError` when the schedule of its restriction was built.
- `accumulate_halos` works when the active backend is not the one the fields were made with.
- The Pyccel versions of `scatter_patches_3d` and `gather_patches_3d` take a marker on the wall of a gap
  into the cell across it, as the other versions do; they left it out.
- `AMRHierarchy.wrap` and `wrapped` return positions in `[lower, upper)` in the type of the points, on the
  same side of a periodic seam as `locate`: a position just below the lower face was stored as the upper
  one, and float32 positions several periods outside could land in another patch than the one located.
- `ColellaMap` and `CoreDiscMap` invert every point on its own: the result no longer depends on the other
  points of the call. A point outside the circle of a `CoreDiscMap` or `TokamakMap` is found outside the domain.
- `AMRHierarchy.save` with an MPI build of h5py: an error on one rank while the file is written
  prints its message and ends the job with `comm.Abort`, instead of leaving the ranks waiting for
  each other in HDF5. An older file of this name stays. With the ordinary h5py an error inside a
  gather to rank 0 ends the job too, and a partial file that cannot be removed no longer leaves
  the ranks waiting.
- `NodalPoisson` with `"distributed-multigrid"` and the Chebyshev smoother kept smoothing with
  the old operator after a new reaction or coefficient that left the sparsity as it was.
- `NodalPoisson.rebuild` with `"distributed-multigrid"` on an unchanged layout shared the levels
  with the old solver, whose operator then changed with the new one's.
- `"distributed-multigrid"` no longer fails where a rank has no unknowns on a coarse level, also
  if it has ghosts there.
- `"distributed-multigrid"` solves again after a source with a NaN; every later solve failed.
- `"distributed-multigrid"` no longer hangs in a process forked after a solve on several threads.
- `NodalPoisson.rebuild` with new conditions keeps a reaction or coefficient array that was set on
  a distributed solver (`"petsc"`) in the numbering of its nodes.
- An invalid `pinned`, reaction or condition on one rank is raised on all ranks of a distributed
  solve; the others waited for ever.
- `AMRHierarchy.attrs` keeps strings of any length in a file; those above 15,000 characters were
  refused.
- The geometric multigrid of `NodalPoisson` (serial and distributed) no longer fails with
  "Factor is exactly singular" or takes hundreds of iterations for some embedded bodies. Coarse
  nodes inside a body could reach the same single free fine node, so the coarse operator was
  singular although the operator itself is not (about 4 % of random 16 x 16 meshes with one or
  two discs).
- `NodalPoisson.rebuild` and `CellOperator.rebuild` raise when a coefficient, diffusion or
  reaction array of the old layout is not given again on a changed one: an array of the same
  length was applied to the wrong cells.
- `CellOperator` with the multigrid or `"auto"` backend solves large jumps of the diffusion
  (up to 1e8 with Dirichlet walls), a partly zero diffusion and sources and coefficients of any size again on
  nested 2D meshes: where the compiled solver does not converge in 60 iterations, the general
  multigrid takes over. That one also ends where rounding keeps the residual above the tolerance,
  as an LU does, instead of raising.
- `CellOperator.solve` and `apply` on nested 2D meshes no longer drop the imaginary part of a
  complex source or field.
- `CellOperator.set_reaction` and `set_conditions` on nested 2D meshes take what the constructor
  takes (complex or varying values, bodies), and a change that is refused leaves the operator as
  it was.
- `scatter_rows_2d`, `scatter_rows_3d`, `scatter_linear_1d`, `deposit_nodes` and the C++ versions of
  `scatter_patches_*` and `gather_patches_*` lost the markers of the threads they did not get when
  OpenMP gave them fewer than `omp_get_max_threads()` (`OMP_THREAD_LIMIT`, `OMP_DYNAMIC`).
- The Pyccel versions of 31 deposits and gathers (linear, quadratic, spline and edge forms, paths,
  lines and composite nodes), which run for strided arrays, had the same fault.
- The NumPy versions of the linear kernels take an axis of one node, and a position beyond 2^63
  cells or at infinity on a bounded axis is on the face it is beyond.
- `Field.set_field_data` stored data of the whole grid shifted by the halo when a rank's block
  with its halo nodes has the shape of the whole grid (3 nodes and 2 halo nodes on a grid of 5).

## [0.3.0] - 2026-12-25

### Added

- `Line.graded_toward(lower, upper, cells, wall=...)`: the line of `cells` cells whose sizes
  grow from `wall` at one or both walls, geometrically or along a tanh, with no two neighbours
  further apart than `max_ratio`; `Line.from_tags(line, tags)` splits the tagged cells of a
  line and grades around them within the same bound.
- `exchange_halos` and `restrict` scale across MPI ranks with sparse, plan-cached
  communication: the halo exchange packs only the rows this rank reads or writes, uses a
  cached local halo-copy plan, copies the local same-level halos before one blocking
  `Alltoallv`, and groups interpolation rows that share one coarse stencil so each stencil
  is loaded once; the flat transfer copies index runs with AVX2 and prefetches upcoming
  destinations. Restrictions compute local means in a structured kernel (or a uniform row kernel for
  general schedules) and gather means to each coarse owner with one collective. Per-rank
  schedules, plans, grouped rows and local copy plans are reused until a patch changes; large
  partner messages are split into chunked `Alltoallv` calls (including the one-owner `Gatherv`
  path), every transport execution records sent/received bytes, messages and collective count
  in the `patchwork.mpi_transport` profile region and on the plan, and the compiled fast paths
  fall back to the row kernels when unavailable or for other centerings and dtypes. The fast
  schedule geometry keeps a patch's own shared nodes untouched for node/face/edge centerings.
- `exchange_halos` and `restrict` use one compiled flat-buffer kernel per call on a rank
  (`fast_halo_apply`, `fast_restrict`, with `fast_schedules`/`fast_schedule_sizes` for the
  geometry rows and capacities) for whole-domain schedules, including a direct restriction
  fast path; the Python/NumPy rows and fallback kernels give the same values to round-off.
- Solver setup reuse on the same mesh: `CellOperator.set_diffusion`/`set_reaction` and
  `NodalPoisson.set_coefficient`/`set_reaction` keep the numbering, sparsity pattern and the
  geometric multigrid spaces (the multigrid operators are recomputed on those spaces so a
  high-contrast coefficient change still solves like a fresh solver); LU backends keep their
  factors (`LaggedLU` while a GMRES solve reaches `LAG_RTOL` within `LAG_MAX_ITERATIONS` = 10
  iterations and refactorize otherwise; `CellOperator`'s `reuse_factorization` defect
  correction keeps them while the residual falls tenfold and converges within
  `MAX_REUSE_ITERATIONS` = 8 iterations, else factorizes again). `set_conditions` updates the
  right-hand side for value changes; a face condition kind change or new embedded bodies
  invalidates the pattern/fixed rows and rebuilds the solver.
  `solver_setups`, `solver_updates`, `condition_updates` and `cache_invalidations` count fresh
  setups, reused updates, value-only updates and invalidations; `close()` evicts the cached
  solver state (a later solve sets it up again, host or device) and `rebuild(hierarchy)`
  builds a solver for a new hierarchy, reusing the whole setup when the patch layout is
  unchanged (with independent copies of conditions, values and solver containers, so the
  rebuilt and original solvers do not share mutable state) and keeping the configuration
  (diffusion, reaction, conditions, bodies, ...) when it changed. One solver is kept per
  `CellOperator`/`NodalPoisson`; the old solver's state is released on `rebuild` and `close`.
  Any change of patches, levels, bounds, periodic axes, metric (including map parameters
  changed in place) or graded axes raises `ValueError` instead of using stale numbering
  (`solvers/reuse.py`).
  `stiffness_blocks` uses a fast diagonal path for lumped isotropic coefficients (15x faster on
  a 40k-cell patch hierarchy); `NodalPoisson.set_coefficient` falls from 0.15-0.22x to
  0.05-0.08x of a fresh setup with LU, and multigrid updates reuse the V-cycle bounds and are
  about 2-3x faster. Tutorial 18 shows the reuse.
- `CellOperator(backend=...)`: `"auto"` (the default) takes the direct LU when the operator
  has at most `AUTO_LU_UNKNOWNS` unknowns and `CellMultigrid` (bilinear cell-centred
  coarsening over the hierarchy, Galerkin coarse operators, Chebyshev--Jacobi smoothing, CG
  or GMRES, no LU factorization) above it; `"lu"` keeps the old path bit for bit,
  `"multigrid"`, `"amg"` (`AMGBackend`) and `"petsc"` (`PetscBackend`) are the iterative
  choices. Complex reactions fall back to the LU; mapped hierarchies take the LU and more
  than one rank refuses the iterative backends. `set_diffusion`, `set_reaction` and
  `set_conditions` work with the iterative path, and `bench_solve.py` passes `--backend` to
  `CellOperator`.
- Fields and their compiled kernels moved into patchwork from the former mpifield package:
  `patchwork.fields` holds `Field`, `Weighting` (`LINEAR`, `QUADRATIC`, `CUBIC`), `EdgeWeighting`
  (`WHITNEY`, `QUADRATIC_EDGES`, `CUBIC_EDGES`), `Splines`/`splines(p)`, `bsplines`, `BlockGrid`,
  `Bounds`, `LineGrid`, `FaceField`, `axial_potential` and `electric_field_from_potential`, and
  all their public names are exported from `patchwork`; the kernels, shared headers and catalog
  are in `patchwork.kernels`. Pyccel (not on Pyodide) and xarray are now core dependencies, and
  the field tests, examples, tutorials and docs pages are part of patchwork; the old `mpifield`
  package is no longer a dependency.
- `AMRHierarchy.cell_key`: the patch-and-cell key of every marker in one compiled
  `cell_keys` call (C, Pyccel, NumPy fallback and CUDA): the finest patch's index and the
  finest-lattice cell after the periodic wrap, packed into one int64 (`-1` outside the
  domain, in a gap or non-finite). It matches `locate` and the benchmark's old Python
  key, and drives sorting markers by cell. A hierarchy whose keys would exceed int64
  raises `OverflowError` before building its block map.
- `AMRHierarchy.owner_mask(x, y, name=..., rank=...)`: the bool mask of markers whose
  `owner` is `rank` (default this rank), in one compiled `owner_masks` call: a map of every
  field block's owner on the finest lattice and a vectorized int32 C kernel on uniform
  non-periodic 2D/3D grids, with Pyccel, NumPy and CUDA versions. `owner` itself now runs a
  compiled `owner_points` kernel from the same block map; both fall back to the general
  path on mapped, cylindrical, graded and replicated fields. `benchmarks/amrex` uses the
  mask for the B7 marker migration owner test, where the compiled map replaces the Python
  `np.where`/comparison scan.
- `AMRHierarchy.interpolate` gathers the linear field at all markers and patches in one
  compiled call (`patchwork.kernels.gather_patches_1d`, `_2d` or `_3d`), the transpose of
  the fused deposit: same finest-lattice patch map and flat node blocks, one pass after
  `exchange_halos`, exact transpose to round-off, with the Pyccel/NumPy fallback and the
  existing per-patch path for higher splines, device arrays and measured `times`. Every
  finite position matches the existing per-patch path; non-finite positions gather zero.

- `patchwork.time.TimeStepper` and `patchwork.time.AmrLevel`: an AMR time-stepping driver without
  physics, matching AMReX's `Amr`/`AmrLevel` loop. A user callback `advance(level, dt)` takes the
  fields and step on each level; the driver fills each level's halos at its time from the level
  below interpolated bilinearly in space and linearly in time between old and new coarse states
  (`fill_patch`), subcycles finer levels with an integer `ratio` (`subcycle=False` advances all
  levels with the same `dt`), calls `FluxRegister.reflux` after the finer levels catch up, and
  supports a regrid hook at level-0 steps (and `regrid` between synchronized steps). It works on
  1D/2D/3D, periodic and notched domains, cylindrical and mapped hierarchies, multiple fields,
  node- and cell-centered fields, and raises on every rank when a callback fails. Tutorial 23;
  `benchmarks/time/` compares the driver's final field and step table with an AMReX `AmrLevel`
  subcycling run and measures its overhead against the hand-written loop (`tests/unit/test_time.py`,
  also under `mpirun`).
- `CutCellGeometry` (`spaces/cut_cells.py`) and `EmbeddedBody` (`mesh/embedded.py`):
  embedded bodies on the leaf cells of a Cartesian hierarchy from simgeometry shapes
  (`from_simgeometry`), signed level-set callbacks (`implicit_body`) or Boolean membership
  callbacks (`membership_body`), selected by `embedded_body`. Per leaf cell: fluid volume
  fraction and volume, fluid centroid, outward body normal on cut cells and fluid/body
  marker membership; per internal and boundary face: fluid aperture, open area and open-area
  centroid; `cut_faces` lists the partly covered faces. `measure_boxes` integrates the body
  over arbitrary axis-aligned boxes by Gauss-Legendre quadrature plus exact line roots, exact
  for grid-aligned shapes and second-order or better for curved boundaries; works across
  coarse-fine faces, periodic axes and `base_boxes` domains. `box_surface_measures` and
  `box_surface_quadrature` give the body-interface area, first moment and surface samples;
  `CutCellGeometry` exposes them per leaf cell as `interface_area`, `interface_centroid`,
  `interface_vector` and the `interface_sample_*` arrays. Mapped and cylindrical
  hierarchies are refused with a message. Tests in `src/patchwork/tests/unit/test_embedded.py`;
  Tutorial 23.
- `CutCellOperator` (`solvers/cut_cell_operator.py`): `-div(a grad u) + c u = f` on the
  fluid leaf cells of a Cartesian hierarchy, built on `CutCellGeometry`. Conservative
  face fluxes with least-squares gradient corrections give second order on curved cut
  cells (2D disc L2 order 1.9–2.1, max 1.6–1.8; 3D sphere L2 order 1.81–1.87, max 1.7–2.1)
  and on coarse-fine cut edges; Dirichlet and Neumann conditions on the embedded boundary
  and domain faces, including bodies touching the domain boundary and corner, multiple
  bodies (last listed condition wins on overlap), disconnected fluid regions and periodic
  seams. Sliver cut cells (volume fraction <= `min_fraction`, including 1e-6..1e-12) are
  merged conservatively into their best-connected neighbour (`redistribution="merge"`),
  with bounded condition numbers and round-off conservation; `redistribution="none"` keeps
  the raw operator. Variable real diffusion (with abrupt-jump resistance/harmonic face
  means), complex reaction and complex values fall back to complex LU;
  `coarse_fine="symmetric"` assembles a symmetric matrix for energy checks. 1D/2D/3D
  supported; mapped/cylindrical hierarchies and disconnected fluid pieces within one cell
  are refused. Tests in `src/patchwork/tests/unit/test_cut_cell_operator.py`; Tutorial 24.
- Cut-cell solvers and markers (stream C step 6.3): `CutCellOperator` takes `backend=`
  (`"lu"`, `"gmres"`/`"iterative"`, `"petsc"`, `"amg"`/`"multigrid"` via PETSc GAMG,
  `"auto"`, `"distributed"` row-split GMRES), `rtol`, `maxiter`, `solver_info` and
  `backend_used`; PETSc/pyamg absence and complex matrices fall back to GMRES, and a
  distributed solve works on 1-4 ranks including a rank with zero rows. `EmbeddedFloating`
  conductors add one unknown each with the body flux row equal to their `source` (zero for
  an isolated body); `EmbeddedDirichlet`/`EmbeddedNeumann` are accepted on the cut boundary.
  `CellOperator(cut_cells=, cut_boundary=, ...)` delegates `solve`/`apply`/`gradient`/
  `curl`/`set_conditions`/`set_diffusion`/`set_reaction`/`floating_values` to the cut-cell
  operator; `NodalPoisson(cut_cells=, cut_boundary=)` handles Dirichlet/Neumann embedded
  bodies on the geometry's body (floating, callable body values and mapped/cylindrical
  hierarchies are refused). `CutCellGeometry.deposit`/`gather` and
  `CompositeCells.deposit`/`gather(cut_cells=)` place marker charge only in fluid leaf
  cells with full Q0 weight, exact charge conservation and collective MPI summation.
  Mapped/cylindrical hierarchies and non-scalar components are refused. Tests in
  `src/patchwork/tests/unit/test_cut_cell_solvers.py` and `_mpi_cut_cell_job.py` (1-4
  ranks); Tutorial 25; AMReX EB comparison in `benchmarks/amrex/eb_cut_cells/RESULTS.md`.
- `Line`: a 1D mesh of sorted nodes, bounded or periodic (`period`), in any spacing.
  `CompositeNodes`, `CompositeEdges`, `CompositeCells`, `NodalPoisson` and `CellOperator` take it as
  a 1D hierarchy. `AMRHierarchy.line` gives the line of a 1D hierarchy's leaf nodes. Tutorial 22.
- Tutorials 18 to 21: the solver backends, floating conductors and bodies made of cells,
  `CellOperator` in r–z, and the flux register, each against an analytic solution.
- `AMRHierarchy.save` and `AMRHierarchy.load`: a hierarchy with its fields in one HDF5 file (the
  `hdf5` extra), for output and for a restart on any number of ranks, with the values exactly as
  saved. Every rank writes its blocks with an MPI build of h5py, rank 0 otherwise.
- `AMRHierarchy.to_xarray`: the fields of a level or of a patch as an `xarray.Dataset` (the
  `xarray` extra), with the physical positions on mapped hierarchies.
- `allocate_field` takes `units` and `long_name`, and `AMRHierarchy.attrs` holds free attributes
  (the time, the step), which `regrid`, `save` and `to_xarray` keep.
- `FluxRegister.update` takes several fields in one call (a list of names, with `fluxes(patch)`
  returning one tuple of face fluxes per field): the areas, volumes and coarse-fine faces of a
  patch are found once. The fields and records equal those of separate calls exactly. Six fields
  on 25 patches: 3.2 ms per step instead of 9.4 (one core).
- `DistributedMultigridBackend` (`backend="distributed-multigrid"`): the geometric multigrid of
  `MultigridBackend` with its rows split over the MPI ranks, without PETSc. The unknowns are split
  by recursive bisection into blocks of nearly equal size, whatever ranks the patches are on; the
  Gauss-Seidel sweeps exchange their ghosts after every colour, so a V-cycle is the serial one to
  round-off on any number of ranks; levels of at most `gathered_unknowns` unknowns run on every
  rank. Refined patches, bodies (GMRES), periodic and singular operators, `set_coefficient`,
  `set_reaction`, `update_reaction` and `solve_owned`. On the host, also with CuPy as
  the active backend.
  `benchmarks/scaling/bench_multigrid.py` times it.
- `coarser_hierarchies` halves a base level whose boxes fill the rectangle also when their bounds
  are odd (a grid split over ranks), so its multigrid coarsens as that of one box does.
- The split geometric multigrid scales further in 3D: its default smoother is Chebyshev in single
  precision (one ghost exchange per step instead of after every colour; `smoother="gauss-seidel"`
  keeps the serial V-cycle to round-off) with an FMG starting guess (`initial_guess="zero"` to
  disable), its rows are extracted without copying the sparse patterns, and its setup skips graph
  colouring for Chebyshev. `AutoBackend` (`backend="auto"`) now resolves by mesh size and rank count:
  direct FFT/LU on one rank, the split multigrid on refined meshes and on several ranks, with PETSc
  or pyamg only where geometric multigrid cannot go and a `reason` saying so; on CuPy arrays it
  solves on the host with a warning. `solve_owned` detects the solver's `solve_local` itself, so an
  `auto` backend resolved to LU/FFT works with it.
- `PetscBackend` / `DistributedMultigridBackend` solve only the owned rows prepared by
  `NodalPoisson`'s distributed numbering (`CompositeNodes.node_ranks`), and a rank with no unknowns
  still joins every collective.
- Kernels `csr_apply` and `csr_relax` (products with, and Gauss-Seidel over, some rows of a matrix).
- `FFTBackend` takes embedded bodies (Dirichlet or Neumann, 2D and 3D, one rank, a Dirichlet axis):
  `CapacitanceSolver` solves the box by FFT and corrects the rows next to the bodies by Woodbury's
  identity, two transforms and a dense solve of the corrected rows; the capacitance matrix comes
  from the box's Green's function by images (one FFT of the reflected box), without a
  factorization. `AutoBackend` takes it over the LU on boxes of at least `CAPACITANCE_MIN_UNKNOWNS`
  unknowns and at most `CAPACITANCE_MAX_ROWS` corrected rows: a 2D box with a disc,
  513^2 15 ms per solve against the LU's 32, 1025^2 83 against 140, setup 5 s against 10.
- `LUBackend` keeps its factors for a new operator of the same unknowns (`LaggedLU`): after
  `set_coefficient` or `set_reaction` the solves run GMRES on the new operator, right-preconditioned
  by the kept factors, to the direct solve's round-off, and factorize again only when that takes
  more than `LAG_MAX_ITERATIONS` iterations. A new coefficient per step (the direct implicit PIC
  step) on a 2D box, per step: 257^2 290 -> 125 ms, 513^2 1.5 -> 0.67 s.
- `BlockScatter`: the sum of per-cell blocks whose rows and columns stay, one `bincount` per call;
  `NodalPoisson` keeps one per mesh for its coefficient operator.
- `BlockFFTBackend` for `BlockPoisson`: a direct solve of a uniform grid split into blocks
  (`BlockFFT`), for a Cartesian box without bodies whose every axis is periodic or has one kind
  of condition on both faces, one of them Dirichlet. That axis is solved by tridiagonal lines,
  split over the ranks along it by the responses to the values beyond every rank's ends (one
  `Allgather` of two rows); the other axes are transformed: the real FFT on one periodic axis
  (half the data from then on), the complex FFT on the others, sine (Dirichlet) and cosine
  (Neumann) transforms. A split transformed axis is moved to a pencil and back by
  `mpiarray.RedistributePlan`; the line axis never moves. The lines run in the compiled
  `line_sweep` and `line_correct` kernels. On 129 x 128 x 128 nodes it takes 36, 24 and 14 ms per
  solve on 1, 2 and 4 ranks (2 x 1 x 2 blocks: two moves of half a block).
  `BlockFFTBackend(precision="single")` runs the transforms, the moves and the lines in 32-bit
  floats (relative round-off about 1e-7; the potential stays 64-bit).
- `CoreDiscMap` evaluates the Jacobian at the four corner nodes of the logical square just inside, so the
  metric of a lumped edge mass is finite there.
- On a mapped hierarchy `restrict` and the conservative regrid weigh the fine cells by their volumes, so a cell
  field keeps its `integral` (round-off) through restriction and regridding.
- `CompositeNodes.deposit` takes a mapped hierarchy (a point charge needs no Jacobian) and `logical=True` for
  points already in the hierarchy's logical coordinate.
- Coordinate maps for the hierarchy: `patchwork.mesh.mapping.CoordinateMap`, `IdentityMap` and
  `AnnulusMap` (`map="annulus"`), `ColellaMap` (`map="colella"`, the smooth non-affine map of the unit square onto a rectangle), `CoreDiscMap` (`map="core_disc"`, a disc on one logical square: a Cartesian core and four Coons-patch blocks in a pinwheel, every kink on a cell face so a solve is second order; `det DF` vanishes at the four corners, which the hierarchy accepts for maps with `singular_corners`, and a map's `kinks` must be cell faces of the base lattice), with F, DF, its inverse, det and the metric at logical points,
  and `AMRHierarchy(map=...)` with logical bounds, point conversion and Gauss-quadrature volumes
  and face areas. Construction refuses a left-handed map, an axis, a periodic map that does not
  close and a map combined with graded axes. The identity map keeps the Cartesian path bit for
  bit. Tutorial "Mapped domains".
- `verification/`: Dafny proofs of the index-box helpers (`verification/index_box.dfy`):
  refining then coarsening a box gives it back, the reverse holds exactly for aligned boxes,
  coarsening rounds down by less than a cell, refinement keeps boxes valid and multiplies
  cells and shared cells by rᵈ, and `_overlap` agrees with `_shared_cells`. `make verify`
  checks them, and so does CI (`verify_dafny.yml`). `test_index_box_properties.py` asserts
  the same lemmas on the Python functions with Hypothesis, now in the `test` extra. The
  boxes are refined and coarsened by the new `_refine_box` and `_coarsen_box` in
  `mesh/hierarchy.py` (used by `add_patch`, the leaf masks and both regrid methods).
- Edge and face fields on the patches: `CompositeEdges.to_patches` / `from_patches` and the
  same for `CompositeFaces` move composite values (line integrals, fluxes) to and from the
  `x-edge` ... `z-face` patch fields (means, the staggered Yee field), restricting where
  finer cells cover a patch (`spaces/transfer.py`).
- `interpolate(space, f)`, the de Rham interpolants of the four spaces (node values, line
  integrals, fluxes, cell integrals; they commute with the gradient, curl and divergence),
  and `project(space, f)`, the L² projection, lumped or consistent, Cartesian or on the rings
  (`spaces/projections.py`).
- The face space's marker side: `CompositeFaces.gather` (compiled: the rotated edge gather in
  2D, mpifield's face weighting in 3D) and `CompositeFaces.deposit`, its transpose.
- `metric="cylindrical"` for `CompositeNodes.mass`, `CompositeEdges.mass`,
  `CompositeFaces.mass` and `CurlCurl` (the meridional field on an r–z hierarchy, the axis
  natural); the mass blocks take `radius`.
- Distributed edges and faces: `edge_ranks` / `face_ranks`, `owned`, `owned_index`,
  `fetch`, `edge_sum` / `face_sum`, and `CurlCurl.solve_owned`, whose rows (also AMS's) are
  the edges each rank owns.

- A Profiling section in the docs, written by `scope-profiler site` from the runs that
  `scope-profiler jobs` uploads to max-models/profiling-catalog (`make profiling`); its first
  case, `profiling/amr_pic.toml`, is the quadtree PIC cycle of `benchmarks/quadtree` from 1 to
  64 ranks with three meshes. `bench_quadtree.py --profile-out` profiles itself and writes its
  mesh beside the profile. Guide "Profiling".
- The mesh regions report their work (scope-profiler's `work=`): cells of the rank for halos,
  restriction, deposit accumulation and regridding, markers for migration, deposit and
  interpolation, points for `locate`, so profiles give a time per cell or marker.
- B2, B4 (2D and 3D) and B6 as profiling cases, strong and weak scaling up to 512 ranks
  (`profiling/poisson_3d.toml`, `halos.toml`, `markers.toml`): the drivers of
  `benchmarks/amrex` profile themselves with `--profile-out`, name their timed parts as the
  AMReX drivers do (`b4.fill`, ...) and grow with the ranks with `--weak`.
- The AMReX drivers carry the same scope-profiler regions (C API, `profile_out=`), and the
  B2, B4 and B6 cases run both codes at every rank count (`benchmarks/amrex/run_code.py`), so
  a case page of the Profiling section compares patchwork and AMReX region by region.
- A C version of the 2D deposit kernel `deposit_nodes` (`CompositeNodes.deposit` on a 2D
  mesh): the same patches, the charge to round-off (the same bits as a Pyccel build without
  fused multiply-adds), 13-14 to 8.2 ns per point on one core
  (picnic's `extraction_2d`, 31k points on 9595 nodes). The Pyccel version stays for strided
  arrays and builds without a C compiler.
- `CellOperator.set_diffusion`: a new diffusion coefficient on the kept geometry and
  sparsity pattern (the faces, metrics and coarse–fine stencils of the first assembly,
  each entry's face and weight; a new assembly is a gather and a `bincount`). The CSR
  `stiffness` is built when asked for. `CellOperator(reuse_factorization=True)`: a new
  matrix is not factorized; `solve` corrects the last factorization's solution (defect
  correction) to `rtol` and factorizes again only after `MAX_REUSE_ITERATIONS`
  corrections or when one stalls (`last_solve` tells which). A backward-Euler step whose
  coefficients change a little each step costs, on 64 x 32 cells, 1.8 ms instead of 8.3
  (4–6 corrections, 1e-12 from the direct solve). `CompositeCells` keeps its faces per
  axis.
- `CellOperator` in 3D. A coarse–fine face has two directions along it: the coarse value
  at the middle of the fine face is the coarse cell's plus the quadratic corrections along
  each (five coarse cells). Symmetric and conservative variants both converge at second
  order on nested cubes; the conservative one is exact for linear fields. `CompositeCells`
  faces in 3D are rectangles: `start` and `count` are `(m, 2)` and `face_metric` gives the
  area and the middle along both other axes.
- Face- and edge-centered patch fields: `allocate_field(..., centering="x-face")` (a node
  along x, a cell centre along the other axes), `"x-edge"` (the opposite), and the same for y
  and z (`CENTERINGS`, `staggering`). Halo exchange (same level, periodic images, linear or
  quadratic interpolation of the level below), restriction and the regrid transfer take each
  axis by its kind; restriction averages over the cell axes and takes the coinciding fine
  point along the node axes, so the curl of a restricted edge potential has the fine fluxes
  through every coarse face (constrained transport on the composite mesh in 3D). Cartesian
  only. `Patch.local_coordinates` gives the points of a field of any centering.
- `exchange_halos(name, interpolation="quadratic")`: the halo points filled from the level
  below take three coarse points per axis (Lagrange, biquadratic in 2D, triquadratic in 3D,
  quadratic in 1D; one-sided next to a non-periodic wall, across periodic faces as before)
  instead of two, for node and cell fields. The halo values are third order, so the 5-point
  Laplacian of a node potential at a coarse-fine edge (the current of an MHD potential) is
  first order in the maximum norm instead of O(1): its largest error at the edge goes 8.1,
  3.9, 1.9, 0.97, 0.48 for 8 to 128 base cells, against about 38 for all of them with the
  bilinear halos. The patch's own points, the nodes it shares with the level below included,
  keep their values; where a coarse point of the stencil is on no patch, the point falls back
  to the bilinear weights. Bilinear stays the default. New tutorial "Halo interpolation".
- Quadtree regridding: `AMRHierarchy.regrid(method="quadtree", block_size=16)` places the
  patches as the blocks of a quadtree (an octree in 3D) instead of Berger-Rigoutsos clusters:
  every level is cut into aligned square blocks of `block_size` cells, a block holding a tag is
  a patch, the blocks of a level are the children of those below, and the tree is balanced by
  the nesting margin. Blocks at the edge of the domain or of forbidden cells are cut to their
  allowed cells. `quadtree_boxes` gives the boxes on their own. More cells are refined than
  with clusters, but all patches have one size and a regrid keeps most of them. Tutorial
  "Quadtree patches".
- `placement="morton"`: `regrid` puts the patches on the ranks along a Morton curve
  (`curve_ranks`), all levels on one curve keyed in cells of the finest level, cut into runs
  of about equal cells with the base level's cells counted.
- Morton cuts weighted by cost: `regrid(..., placement="morton", cost=...)` weighs every patch
  by its cells plus the cost of its leaf cells (`box_costs`), e.g. the markers of
  `marker_counts` times what a marker costs against a cell; `rebalance(cost)` places the
  patches of a hierarchy again by them and moves the fields.
- The halo geometry of every patch (its copies and interpolation weights) is kept on the
  hierarchy and handed on by `regrid`: a patch with the same box and ranks and the same
  patches within reach of its halo reuses it instead of finding it again.
- Benchmark `benchmarks/quadtree`: clusters against quadtree blocks in a particle-in-cell
  cycle, serially and under MPI with both placements (`RESULTS.md`).
- `marker_tags(hierarchy, x, y, per_cell=..., levels=...)`: tag the cells that hold more than
  `per_cell` markers, counted over all ranks.
- Graded axes: `AMRHierarchy(axis_nodes=...)` takes, per axis, `None` (uniform) or the
  physical positions of the base nodes. The map from the logical coordinate (the one of the
  patches, levels and kernels) to the physical one is linear in every base cell, so every leaf
  cell is a physical box and finer levels split the base cells evenly. `node_positions`,
  `cell_sizes`, `to_logical` and `to_physical` (periodic axes map by whole periods) give the
  geometry; `cell_volumes` and `face_areas` take one index array per axis and return physical
  measures (also in r–z). `locate`, `owner`, `migrate`, `deposit` and `interpolate` convert the
  points; the coordinates of patches, `CompositeNodes`, `CompositeCells`, `CompositeEdges` and
  `CompositeFaces` are physical, and so are their sizes, volumes, lengths and areas.
  `NodalPoisson` (planar and r–z, with Shortley–Weller rows from the physical arms) and
  `CellOperator` (the coarse values on coarse-fine faces interpolated through the physical
  centres) converge at second order on graded meshes with patches; `CompositeEdges.deposit_paths`
  cuts a path where it crosses a base plane of a graded axis and keeps the charge to round-off,
  and `gather` divides by the physical cell size. The multigrid's coarse levels keep every other
  base node; the FFT backend and `solve_poisson` take uniform axes only. Tutorial "Graded axes".
- `graded_nodes(lower, upper, spacing, through=...)`: the nodes of a graded axis whose cells
  follow a local size (a function of `x` or `(x, dx)` pairs, linear between them), with
  neighbouring cells that change smoothly, and nodes at the `through` positions (electrode
  faces, aperture edges), each stretch between them graded on its own.
- `PatchHierarchy.deposit` and `interpolate` take `splines=`, the B-spline degree of the shape
  (1, the default and the cloud-in-cell weights so far, 2 or 3) or an `mpifield.Splines`;
  the field needs a halo of `mpifield.splines(p).halo` nodes (2 from degree 2 on). From degree
  2 on a stencil that would reach past the edge of the marker's patch folds onto the patch's
  edge nodes (as at a bounded wall), so `accumulate_halos` drops nothing and the total is
  kept; `interpolate` stays the transpose of the deposit. `CompositeNodes` and
  `CompositeEdges` stay at degree 1 (leaf cells with hanging nodes).
- patchwork runs in the browser with Pyodide, and a live demo page in the docs refines a mesh
  there: controls for the charges, their width, the refinement threshold, the number of levels
  and the longest patch side regrid a hierarchy around Gaussian charges and solve their
  potential with `NodalPoisson`, drawn on the patches of every level. It uses
  starlight-theme's `PyodideDemo`; the docs workflow builds the wheels it installs
  (`pyodide: true`), and a Pyodide check in CI (`.github/workflows/pyodide.yml`) installs the
  wheel, imports every module and runs the demo.
- `CompositeEdges.gather(points, e)`: the field of an edge field at points, `evaluation`
  applied to `e` with mpifield's compiled edge gather (`mpifield.WHITNEY`) on the block of each
  point's patch.

### Changed

- On a 1D mesh without gaps `CompositeEdges.deposit_paths` and `gather` run on the line kernels
  instead of patch by patch: 1e5 paths on a three-level line take 1.5 ms instead of 9.5 ms,
  the gather 0.6 ms instead of 4.0 ms. `gather` there also checks the number of edge values.
- Distributed marker deposit and gather keep one fused `scatter_patches_*` or
  `gather_patches_*` call per rank, using only the rank's local patch blocks and a single
  collective check of the owners; no field or marker array is allgathered. `accumulate_halos`
  now starts the halo exchanges of every local patch together (`wait=False`), moves copies
  owned by this rank directly in the host flat field, and packs only copies owned by another
  rank into one `Neighbor_alltoallv` of `(owner patch, node indices..., charge)` over a
  symmetric neighbour graph (one-time allgather of the ranks' possible destinations; no
  all-rank all-to-all per step). Charge stays exact on 1-4 ranks with uneven markers, equal or
  unequal patch placement, periodic seams and notched domains; mpiarray creates its peer graph
  communicator when its cached neighbour set changes. On free cores, B7 markers2d deposit
  medians (1/2/4 ranks, strong 4M / weak 16M markers, 3 runs) are 19.50/10.61/5.06 ms strong
  and 19.84/21.59/22.92 ms weak versus AMReX 34.50/19.47/10.42 and 34.76/41.82/49.58 ms
  (0.57/0.55/0.49x and 0.57/0.52/0.46x); strong speedup 1->4 is 3.85x and weak growth 1.16x,
  and gather is 0.39-0.66x AMReX at 1-4 ranks. The marker benchmark takes the active-marker
  copies outside the deposit timer, `_point_matrix` reads a pooled column base without
  copying, the CPU `accumulate_halos` dispatches without a per-step `Allreduce`, and `uv.lock`
  uses the mpiarray graph cache. On 4 ranks the strong/weak transport is at most
  12,384/329,088 remote bytes per rank (field 107,736/430,944 bytes per rank). There is no
  fixed marker cap; a rank packs `(remote copies, ndim + 2)` float64 rows and an oversized
  allocation raises `MemoryError`.

- `AMRHierarchy.deposit` makes one compiled call (`patchwork.kernels.scatter_patches_1d`,
  `_2d` or `_3d`) over all markers and patches for the linear weights: a finest-lattice
  patch map, the blocks' flat node arrays and their metadata, in C++ (OpenMP) or the
  Pyccel/NumPy fallback on the CPU (the kernels also have a CUDA version; patchwork's
  device fields keep their existing GPU path for 5.2). The exact charge is unchanged and
  `accumulate_halos` moves the duplicate nodes with flat indices.
- `CellOperator` takes `coarse_fine="conservative"` when it is not given (it was `"symmetric"`):
  second order in the maximum norm next to coarse-fine edges too, at the same cost. The matrix is
  then not symmetric; ask for `"symmetric"` where conjugate gradients or an energy balance need
  it. A mapped hierarchy takes only `"symmetric"` and uses that.
- `add_patch` and the check of `base_boxes` look only at the patches near a new one, so building or
  regridding a hierarchy is linear in the number of patches, not quadratic: 17 ms instead of 1.8 s
  to add 2416 patches to 1024 (one core).
- `regrid` moves the fields with index arrays over all patches at once instead of a loop over the
  new patches, shared by the fields of one centering and kind of fill (`mesh/transfer.py`): 0.10 s
  instead of 1.19 s for a cell and a node field on 2439 patches (one core), 0.11 s instead of
  1.22 s on two ranks. The values are the same to the last bit.
- The README and the docs say what exists: 1D, 2D and 3D, the distributed solve
  (`backend="petsc"`), and a comparison with AMReX from `benchmarks/amrex/RESULTS.md`.
- The first new diagonal of the multigrid (`set_reaction`, `update_diagonal`) looks the pairs
  of the interpolations up in the coarse matrix instead of sorting them all: 0.66 s instead of
  2.7 with 419 000 unknowns, the same matrices bit for bit.
- `locate_points` has a C version (`locate_points_c.c`), bit for bit the Pyccel one and 1.7
  times faster per point (12 ns against 20 on a 2D two-level spoke case): `locate` and the
  owner of a marker on split patches, once per marker and step in a migration.

- `NodeFetch` and `NodeSum` are `Fetch` and `RankSum`, shared by the nodes, edges and faces.
- The halo exchange and the restriction are index schedules: their geometry comes from a
  compiled kernel (`mesh_schedules`, C++ with a Pyccel version), as rows of points, and they
  run on one flat array per field and rank, which the patch arrays now live in
  (`patchwork.mesh.schedules`). Between ranks the values travel in one `mpiarray.IndexPlan`.
  On B4's meshes (one core) the first fill and restriction, schedules included, take 23 ms
  instead of 9.9 s for 1024 patches in 2D, a halo fill 0.077 ms instead of 15 and a
  restriction 0.10 ms instead of 8.7 (AMReX: 0.91 and 0.42); 512 patches in 3D: 0.61 and
  0.15 ms (AMReX 1.09 and 0.15). Between ranks a coarse value is averaged on the rank of its
  fine samples and only the mean travels.
  The halo geometry is no longer kept across `add_patch` and `regrid`: finding it again
  costs less than looking it up did.
- `NodalPoisson` needs about half the memory to build. Its operator is summed edge by edge,
  one axis at a time, with int32 indices; without a reaction `stiffness` and `matrix` are one
  matrix, which the multigrid keeps without a copy (`CompositeMultigrid.update_operator`
  takes `copy=`); `set_reaction` adds the reaction to the reduced stiffness, so the operator
  on all nodes is dropped after the build. `CompositeNodes` drops its table over the finest
  lattice once it is built and finds the domain's boundary without the leaf-cell map, which
  is now built only for markers. Peak memory on B2 (3D, base 64, 690k unknowns): 837 MB
  instead of 1973 with `multigrid`, 812 instead of 1938 with `amg`; B1 (2D, base 512): 563
  instead of 796 MB; the operator is built in 0.6 s instead of 2.8. The matrices are the
  same.
- `CellOperator` needs less memory to assemble and to factorize again. Its sparsity pattern
  is summed one pair of stencil columns at a time and the entries are placed in it by a
  search, with 32-bit positions, instead of two sorts of all entries; it keeps the CSR
  stiffness instead of the raw entries and takes the CSC free block from it. A new
  factorization (`set_reaction`, `set_diffusion`) drops the old factors before computing
  the new ones. `CompositeCells.owner` holds 32-bit cell numbers. On B3 (2D, base 512, LU)
  the build peaks at 1385 MB instead of 1627 (symmetric) and 1349 instead of 1513
  (conservative); refactorizing peaks at 1535 MB instead of 2230, and in 3D (base 32) at
  1565 instead of 2657. The matrices are the same.
- The multigrid's coarse levels: `CompositeNodes.evaluation` (and so the interpolations)
  stores only the corners with a weight, `CompositeNodes` numbers its nodes without an
  array of all corners' coordinates and with a 32-bit lattice table, and the multigrid
  keeps the lattice coordinates of its levels only for the Gauss-Seidel smoother. B2 (3D,
  base 64) with `multigrid`: 757 MB instead of 848; B1 (2D, base 512): 514 instead of 562.
- The Gauss–Seidel smoother's compiled V-cycle: the kernel's concatenated level matrices
  and transfers are filled in place, one level at a time, instead of from int64 copies of
  every level; of the renumbered patterns only the (32-bit) positions of their values are
  kept; and a new operator drops the last kernel arguments before building its own. B1
  (2D, base 512) with `smoother="gauss-seidel"`: 851 MB instead of 1117, and 664 MB kept
  instead of 769; 3D (base 48): 526 MB instead of 689. The solutions are the same.
- `CompositeNodes.deposit(..., patches=out)` gives every point its patch (what
  `AMRHierarchy.locate` returns) in the same pass as the deposit, from the new
  `CompositeNodes.cell_patch`; and `points` may have more columns than there are charges
  (the first are deposited), so a marker store with room to spare needs no copy. The 2D
  and 3D deposit kernels split the points over the OpenMP threads, each into its own row of
  a buffer summed in thread order (reproducible for a given number of threads), and
  `locate_points` runs its loop in parallel. On picnic's 2D spoke case (570 000 markers,
  6 patches, 4 threads) locate plus deposit took 25 ms, the fused deposit takes 3 ms.
- Placement along a Hilbert curve (`placement="hilbert"`, cunumpy's `hilbert_encode`) next to
  the Morton curve: `morton_ranks` is now `curve_ranks(..., curve="morton" | "hilbert")`.
  `placement="balanced"` takes `cost` too, cut by `knapsack_ranks` (the largest cost first to
  the least loaded rank). `cost` may also map a patch `(level, box)` to a measured cost, which
  `deposit(..., times=...)` and `interpolate(..., times=...)` collect per patch;
  `rebalance(cost, placement=...)` places by any of them.
- `deposit` and `interpolate` add the markers of all patches in one pass into a buffer of the
  blocks: cloud-in-cell by one `bincount`, the quadratic and cubic B-splines in one compiled
  call (the new `scatter_blocks` and `gather_blocks` kernels, with mpifield's `spline_cell`;
  10-35% faster than mpifield's kernels patch by patch); other shapes keep their kernels per
  patch. The `accumulate_halos` schedule is built from the nodes of all local patches at once
  (68 to 11 ms on the quadtree benchmark's 8-cell blocks); a marker's owner comes from a table where its patch is on one rank; the halo
  signatures test all patches of a level at once.
- `regrid(..., fields=[...])`: the fields whose values are moved (default: all); the others
  are allocated on the new hierarchy and zero.
- `CompositeNodes` finds the cells under finer patches from one coverage mask per level (it
  compared every patch with every patch of the next level); the `accumulate_halos` schedule
  takes the rank of a node's owner from a table; halo copies between two patches are kept
  per pair across regrids; `in_domain` is a bounds check where the domain fills its box.
- `deposit`, `interpolate`, `owner` and `migrate` group the markers by patch with one sort
  instead of a scan of all markers per patch, and `marker_counts` histograms only the finest
  level and sums it into the coarser ones: the quadtree benchmark's cycle 20-27% faster
  (with mpiarray's faster `CopyPlan`).
- `locate_points` (Pyccel) is about twice as fast (35.7 to 15.9 ns per point on a two-level
  hierarchy of picnic's extraction case), with the same results: the cell on each level is the
  finest cell divided by the level's span in double precision instead of Pyccel's integer floor
  division, which takes tens of cycles per division.
- `AMRHierarchy.cell_volumes(level, *index)` and `face_areas(level, axis, *index)` take one
  index array per axis (they broadcast), since the measures depend on every index on a graded
  axis.
- The halo and restriction schedules find a patch's neighbours through a bin index of each
  level's boxes instead of testing every pair of patches: building them is linear in the number
  of patches. The first `exchange_halos` with 1024 patches of a 2D level took 9.9 s, now 0.4 s;
  512 patches in 3D 4.7 s, now 0.8 s (`benchmarks/amrex`, B4). The schedules are unchanged.
- `CompositeEdges.deposit_paths` runs mpifield's compiled path deposit (`mpifield.WHITNEY`)
  patch by patch in 1D, 2D and 3D: each path is clipped to the leaf cells of every patch (its
  box without its children's, shifted by whole periods on a periodic axis) and integrated on
  the patch's block, whose edges map to the composite ones. The same current as the NumPy
  pieces to round-off; 1e5 paths on a 2D three-level hierarchy 490 → 31 ms (scope-profiler,
  medians of 10 calls, four threads). patchwork's own `deposit_paths_1d` kernel is gone: on a
  line the composition takes 22 ms for 1e5 paths where it took 12 ms. Needs mpifield with
  `WHITNEY`.

- `plot_patches` options for drawing a hierarchy as part of another figure: `transpose`
  (the second axis horizontal, e.g. `x` of an `(r, x)` hierarchy), `scale` (e.g. `1e3` for
  millimetres), `mask_covered=False` (every level's grid in full, not hidden under the finer
  patches), `colors` and `labels` per level, and `title`. The legend entries are the labels
  of the plotted cell lines (or outlines), so a legend drawn later on the axes keeps them.

- `CompositeMultigrid.update_reaction(weights)`: the operator without a reaction plus the
  lumped reaction `T^T diag(w) T` (`T` the hanging nodes from the unknowns), its finest and
  first coarse levels from precomputed maps of the weights instead of Galerkin products. A
  Newton step of a Boltzmann species takes its Jacobian this way on refined hierarchies too,
  where `update_diagonal` does not apply.

- The compiled multigrid V-cycle (`smoother="gauss-seidel"`) runs on OpenMP threads
  (`MultigridBackend(num_threads=...)`, by default `OMP_NUM_THREADS` or the usable cores):
  multicolour Gauss–Seidel, red-black on seven-point stencils and the eight lattice parities
  on the coarse 27-point ones (independent sets of the graph on composite levels), each level
  numbered colour by colour. The result does not depend on the threads; on 413 000 unknowns
  a cycle takes 24 ms on one thread and 8.8 ms on four.

- `NodalPoisson(metric="cylindrical")`: the axisymmetric Poisson problem on an r–z hierarchy,
  finite volumes over the rings (each conductance weighted by 2π times the mean radius of its
  half cell, each control volume by its quarter cells', the 1/r term in the Shortley–Weller
  rows), second order also across coarse–fine interfaces and with embedded bodies; the axis
  takes no condition. `NodalPoisson.volumes` are the control volumes in the metric. Lumped
  mass only, no coefficient. Example "Axisymmetric potential around a rod".
- `NodalPoisson(reaction=...)` and `set_reaction(c)`: a lumped reaction term `c phi`, e.g. the
  Jacobian of a Newton step for a Boltzmann species; only the reduction is redone.
  `stiffness` is the operator without it, `unknowns` the order of the columns and `values`
  the prescribed values. The FFT backend refuses a reaction (`"auto"` takes the LU).
- `MultigridBackend(smoother="gauss-seidel")`: symmetric Gauss–Seidel smoothing, with the whole
  V-cycle in a compiled kernel (`multigrid_vcycle`) when the coarsest level has at most 2000
  unknowns. `CompositeMultigrid.update_diagonal` and `update_operator` take a new operator
  without the system; one that differs only on its diagonal (a reaction, `set_reaction`) gets
  its first coarse level from a precomputed map instead of a Galerkin product. With the Jacobian
  of every Newton step: a 3D Boltzmann extraction (55 000 nodes) 3.7 → 2.0 ms per V-cycle,
  25 → 10 ms per update; `preconditioner` as on `AMGSolver`.


- Compiled kernels for the node deposit in 1D and 3D (`deposit_nodes_1d`,
  `deposit_nodes_3d`; only 2D had one): `CompositeNodes.deposit` of 1e5 markers on a line
  5.0 → 0.59 ms, in 3D 21 → 7.5 ms. The deposit no longer copies points and charges that are
  already C-ordered (the copies cost as much as the kernel).
- The edge space on a line: `CompositeEdges` takes 1D hierarchies (the edges are the leaf
  cells; none hangs), and `deposit_paths` walks each path in a compiled kernel there
  (`deposit_paths_1d`): 1e5 paths 50 → 3.1 ms.
- Examples "Multigrid over patches" (3D: the LU's setup grows much faster than the multigrid's,
  1.7 s against 0.12 s at 32^3, a step with a new coefficient 11x faster; iterations do not
  grow with the patches) and "Anisotropic coefficients" (a tensor turned against the grid: second
  order with its off-diagonal terms, no convergence without them; multigrid iterations
  independent of the mesh up to an anisotropy of about ten).
- A variable coefficient for `NodalPoisson`: `-div(K grad phi)` with `K` per leaf cell (a
  number, a diagonal or a symmetric tensor, whose off-diagonal entries couple the edges of
  different axes) or per edge (`edge_coefficient`, e.g. a deposited susceptibility), lumped or
  consistent, in 1D, 2D and 3D; `set_coefficient` reassembles it for a new coefficient
  (`spaces.mass.stiffness_blocks`, `edge_cross_blocks`). `CompositeNodes.cell_centers`.
- `backend="multigrid"` (`MultigridBackend`, `CompositeMultigrid`): geometric multigrid over
  the patches. The levels are the hierarchy without its finest levels, then its base level
  coarsened by two; Galerkin operators, Chebyshev/Jacobi smoothing, CG (GMRES with bodies),
  also the singular operators. 8-12 iterations independent of the refinement levels and the
  cell count with a variable tensor coefficient; `set_coefficient` keeps the interpolations,
  and one V-cycle is a preconditioner on its own. Tutorial "Variable coefficients".
- Three dimensions. Hierarchies, `locate` (the kernels take three axes), clustering and
  regridding, halos and restriction, `CompositeNodes` (a hanging node on a coarse edge or in a
  coarse face takes the multilinear interpolant of the coarse cell's corners), the node deposit
  and `NodalPoisson` (faces `z_lower` and `z_upper`; Dirichlet, Neumann and bodies) in 3D; the
  boundary of a 3D mesh is made of quads (`CompositeNodes.face_pieces`). BoomerAMG through
  `backend="petsc"` solves the 3D nodal Poisson. `CellOperator` stays 1D and 2D and says so.
  Tests in `test_3d.py`, also under `mpirun`.
- The edge space in 3D: twelve Whitney edges per cell, hanging edges on coarse edges and inside
  coarse faces, the gather, the mass and the charge-conserving path deposit (Simpson's rule
  along each piece).
- The face space `CompositeFaces` (lowest-order Raviart–Thomas, 2D and 3D): fluxes through the
  faces of the leaf cells, hanging faces, the divergence to the leaf cells, the curl from the
  edges (3D; `cell_curl` in 2D), the face interpolant and the lumped or consistent face mass
  (`spaces.mass.face_mass_blocks`). `C G = 0`, `D C = 0` and `C T1 = T2 C T1` hold exactly.
  The mass matrices take a coefficient per leaf cell (`mass(lumped, weight=...)`).
- `CurlCurl`: `curl(nu curl A) + beta A = J` on the edges of a 2D or 3D hierarchy, electric
  or magnetic faces, lumped or consistent mass, an optional weak Coulomb gauge, solved by
  SuperLU (also complex `beta`) or by conjugate gradients with hypre's AMS
  (`solver="ams"`, rows split over the ranks; also the singular magnetostatic problem). The
  PETSc CI job runs its tests. Tutorial "Three dimensions".

- Lumped or consistent mass per space, from one set of per-cell blocks
  (`patchwork.spaces.mass`: `node_mass_blocks`, `edge_mass_blocks`, in any dimension):
  `CompositeNodes.mass(lumped=...)` (lumped: the control volumes; consistent: the Q1 mass),
  `CompositeEdges.mass` now assembled from the same blocks, and
  `NodalPoisson(mass="lumped" | "consistent")`: the finite-difference five-point stencil or
  the Q1 finite elements, both `T^T G^T M1 G T` with the edge mass of that kind and the source
  integrated with the node mass of that kind. The consistent scheme is exact for bilinear
  potentials across coarse–fine interfaces; it takes no embedded bodies, and the FFT backend
  declines it (`LinearSystem.mass`; `"auto"` takes the LU). Section "Finite differences or
  finite elements" in the edge-space tutorial.

- A guide to the MPI communication in the docs (`guides/mpi-communication`, a Guides section
  in the header and sidebar): the communicators of the patches, mpiarray's copy plan behind
  every exchange, the sources of the halo cells, the interpolation buffers, restriction, the
  deposit with its migration and accumulation, regridding, refluxing and the composite
  solves, with eight figures (`docs/mpi_figures.py`, `make docs-figures`), a summary table of
  the MPI calls of every operation and a checklist for code under MPI. An interactive
  explorer (`docs/src/components/HaloExplorer.astro`) shows, for a chosen number of ranks,
  placement and periodicity, where every halo cell comes from and the message matrix of the
  halo exchange's `Alltoallv`.

- Method cards (methodcard) on the numerical methods: the hierarchy and its $(r, z)$ metric,
  the marker deposit and its accumulation, halos, restriction and the conservative fill,
  tagging, clustering and regridding, the composite nodes and the nodal Poisson operator (with
  the cut edges and Shortley-Weller rows), the cell operator (energy, coarse-fine treatments,
  walls, axis, bodies) with its gradient and curl, the edge space (gradient, Whitney
  interpolant, mass matrices, charge-conserving path deposit), refluxing, the solver backends
  and the legacy cell Poisson solve, with their assumptions and references.
  `test_method_cards.py` checks them: SymPy rules for ten closed forms, the observed order of
  `NodalPoisson`, `CellOperator`, `CellOperator.gradient` and `HaloExchange`, and the cards of
  the docs against those of the code. Adds the `methodcard` dependency.
- A Numerics section in the docs (header and sidebar): an overview of the methods
  (`docs/src/content/docs/numerics/index.mdx`, with the main cards) and one page per module
  (starlight-theme's `methodcard: { pages: true }`, theme 0.7.4).

- `CompositeEdges`: the lowest-order edge space of a 2D hierarchy, one line integral of the
  field per edge of the leaf cells. A coarse edge on a patch edge is two hanging half-edges
  (`reduction`, which commutes with the gradient: `G T = T1 G T`). `gradient` (the incidence of
  edges and nodes), `mass(lumped=True|False)` (lumped, `G^T M1 G` is `NodalPoisson`'s
  operator), `evaluation(points)` (the field at points, the gradient of the bilinear potential
  for `G phi`) and `deposit(points, vectors)`, its transpose. `CompositeNodes.point_cells`
  gives the leaf cell of points and where in it they are. Tutorial: the edge space.

- `CompositeEdges.deposit_paths(start, end, charges)`: the current of charges moving along
  straight paths, each path split at every cell face it crosses (patch edges and periodic
  seams included) and integrated exactly against the edge functions. The charge is conserved
  to round-off: `(G T)^T j` is the change of the deposited nodal charge. A NumPy reference.

- `AMRHierarchy.wrap(points)` and `wrapped(points)`: points beyond a periodic face moved back
  into the domain, in place or as a copy (the array itself when nothing needs wrapping), and
  `AMRHierarchy.node_grid(patch)`: a patch's nodes as an `mpifield.BlockGrid`, for compiled
  kernels that run on a patch's node array. The private copies in `cells` and `nodal` are gone.

- Solver backends (`patchwork.backends`): `NodalPoisson(backend=...)` takes a `Backend` or
  its name, and every backend solves the same assembled operator (`LinearSystem`).
  `"lu"` (`LUBackend`, the default) factorizes it with SuperLU, or with LAPACK's tridiagonal
  LU (LDL^T when symmetric) on a line; `"fft"` (`FFTBackend`) solves a uniform mesh without
  bodies with fast transforms (FFT on periodic axes, DST-I between Dirichlet faces, DCT-I
  between Neumann faces), also the singular operators (every axis periodic or Neumann: the
  solution of zero mean), and `spectral=True` inverts the exact Laplacian on a periodic box;
  `"petsc"` (`PetscBackend(rtol=, options=)`) is the distributed solve; `"auto"` takes the
  LU on a line, the FFT where it applies and the LU elsewhere. A backend refuses what it
  cannot solve with a reason (`Backend.unsupported`).

- `AMRHierarchy.interpolate(x, y, name)`: a node-centered field at markers, each read in the
  finest patch that holds it (the transpose of `deposit`), for fields computed patch by patch
  such as an electric field that jumps at a coarse-fine edge. The markers are on their
  owners (`migrate`) and the halos filled (`exchange_halos`).

- `FluxRegister`: conservative explicit steps of a cell-centered field on the patches
  (Berger–Colella refluxing). `update` advances every patch by the divergence of the face
  fluxes a model computes from its halos and records the fluxes through coarse–fine faces;
  `reflux` gives the coarse cells next to finer levels the fine fluxes instead of their own
  and restricts onto the covered cells. The `integral` is conserved to round-off, in the
  Cartesian plane, in r–z and on a line, with one time step for all levels or with fine
  levels subcycling (their fluxes summed over their steps), and with multi-stage methods
  (`scale`).
- `AMRHierarchy.face_areas`: the face areas that go with `cell_volumes` (rings in r–z, 1 on
  a line).
- `exchange_halos(name, level=, below=)`: the halos of one level only, interpolated from
  another field of the level below (the coarse values at the time of a subcycled step);
  `restrict(name, level=)`: onto one level only.
- `NodalPoisson(backend="petsc")`: a distributed solve. Every rank assembles only the rows
  of the unknowns it owns (`CompositeNodes.node_ranks`, from the ranks of the patches), from
  the leaf cells around them, and PETSc solves them together: conjugate gradients (GMRES
  with embedded bodies) and BoomerAMG, or GAMG without hypre, to `rtol`, with GMRES and
  block Jacobi as a fallback. The potential agrees with the SuperLU solve (still the
  default) to the solver tolerance on any number of ranks, on lines and planes.
  `PetscSystem`, the `petsc` extra (petsc4py), `CompositeNodes.cell_ranks` and
  `examples/distributed_scaling.py`.
- 1D hierarchies: `AMRHierarchy(base_shape=(nx,))` is a line (a uniform 1D grid is a
  hierarchy of one level), with `bounds=((x0, x1),)` and `periodic=(flag,)`; `ndim` gives
  the number of dimensions. The 2D code paths are now written for either: patches and
  fields, `exchange_halos` and `restrict` (on MPI ranks too), `integral`, tagging,
  `cluster` (on a 1D array of tags), `regrid` with conservative fields, `forbid` and
  `min_patch_size`, `locate`, `owner`, `migrate`, `deposit` and `accumulate_halos`
  (`locate(x)`, `owner(x, name)`, `migrate(x, *arrays, name=)`, `deposit(x, charge, name)`
  in 1D), `CompositeNodes`, `NodalPoisson` (the three-point stencil; no node hangs),
  `CompositeCells`, `CellOperator` with both coarse–fine treatments, bodies, floating
  bodies and `gradient`, and `plot_patches` (a line plot). Functions of the position take
  `(x)` in 1D. Tests: `test_line_patches.py` (also under `mpirun`) and
  `test_line_solvers.py`, the 1D counterparts of the 2D ones: second-order manufactured
  solutions across coarse–fine points, charge conservation of the deposit, conservation
  through restriction and regridding, and picnic's `DirichletPoisson1D` (the same
  potential to round-off) and `SheetField1D` (deposited sheets give its exact potential at
  the nodes, on refined lines too).
- `stiffness_blocks` with batched products instead of one einsum: `set_coefficient` about 4x
  faster (0.3 s instead of 1.7 s for 40^3 cells).
- Three layers (`patchwork.mesh`, `patchwork.spaces`, `patchwork.solvers`), each importing
  only the ones below it when it loads (`test_layers.py`):
  - `patchwork.mesh`: `hierarchy` (was `patchwork.mesh`), `halos`, `regrid`, `accumulate`,
    `reflux`, `plotting`.
  - `patchwork.spaces`: `nodes` (`CompositeNodes`, from `patchwork.nodal`), `edges`, `cells`
    (`CompositeCells` and `cell_body`, from `patchwork.cells`) and `boundaries` (`Dirichlet`,
    `Neumann`, `EmbeddedDirichlet`, `EmbeddedFloating`, the domain's faces and the surface
    location on mesh edges).
  - `patchwork.solvers`: `nodal_poisson` (`NodalPoisson`, `solve_nodal_poisson`, from
    `patchwork.nodal`), `cell_operator` (`CellOperator`, from `patchwork.cells`), `backends`,
    `distributed`, `poisson`.
  The names exported by `patchwork` are unchanged; code that imported the old modules
  (`patchwork.nodal`, `patchwork.cells`, `patchwork.backends`, ...) imports from the new ones.

- `NodalPoisson`: `backend="superlu"` is now `"lu"`; `rtol=` and `petsc_options=` moved to
  `PetscBackend(rtol=, options=)`; `solver.system` is the `LinearSystem` and `solver.solver`
  what the backend set up (a factorization, a `PetscSystem`, an `FFTSolver`).
- `AMRHierarchy.deposit` runs mpifield's compiled linear weighting
  (`mpifield.LINEAR.scatter_block`) on each patch block instead of a NumPy `bincount`; the
  result is unchanged to round-off. New dependency: `mpifield`.
- The kernels are built with cunumpy's `KernelPackage` (`patchwork.kernels.KERNEL_PACKAGE`):
  `kernels/_build.py` is gone, the build cache is still `PATCHWORK_KERNEL_CACHE`.

- `locate` (and `owner`, `migrate`, `deposit`) runs a compiled kernel (Pyccel, the new
  `pyccel` extra, also in `test`; its NumPy version runs without it): one pass over the
  points, one division per axis and a lookup per level, instead of NumPy passes per level.
  A point's cell is now its cell on the finest lattice divided down to its patch's level,
  the leaf cell `CompositeNodes` puts it in. 25,000 markers on five patches: 4.6 to 0.9 ms;
  200,000 on 338 patches: 45 to 16 ms (one thread, a loaded machine).
- `CompositeNodes.deposit` in 2D runs a compiled kernel (one pass, no matrix): 2.9 to
  1.0 ms and 38 to 20 ms in the same two cases.
- `CompositeNodes` keeps `patch_nodes` (read-only now) and which patch `from_patches`
  reads every node from, found at the first call on a mesh; on one rank `from_patches`
  reads the patch arrays in place: 1.1 to 0.18 ms and 31 to 3 ms (the first call on a
  mesh costs about one and a half calls of before).
- `accumulate_halos` on one rank skips the transport and adds the copies along paths
  found at the first call: 0.41 to 0.12 ms and 49 to 5.5 ms.
- cunumpy is a direct dependency (the kernel dispatch and the Pyccel build cache).
- `AMRHierarchy`'s `bounds` and `periodic` default to `None`: the unit interval or square,
  and no periodic axis. `IndexBox`, `spacing`, `level_shape`, `lower_bound` and the patch
  coordinates have one entry per axis. `solve_poisson` stays 2D (use `CellOperator`), as
  do the r–z geometry and `CellOperator.curl`.
- `PetscSystem` gets its PETSc communicator from `maybempi.petsc_comm` (maybempi devel)
  instead of converting it by hand.

### Removed

- `benchmarks/scaling/campaign.py`, its job scripts and efficiency tables: the profiling cases
  and the Profiling section replace them. `bench_mhd.py` stays, for carafe's section.

### Fixed

- `CompositeEdges.deposit_paths` deposits a path once when it runs along a face shared by two
  patches (it was counted twice, which broke the continuity equation), and a path that lies
  beyond the wall of a gap by rounding deposits its current.
- The `locate_points`, `cell_keys`, `owner_points` and `owner_masks` kernels wrap a periodic
  position the same way in C, CUDA, NumPy and Pyccel (an exact `fmod`, nothing multiplied).
  A position a few periods out, next to a seam, could be located outside the domain, and the
  versions could put it on opposite sides of the seam.
- The CUDA `locate_points`, `cell_keys`, `owner_points` and `owner_masks` kernels wrap a
  position just below a periodic seam at 0, whose quotient by the length underflows (e.g.
  `-5e-324`), into the domain, as the CPU versions do; it counted as outside before.
- A marker on the wall of a gap or on a re-entrant corner of the domain (`base_boxes` that do not
  fill the rectangle) keeps its charge in `CompositeNodes.deposit`, and a point there its value in
  `evaluation` and in the edge and face gathers: rounding could put it in the gap, where it had
  neither. Also at a gap that ends at a periodic seam, and with the right cell size on a graded
  axis. Beyond a gap one cell wide at an outer face the bound has no weight; it extrapolated.
- The base nodes of a graded axis are at the given positions to the last bit in `node_positions` and
  `CompositeNodes.coordinates`.
- A marker exactly on the upper bound of an axis keeps its charge, and a point there its value and
  field, whatever the bounds and the number of cells: its position in cells could round to just
  outside. (In float64; not at the inner walls of a domain with gaps.)
- `NodalPoisson` with one unknown on a line no longer fails in the tridiagonal factorization.
- `AMRHierarchy.exchange_halos` fills a halo that is wider than a periodic axis (one layer of cells
  with `halo=2`), wrapping as many times as it takes: the outer points kept their old value, without
  an error, and refined patches interpolated from them.
- `NodalPoisson(metric="cylindrical")` keeps the weight of the rings with a coefficient:
  `set_coefficient` assembled the Cartesian operator without a word. The constructor takes a
  coefficient with this metric too (a number, per cell, diagonal, or per edge).
- A `Neumann` value on a z face of a cylindrical problem is shared by the corners of each piece
  by their rings: the potential on the axis was first order (`phi = z` off by 3% on 16 cells),
  and is now exact there.
- With CuPy as cunumpy's active backend `CompositeNodes.fetch`, `deposit_owned` and `node_sum` (also of
  the edges and faces) no longer fail: the exchange packs arrays of that backend and the sums are
  added on the host (`HostExchange`).
- `FFTSolver` transforms the axes of one kind in one call: a 511^2 solve 9.4 -> 5.7 ms on one
  thread. It stays on one thread unless given `workers`: after a compiled kernel the OpenMP
  threads spin for tens of milliseconds (cunumpy's `GOMP_SPINCOUNT`) and the transforms' threads
  find no free core.
  `NodalPoisson.solve_reduced` fills unknowns that are a box of a lattice-numbered mesh by a
  strided copy instead of a scatter.
- The multigrid backend (`CompositeMultigrid`, `BlockMultigrid`) runs BLAS on one thread while its compiled
  V-cycle runs its OpenMP threads (`threadpoolctl`, a new dependency): OpenBLAS's spinning threads took the
  cores the cycle needed. A 513² solve with a body on 4 cores 803 → 81 ms, 129² 394 → 6 ms. GMRES's
  preconditioner states its dtype, which saves the cycle SciPy ran to find it.
- The wheel ships the C kernels (`*.c`, and `*.h` for their headers): an installed (not
  editable) patchwork had no `deposit_nodes_c.c` and deposited with the Pyccel version.
- The multigrid's interpolations drop the round-off weights (below 1e-12) of fine nodes on
  coarse nodes: they widened the Galerkin stencils to two cells (10% more entries on a
  halved 3D level).
- The multigrid coarsens base levels with an odd number of cells along an axis on their node
  lattice (linear interpolation, the last interval one fine cell), where it stopped and solved
  the whole base level by LU before.
- The math in the docstrings renders on the API pages: `$$` blocks and `$...$` instead of reST
  `.. math::` and `:math:` (shown as code), and code spans instead of `:class:`, `:meth:` and
  the other roles. The module docstring of `cells` gives the radial conductance of an
  azimuthal component as the code computes it, over $r_f r_m$ (not $r_f^2$).

- `integral` counted a replicated field (`split=None`) once per rank of a patch on several
  ranks.

## [0.2.0] - 2026-10-22

The first release on PyPI, as `patchwork-amr`.

### Changed

- Published on PyPI as `patchwork-amr` (`patchwork` there is an unrelated project); the import
  stays `import patchwork`. The release workflow checks and publishes `patchwork-amr`.

### Added

- `EmbeddedFloating`: a floating body of `CellOperator`, one unknown (its uniform value) whose
  row is the net flux into it, set to its `source` (zero for an isolated conductor); the
  operator stays symmetric. `floating_coupling` and `floating_values`.
- `cell_body`: a body of the leaf cells a mask selects, its surface on their faces (e.g. the
  cells outside a plasma held at zero); `CompositeCells.locate` finds the leaf cell of points.
- `CellOperator.gradient`, `.curl` and `.face_gradients`: derivatives of a solution from the
  operator's own faces (coarse–fine interpolation, body surfaces, the domain's conditions);
  exact for linear fields and for the uniform axial field `A_phi = B r / 2`, second order in
  the maximum norm across coarse–fine faces. The curl is the magnetic field of a vector
  potential, `(d_y A, -d_x A)` or `(-d_z A_phi, (1/r) d_r(r A_phi))`.
- `CellOperator(factorize=False)`: assembled only, factorized on the first `solve`.

### Changed

- A zero diffusion coefficient is allowed (negative ones are not); unknowns with neither
  diffusion nor reaction are reported as a singular operator.
- Coarse values along a coarse–fine face interpolate to their mirror image beyond a face of
  the domain with no gradient (`Neumann(0.0)`) and beyond the axis (minus the value for an
  azimuthal component), instead of falling back to a one-sided line: a field that does not
  vary along such a wall is now exact next to a patch (it was off by about 1e-3 with the
  symmetric variant).

- `CellOperator`, a cell-centered composite solve of `-div(a grad u) + c u = f`: variable
  diffusion (harmonic face mean, or arithmetic), real or complex reaction, `Dirichlet` and
  `Neumann` faces, periodic axes, embedded bodies (`EmbeddedDirichlet`, the surface located
  along the line of the centres), one factorization for many solves, `set_reaction` (new `c`
  without assembling) and `set_conditions`. Coarse-fine faces interpolate the coarse value
  quadratically along the face; `coarse_fine="symmetric"` (default) keeps the operator
  symmetric (complex symmetric for a complex `c`), second order in L2 and first order next to
  coarse-fine edges; `"conservative"` takes one face flux from a quadratic ghost value,
  second order everywhere and conservative face by face, not symmetric.
- `CompositeCells`: the leaf cells of a hierarchy, their faces (from a finest-lattice owner
  table) and the maps to and from the patches.
- `AMRHierarchy(geometry="cylindrical")`: the axisymmetric r–z plane, `cell_volumes`,
  `cylindrical`, `on_axis`; `integral`, `restrict` and the conservative interpolation of
  `regrid` weight cells by their ring volumes. `CellOperator(component="azimuthal")`: the
  curl-curl of an azimuthal component, `A_phi = 0` on the axis through the half cell next to
  it, a uniform axial field a null field across coarse-fine faces too.
- Node-centered fields: `allocate_field(name, centering="node")`, `Patch.node_shape`,
  `Patch.node_coordinates`.
- `AMRHierarchy(periodic=...)`: axes on which the last cell neighbours the first.
- `NodalPoisson`, a node-centered composite Poisson solver: the five-point Laplacian on
  uniform parts of the mesh, hanging nodes interpolated at coarse-fine interfaces, `Dirichlet`
  and `Neumann` faces, periodic axes, embedded bodies at fixed potentials
  (`EmbeddedDirichlet`, Shortley-Weller stencils), one factorization for many solves, and
  `set_conditions` to change prescribed values without factorizing again.
  `solve_nodal_poisson` is the one-call form.
- `CompositeNodes`: the nodes and leaf cells of a hierarchy, the maps between them and the
  patches, interpolation from and to a level's uniform lattice (`from_level`, `to_level`,
  `evaluation`) and `sample_patches` for patch-wise fields such as a gradient.
- `examples/nodal_electrode.py`.
- `AMRHierarchy.locate(x, y)`: the finest patch that holds each point, as an index into
  `patches` (-1 outside the domain, in the notch of an L; periodic axes wrap), from one lookup
  table per level.
- Markers on the ranks of their patch: `AMRHierarchy.owner(x, y, name)`, the rank whose block of
  field `name` holds the lower corner of each marker's cell (-1 outside the domain), and
  `AMRHierarchy.migrate(x, y, *arrays, name=..., outside="error")`, which sends the markers
  there with `mpiarray.migrate` (call it again on the hierarchy `regrid` returns to follow a
  patch that changed ranks).
- Deposit patch by patch: `AMRHierarchy.deposit(x, y, charge, name)` (bilinear weights into the
  block and its halo) and `AMRHierarchy.accumulate_halos(name)` (the scatter-add: the halos of
  the blocks, then every copy of a node onto its owner copy, the finest patch's, which
  `CompositeNodes.from_patches` reads). The result equals `CompositeNodes.deposit` to
  round-off; patches on several ranks, periodic seams and coarse-fine edges included.
  `patchwork.accumulate.Accumulation` is the schedule.
- `regrid(..., fill_halos=True)` fills the halos of every field afterwards;
  `regrid(..., forbid=...)` (a mask per level or a function of the cell centres) keeps patches
  off cells; `regrid(..., min_patch_size=...)` and `cluster(..., min_size=...)` widen boxes that
  are narrower, into free allowed cells.
- Placement: `AMRHierarchy(placement=f)` with `f(level, box)` returning the ranks, and
  `max_cells_per_rank` to split a large `"balanced"` patch over several of the least loaded
  ranks; `regrid` keeps both.
- Tutorials (executed notebooks in `tutorials/`, published in the docs): a first hierarchy, the
  cell-centered and node-centered Poisson solves, non-rectangular domains, and halos. They replace
  the placeholder tutorial and the hand-written "Node-centered Poisson" page.
- Domains that are not rectangles: `AMRHierarchy(base_boxes=...)` makes the base level a union
  of boxes (an L, a T, a notch). The edges inside the bounding rectangle are the boundary
  `"inner"`, which `NodalPoisson` takes a `Dirichlet` or `Neumann` condition for;
  `solve_poisson` applies its boundary value there too. `CompositeNodes.face_edges` lists the
  cell edges of every part of the boundary. `examples/l_shaped_domain.py`,
  `examples/t_shaped_domain.py`.

- A communicator per patch: `add_patch(..., ranks=...)` and `AMRHierarchy(base_ranks=...)` put
  a patch on one rank or on several, over which mpiarray splits its fields;
  `placement="balanced"` puts each new patch on the rank with the fewest cells. `Patch.ranks`,
  `Patch.comm`, `Patch.is_local`, `AMRHierarchy.local_patches`, `cells_on_rank` and the
  collective `gather(patch, name, root=None)`. Both Poisson solvers and `plot_patches` work
  wherever the patches are. `Patch.local_node_coordinates` for filling node-centered fields.
- Halo exchange between patches: `AMRHierarchy.exchange_halos(name)` fills the halo of every
  patch from the patches of the same level (across periodic faces too), else by bilinear
  interpolation of the level below, and between the ranks of each patch; halo points outside
  the domain are left for the boundary conditions. `AMRHierarchy.restrict(name)` gives coarse
  points under finer patches the fine values (cell means, coinciding nodes), finest level first.
  Both are schedules (`patchwork.halos.HaloExchange`, `Restriction`) built once per field and
  sent with `mpiarray.CopyPlan`, which needs mpiarray's `devel` branch from 2026-10-13 on.
- Regridding: `AMRHierarchy.regrid(tags, efficiency=, buffer=, nesting=, max_patch_size=,
  placement=)` returns a hierarchy with patches over the tagged cells of each level, properly
  nested, with the fields moved over (copied from old patches of the same level, else
  interpolated from the new level below). `gradient_tags` (a field's change across a cell),
  `function_tags` (a function of the position) and `cluster` (Berger-Rigoutsos clustering)
  in `patchwork.regrid`, also exported at the top level. Tutorial "Regridding".
- Conservative fields: `allocate_field(..., conservative=True)` (cell-centered) keeps its integral
  through `regrid`, which restricts it first and fills new cells from the level below with
  limited (MC) slopes: the fine cells of a coarse cell keep its mean, and no new extrema appear.
  `AMRHierarchy.integral(name)` integrates a cell- or node-centered field over the finest cells.
- `examples/regrid_moving_charge.py`: regridding, rebuilding `NodalPoisson` and solving at every
  step of a moving charge, timed against a uniform mesh as fine as the finest patches.
- `plot_patches(grid_linewidth=, grid_alpha=)`: stronger cell lines for small figures, such as
  the frames of an animation. The tutorial publisher turns GIF outputs into animated images.
- `Patch.local_cell_centers(hierarchy, name)` takes the field whose cells are wanted; without
  one, the first cell-centered field (it used the first field of any centering).
- Profiling regions, off by default: halo exchanges, restriction, deposit, migration, regridding,
  tagging and both Poisson solvers record `patchwork.<operation>` scope-profiler regions tagged
  `patchwork`, an opt-in tag that an application enables with `enable_tags=["patchwork"]`,
  `SCOPE_PROFILER_ENABLE_TAGS=patchwork` or `scope-profiler run --enable-tag patchwork`.
  `scope-profiler>=0.7.5` is a new dependency, which uv takes from its `devel` branch until
  0.7.5 is released.

### Changed

- Interpolation from the level below (halos, regridding) extrapolates linearly next to a wall of
  a non-periodic axis instead of dropping the coarse point beyond it, so it is exact for linear
  fields there too.
- A patch must lie within the patches of the level below, but no longer within one of them: it
  may lie over several that touch.
- A `Neumann` gradient is evaluated at the middle of every boundary cell edge instead of at the
  nodes, so that two faces meeting at a corner each keep their own value.
- `plot_patches` colours all patches on one scale and shades node-centered fields between
  their nodes.
- `mpiarray` is taken from its `devel` branch instead of a pinned commit, so that patchwork
  installs next to packages that need a newer `mpiarray`.

## [0.1.0] - 2026-10-05

### Added

- Package layout with a console entry point and pytest tests.
- Astro + Starlight documentation site with executed tutorials and a generated API reference.
- GitHub Actions for tests, ruff, pyright, tutorials, documentation and PyPI publishing.
