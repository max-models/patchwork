---
title: Examples
description: Notebooks from the tutorials directory, executed and published with their outputs.
sidebar:
  order: 0
---

Step by step, from a first hierarchy to stencils on patches:

1. [A first patch hierarchy](/patchwork/examples/01-first-hierarchy/): the base level,
   patches and the rules they follow, cell- and node-centered fields.
2. [Poisson's equation on cells](/patchwork/examples/02-cell-centered-poisson/): the
   conservative cell-centered solve and its convergence.
3. [Poisson's equation on nodes](/patchwork/examples/03-node-centered-poisson/): faces with
   different conditions, periodic axes, electrodes, solving again, uniform-grid maps, and
   the solver backends (LU, FFT, PETSc).
4. [Domains that are not rectangles](/patchwork/examples/04-non-rectangular-domains/): an L
   and a T, with patches at their inner corners.
5. [Halos: stencils on patches](/patchwork/examples/05-halo-exchange/): halo exchange and
   restriction.
6. [Regridding](/patchwork/examples/06-regridding/): tagging cells, clustering them into
   patches, and patches that follow a moving feature.
7. [Edge space](/patchwork/examples/07-edge-space/): the electric-field space on the edges of the leaf cells.
8. [Three dimensions](/patchwork/examples/08-three-dimensions/): a refined box, the nodal
   Poisson, the face space and the exact sequence, and the curl–curl equation with AMS.
9. [Variable coefficients](/patchwork/examples/09-variable-coefficients/): the operator
   $-\nabla\cdot(\mathsf{K}\nabla\phi)$ of an implicit particle step, with a tensor per leaf
   cell, and the multigrid over the patches that solves it.
10. [Multigrid over patches](/patchwork/examples/10-multigrid-over-patches/): what the multigrid
    saves against the LU on a growing 3D mesh, its iterations as patches are added, and a
    coefficient that changes in every step.
11. [Anisotropic coefficients](/patchwork/examples/11-anisotropic-coefficients/): a tensor turned
    against the grid (a magnetized plasma), with and without its off-diagonal terms, and how far
    the multigrid carries the anisotropy.
12. [Graded axes](/patchwork/examples/12-graded-axes/): cells that grow smoothly away from a wall
    (`axis_nodes`), a boundary layer resolved with a few dozen cells, and grading combined with
    patches.
13. [Quadtree patches](/patchwork/examples/13-quadtree-patches/): `regrid(method="quadtree")`,
    patches as the equal blocks of a quadtree, refinement by the number of markers per cell
    (`marker_tags`), and how much of the mesh a regrid keeps.
14. [Halo interpolation](/patchwork/examples/14-halo-interpolation/): bilinear and quadratic
    halos from the level below, and the error of the Laplacian of a node potential at a
    coarse-fine edge with each.
15. [Fields on the spaces](/patchwork/examples/15-fields-on-spaces/): the de Rham interpolants
    and the L² projection of given fields, edge and face fields on the staggered patch fields,
    the compiled face gather at markers, and the curl–curl equation on the rings of an r–z mesh.
16. [Mapped domains](/patchwork/examples/16-mapped-domains/): the annulus as a coordinate map,
    its grid drawn in the plane, cell volumes, the mass weights of the metric, a vacuum
    potential solved on it, a probe in a tokamak mesh, a mesh on the flux surfaces of a tokamak
    (`FluxSurfaceMap`), and the identity map that keeps the Cartesian path bit for bit.
17. [Output and restart](/patchwork/examples/17-output-and-restart/): a hierarchy and its fields
    in one HDF5 file, a restart on another number of ranks, and a level or a patch as an
    xarray dataset.
18. [Solver backends](/patchwork/examples/18-solver-backends/): LU, FFT, `"auto"` and PETSc on
    one problem with a known discrete solution, what a backend refuses, and a singular operator.
19. [Floating conductors](/patchwork/examples/19-floating-conductors/): a cylinder in a uniform
    field and a slab made of leaf cells, whose potentials are unknowns of the solve.
20. [Axisymmetric solves](/patchwork/examples/20-axisymmetric-solves/): `CellOperator` on the rings
    of an r–z mesh, a potential in a can and the skin effect in a conducting rod.
21. [Conservation across patches](/patchwork/examples/21-conservation-across-patches/): an
    advected pulse with and without the flux register, and the order of the scheme with it.
22. [Graded lines](/patchwork/examples/22-graded-lines/): `Line`, a 1D mesh of sorted nodes, for a
    sheath resolved by cells that shrink toward the wall, and the line of a refined hierarchy.
23. [Fused deposit and gather](/patchwork/examples/23-fused-marker-deposit/): the linear
    marker deposit and gather of all patches in one compiled call, exact charge across seam
    and patch faces, and the adjoint identity.

23. [Cut cells on patches](/patchwork/examples/23-cut-cells/): `CutCellGeometry`
    gives leaf-cell fluid fractions, face apertures, centroids and marker membership
    for a disc across a refined patch and a sphere in 3D.
24. [Cut-cell diffusion](/patchwork/examples/24-cut-cell-operator/): `CutCellOperator`
    solves diffusion around a disc with cut-face boundary conditions and conservative
    sliver merging, showing second-order convergence, the conservation balance and the
    solution on the fluid cut cells.
25. [Cut-cell solvers, conductors and markers](/patchwork/examples/25-cut-cell-solvers-markers/):
    `CellOperator` with cut cells, a floating conductor with its flux source, the LU/GMRES/PETSc
    backends and Q0 marker deposit/gather that keeps charge only in the fluid.
27. [Joined domains](/patchwork/examples/27-joined-domains/): a round core and a refined Cartesian
    edge as one problem, the flux through the joins, and heat conduction along circular field lines.

### Fields on uniform grids

- [Getting started with fields](/patchwork/examples/getting-started/): create, fill, evaluate,
  plot and combine fields on a uniform grid.
- [Gather and scatter](/patchwork/examples/gather-and-scatter/): deposit markers and
  interpolate the field at them, with linear, quadratic or your own weights.
- [MPI and halos](/patchwork/examples/mpi-and-halos/): fields split over ranks, deposits
  across block edges and gathers near them.
- [The kernels](/patchwork/examples/kernels/): the compiled kernels, their versions, how one is
  chosen and calling them directly.
- [Prescribed fields](/patchwork/examples/prescribed-fields/): the electric field of a given
  potential, evaluated anywhere.

Deposits of markers:

- [Cloud-in-cell density](/patchwork/examples/cloud-in-cell-density/): a 1D Maxwellian cloud, its
  exact total and its noise.
- [Beam density in 2D](/patchwork/examples/beam-density/): a tilted beam, raw and smoothed.
- [Periodic axis](/patchwork/examples/periodic-axis/): a ring of markers across the seam.
- [Fields in 3D](/patchwork/examples/fields-in-3d/): a hollow cloud, in planes and along a line.
- [Velocity moments](/patchwork/examples/velocity-moments/): density, flow, temperature and heat
  flux from one deposit.
- [Weightings and grid noise](/patchwork/examples/weightings-and-noise/): stencils from the nearest
  node to the cubic spline, and one written in NumPy.
- [Smoothing filters](/patchwork/examples/smoothing-filters/): what each filter does to each
  wavelength.

Fields and markers in them:

- [Gather accuracy](/patchwork/examples/gather-accuracy/): second order in 1D, 2D and 3D.
- [Adjoint deposit and gather](/patchwork/examples/adjoint-deposit-gather/): the identity, and a
  marker without a force on itself.
- [Test particles](/patchwork/examples/test-particles/): a leapfrog pusher in a potential well,
  against the exact orbits.
- [Einzel lens field](/patchwork/examples/einzel-lens-field/): the field of a three-electrode lens.
- [E × B drift](/patchwork/examples/exb-drift/): a drift velocity from field arithmetic.
- [Electrodes from shapes](/patchwork/examples/electrodes-from-shapes/): simgeometry shapes on a
  grid, and Laplace's equation relaxed between them.

Edges, faces, lines and kernels:

- [Edge fields and currents](/patchwork/examples/edge-currents/): a current that changes the charge
  exactly.
- [Field on faces](/patchwork/examples/field-on-faces/): a magnetic field without divergence from its
  vector potential.
- [Deposits on graded lines](/patchwork/examples/graded-line-deposit/): charge and current on cells
  that grow away from a wall.
- [Kernel timings](/patchwork/examples/kernel-timings/): the compiled kernels against NumPy.
- [Patch kernels](/patchwork/examples/patch-kernels/): the kernels for many patches, called directly.

### Showcase

Fires, flows, shocks and crystals, with an animation each; the [Showcase](/patchwork/showcase/) page has their pictures.

- [Wildfire](/patchwork/examples/wildfire/): a fire driven by the wind around lakes and across a river, on a tenth of the cells of a uniform grid.
- [Milk in coffee](/patchwork/examples/coffee-swirl/): a drop of milk, pulled into arms and folded by the eddies of a stirred cup.
- [Kelvin–Helmholtz billows](/patchwork/examples/kelvin-helmholtz/): two layers slide past each other, roll up into billows and merge.
- [Rayleigh–Taylor fingers](/patchwork/examples/rayleigh-taylor/): heavy fluid falls through light fluid in fingers and mushrooms.
- [Smoke ring at a wall](/patchwork/examples/smoke-ring/): a ring hits a dusty wall, lifts a second ring off it and bounces.
- [Drop splash](/patchwork/examples/drop-splash/): a drop falls into a pool: a crown, a crater, and air and water in one solve.
- [Shock diamonds](/patchwork/examples/shock-diamonds/): a supersonic jet leaves its nozzle at twice the pressure of the air.
- [Tsunami run-up](/patchwork/examples/tsunami/): a long wave bends around two islands and floods a ragged coast.
- [Turing patterns](/patchwork/examples/turing-patterns/): five drops of a reacting mixture grow into a labyrinth of stripes.
- [Snowflake growth](/patchwork/examples/snowflake/): a round seed in cold water grows six arms, and the arms grow side arms.
- [Mandelbrot zoom](/patchwork/examples/mandelbrot-zoom/): thirty nested levels around one point, and a flight through all of them.

Every notebook in `tutorials/` is executed when the site is built and published here with its
outputs. Download a notebook from its page to run the steps yourself.

See [Building the docs](/patchwork/development/docs/) for the cell tags that control what
is shown.
