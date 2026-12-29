---
title: Fields
description: Fields on uniform grids, with compiled gather and scatter, weightings, splines and face fields.
---

Patchwork's `patchwork.fields` holds `Field`, a scalar or vector field on the nodes of a
`UniformMesh`, a uniform 1D, 2D or 3D grid split over MPI ranks, or of the patches of an `AMRHierarchy`, together with the compiled `Weighting`
kernels that deposit marker values onto the nodes and gather the field at marker positions.
The same package provides the B-spline weightings and `splines(p)` shapes, edge
`EdgeWeighting`s, `LineGrid` for graded lines and `FaceField` for a divergence-free field on
faces from its vector potential. These tools live in patchwork so that the same algebra,
weightings and kernels serve uniform fields and the meshes of an `AMRHierarchy`.

- [Quickstart](/patchwork/fields/quickstart/): a field, a deposit, a gather and a plot.
- [Live demo](/patchwork/fields/live-demo/): the field demo running in the browser with Pyodide.
- [Numerics overview](/patchwork/numerics/): the shape functions, the deposit and gather, the
  edge and face spaces, and the method cards.
- [Examples](/patchwork/examples/): the fields notebooks, from getting started to MPI halos,
  kernels and prescribed fields.
