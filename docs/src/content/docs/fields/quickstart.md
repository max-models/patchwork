---
title: Quickstart
description: A field, a deposit, a gather and a plot.
---

First, ensure that `patchwork-amr` is [installed](/patchwork/getting-started/installation/), with the
`plot` extra for the plots.

## A field

A `Field` has a mesh and values on its nodes. A `UniformMesh` is a uniform grid (an mpiarray `Grid`),
with the bounds, the spacing and the node positions; several fields share it:

```python
import numpy as np
from patchwork import Field, UniformMesh

mesh = UniformMesh(
    ndim=2, lower_bound=(0.0, 0.0), upper_bound=(0.1, 0.05), num_gridpoints=(101, 51)
)
phi = Field(mesh)
x, y = np.meshgrid(*mesh.get_grid_points(), indexing="ij")
phi.set_field_data(1000.0 * np.exp(-((x - 0.05) ** 2 + (y - 0.025) ** 2) / 1e-4))
E = -phi.gradient()  # two components, V/m
E.mesh is mesh  # True: so is the mesh of every result
```

## On patches

On an `AMRHierarchy` a `Field` has the same operators, ufuncs, `cross`, `dot` and `magnitude`. They run on the nodes of all
patches at once; `on_patch` gives the array of one patch:

```python
from patchwork import AMRHierarchy

mesh = AMRHierarchy(base_shape=(32, 32))
mesh.add_patch(level=1, box=((16, 48), (16, 48)))
E = Field(mesh, num_components=3, name="E")  # registered: mesh.field("E") returns it
B = Field(mesh, num_components=3)  # temporary, as every result is
for patch in mesh.local_patches:
    E.on_patch(patch).local[..., 0] = 1.0
B.set_field_data(0.05, component=2)
drift = E.cross(B) / B.dot(B)
```

Markers, sums and derivatives work there too. A node that several patches share counts once, with its value on the finest patch:

```python
x = np.random.default_rng(0).random((2, 10_000))
v = drift.gather(x)  # from the finest patch at each marker
density = Field(mesh)
density.deposit_density(x, np.full(10_000, 1e-4))
print((density * density.node_volumes()).sum())  # 1.0, the total charge
gradient = density.gradient()  # one component per axis
drift.evaluate(y=0.5)  # xarray values, as below
drift.export("drift.h5")  # Field.load reads the field with its hierarchy
```

A `scatter` ends with `exchange_halos`, as on a grid that is split over ranks. On several ranks each marker must be on the
rank that `mesh.owner(*x, density.storage)` gives. `smooth` is only for uniform grids.

`regrid` moves only the registered fields to the hierarchy it returns. See
[Fields on patches](/patchwork/examples/fields-on-patches/).

## Markers

Positions are component-major, `(ndim, N)`; values `(ncomp, N)`.

```python
positions = np.random.default_rng(0).random((2, 10_000)) * [[0.1], [0.05]]

field_at_markers = E.gather(positions)  # (2, N), the linear gather

density = Field(mesh)  # on the same mesh
density.scatter(positions, np.ones((1, 10_000)))  # the cloud-in-cell deposit
print(density.sum())  # 10000.0: the deposit conserves the total
```

## Looking at it

`evaluate` gives an `xarray.DataArray` of the nodes, a line or a plane; `plot` draws it with
[plasma-plots](https://github.com/max-models/plasma-plots):

```python
profile = phi.evaluate(y=0.025)  # a line along x
phi.plot(name="potential", units="V")  # a map
E.evaluate().plasma.plot.vector(x="x", y="y", stride=5)
```

## Under MPI

The same code splits the grid over the ranks with `comm` and `domain_decomposition`; deposits
are completed with `exchange_halos`, and halos are filled for gathers with `fill_halos`:

```python
from maybempi import MPI

mesh = UniformMesh(
    ndim=2,
    lower_bound=(0.0, 0.0),
    upper_bound=(0.1, 0.05),
    num_gridpoints=(101, 51),
    comm=MPI.COMM_WORLD,
    domain_decomposition=[True, True],
    num_ghost_points=1,
)
density = Field(mesh)
```

See the [MPI and halos](/patchwork/examples/mpi-and-halos/) example, and the
[examples](/patchwork/examples/#deposit-and-gather) for a tutorial on each topic. The
[API reference](/patchwork/api/patchwork/) documents every class and function.

## Profiling

patchwork's coarse operations (`patchwork.Field.gather`, `scatter`, `smooth`,
`gradient`) are [scope-profiler](https://github.com/max-models/scope-profiler) regions with
the opt-in tag `patchwork`: off by default, they cost a fraction of a microsecond per call.
Turn them on with `scope_profiler.setup(enable_tags=["patchwork"])`,
`SCOPE_PROFILER_ENABLE_TAGS=patchwork` or `scope-profiler run --enable-tag patchwork`.
