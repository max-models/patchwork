---
title: Installation
description: Create a Python environment and install patchwork.
---

Install the release from PyPI, where the package is called `patchwork-amr` (`patchwork` there
is an unrelated project); the import is `import patchwork`:

```bash
uv add patchwork-amr
```

Or install the package and its requirements from a clone with uv:

```bash
uv sync
```

Run the code with:

```bash
patchwork
```

## Optional extras

| Extra  | Installs                                                |
| ------ | ------------------------------------------------------- |
| `mpi`  | mpi4py, for runs under `mpiexec`                         |
| `petsc` | petsc4py, for `NodalPoisson(backend="petsc")`: the solve distributed over the ranks |
| `plot` | matplotlib and plasma-plots, for `Field.plot` and `plot_patches` |
| `gpu`  | CuPy, for the CUDA kernels of fields and markers on the GPU |
| `metal` | MLX, for the Metal kernels on Apple-silicon Macs        |
| `hdf5` | h5py, for `AMRHierarchy.save` and `load`: output and restart |
| `test` | `pytest`, `pytest-mpi`, `coverage` and the test dependencies |
| `docs` | the notebook runner and griffe for the API reference    |
| `dev`  | formatters and linters, plus the `test` and `docs` extras |

```bash
uv sync --extra dev
```

Pyccel and xarray are core requirements: without a compiler, the NumPy versions of the kernels
run.

## The compiled kernels

The CPU kernels are C++ files compiled the first time they run, with OpenMP, and cached on
disk. Each also has a version for [Pyccel](https://github.com/pyccel/pyccel)
(`cunumpy.kernels.set_host_kernel_implementation("pyccel")`):

| Variable | Default | Effect |
| --- | --- | --- |
| `PATCHWORK_KERNEL_CACHE` | `~/.cache/patchwork/kernels` | where the compiled kernels are kept |
| `PATCHWORK_OPENMP` | `1` | `0` builds them without OpenMP |
| `OMP_NUM_THREADS` | all cores | threads per process; under MPI, the cores per rank |

The compiled kernels use all threads of `OMP_NUM_THREADS` where there is enough work: halo
exchanges and restrictions from about 10,000 values on, and the cell solver of
`CellOperator(backend="multigrid")` on levels of at least 16384 cells. Smaller ones run on one
thread, since waking the threads would take longer; the assembly of the operator does too. The
first threaded call of a process also starts the threads, about 1 ms for 20 of them.

Halo and restriction values are the same to the last bit at every thread count. The sums of the
solver are added per thread: the result repeats bit by bit at one thread count and differs by
round-off, within the solver's tolerance, between counts.

A process forked from Python runs every kernel on one thread, because OpenMP threads do not
survive a fork; use the `spawn` start method for children with threads. This needs the devel
branch of cunumpy: with version 0.8.0 the forked process can wait forever. A clone set up with
`uv sync` has it; elsewhere install it with

```bash
uv pip install "cunumpy @ git+https://github.com/max-models/cunumpy@devel"
```

Under MPI, keep ranks × threads at or below the number of cores: with more, the results are as
good, but the threads wait for each other and every step gets much slower.

Compiling needs a C++ compiler. Without one, run the NumPy versions:
`cunumpy.kernels.set_host_kernel_implementation("numpy")`. The fields and their kernels are
documented under [Fields](/patchwork/fields/).

## On a GPU

With CuPy installed (and cunumpy's CuPy backend, `CUNUMPY_BACKEND=cupy`), the fields
of the patches are CuPy arrays, and markers given as CuPy arrays stay on the GPU:
`locate`, `CompositeNodes.deposit`, `AMRHierarchy.deposit` and `interpolate`,
`accumulate_halos`, `exchange_halos` and `restrict` run there, every kernel through
its CUDA version (compiled on its first launch). `NodalPoisson` with
`backend="multigrid"` takes a CuPy source and solves it on the device: conjugate gradients with a V-cycle
whose Chebyshev steps, residuals and transfers are one kernel launch each. Only the residual norm is read
back, once per iteration. The operators are assembled on the host and copied once. With
`smoother="gauss-seidel"` the cycle is one CUDA kernel in a single thread block, which is much slower, and
a problem with embedded bodies (GMRES) is solved on the host.

`CellOperator` with `backend="multigrid"` (or `"auto"` on more than 4096 cells) takes a CuPy source too, also
with embedded bodies, and solves it with the same cycle. The first such solve assembles the operator and its
levels on the host, about 2 s for 0.66 million cells, also where a NumPy source uses the compiled solver, which
needs no assembly. Up to about 200,000 cells the compiled solver on the host is faster than the GPU. The other
backends, complex values, cut cells and fields given by name are solved on the host. A mesh without a coarser
level is a direct solve on the host as well.

The mesh's tables are copied to the device once. Regridding is
decided on the host: the tags are copied there.

`OMP_NUM_THREADS` and `PATCHWORK_OPENMP` do not change the CUDA versions, only the work that
stays on the host. That also holds with one GPU per MPI rank: the ranks × threads of the host
work still have to fit on the cores.

Without a GPU the CUDA versions are tested on the CPU, on cunumpy's fake CuPy with
the launches emulated (`src/patchwork/tests/unit/test_device.py`).

## Optional plotting tools

Install Matplotlib with Patchwork when you want to use `plot_patches` or run the
examples that save figures. SciPy, used by the composite Poisson solver, is installed
as a core dependency:

```bash
uv sync --extra plot
```

For multi-rank runs, install the optional MPI bindings too:

```bash
uv sync --extra mpi --extra plot
```

`mpiarray` uses its serial communicator when MPI is not installed or no MPI
launcher is active. The AMR examples therefore run as ordinary Python scripts.
