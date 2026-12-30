---
title: Testing
description: The test suite, serially and under MPI, and what each part checks.
---

```bash
make test                                                              # serially
mpiexec -n 2 .venv/bin/python -m pytest --with-mpi src/patchwork/tests/fields src/patchwork/tests/kernels  # under MPI
```

| Directory | Checks |
| --- | --- |
| `src/patchwork/tests/fields` | `Field` on one process: construction, data access, gather and scatter, arithmetic, gradients, smoothing, I/O, evaluation, plotting, and the method cards |
| `src/patchwork/tests/fields/parallel` | that results do not depend on the split: deposits with halo exchanges, smoothing over halos, gradients, the algebra against plain arrays, `set_inside`, I/O, run on any number of ranks |
| `src/patchwork/tests/kernels` | each kernel folder has all versions with one signature; C++ and Pyccel against NumPy; the parallel (OpenMP) deposit; the CUDA versions compiled as C++ on the CPU; the Metal versions (on Apple silicon with MLX) |

Tests marked `@pytest.mark.mpi(min_size=2)` run only with `--with-mpi` (pytest-mpi).

| CI run | Serial tests | Under MPI | Tests that start `mpirun`, with PETSc |
| --- | --- | --- | --- |
| pull request into `devel`, push to `devel` | not marked `slow`, on Python 3.13; 3.10 only collects them | the tests marked `mpi`, on 2 ranks | not marked `slow` (mostly 3 ranks), if the solvers, the mesh, the spaces, the kernels or the unit tests change |
| pull request into `main`, push to `main`, nightly run of `devel` | all, on Python 3.10 to 3.13, with coverage | fields and kernels, on 2 and 4 ranks | all |

The checks of a pull request into `devel` have to end within a few minutes. Its serial tests are split over
three jobs, which keep the compiled kernels from one run to the next, on runners with any processor. A pull request
starts from the kernels of `devel`. They are built for any processor with AVX2 (`-march=x86-64-v3`); the
nightly run compiles all of them again, with the default `-march=native`.
Mark a test that takes more than about two seconds with `@pytest.mark.slow`, if faster ones cover the
same code roughly. A test on several numbers of ranks keeps one for the pull requests:
`pytest.param(4, marks=pytest.mark.slow)`. `uv run pytest -n auto -m "not slow"` runs what a pull request into `devel` does. The
tests run on all cores (pytest-xdist), so they must not depend on their order. To run all of them on a
branch, start the `Test Pytest` workflow by hand on it.

The full runs measure the coverage of the serial tests on Python 3.12 of the tests under MPI on
two ranks, and of all ranks and fake-GPU processes that the tests start, together: the job `coverage of all jobs` fails below 95 % (`fail_under` in `pyproject.toml`). The
sources of Pyccel kernels that only run compiled are not counted. One job alone, or `make test`, stays below it and
only reports its number.

When the nightly run fails, it opens an issue with the label `ci-failure`, and the next one that passes
closes it. A night without new commits on `devel` runs nothing.

A test directory must not be called `mpi`: pytest-mpi skips every test whose keywords contain
"mpi" without `--with-mpi`, and the directory name is one of them.
