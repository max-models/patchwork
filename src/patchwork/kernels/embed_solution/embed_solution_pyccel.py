"""The potential on all nodes from the solution, on the OpenMP threads.

The Pyccel version (CPU) of the ``embed_solution`` kernel; ``embed_solution_numpy.py`` is
the NumPy version with the same arguments. The prescribed values everywhere but on the
unknowns, which are the solution: the copy of the values, the assignment of the unknowns and
the cast into the model's float type of three NumPy calls, in one pass.
"""

from typing import TypeVar

S = TypeVar("S", "float32", "float64")  # noqa: F821 -- Pyccel types


def embed_solution(
    out: "S[:]", solution: "float[:]", values: "float[:]", start: int
) -> None:
    """Set ``out[i] = solution[i - start]`` on the unknowns, ``values[i]`` elsewhere."""
    stop = start + solution.shape[0]
    # fmt: off
    #$ omp parallel for schedule(static)
    # fmt: on
    for i in range(out.shape[0]):
        if i >= start and i < stop:
            out[i] = solution[i - start]
        else:
            out[i] = values[i]
