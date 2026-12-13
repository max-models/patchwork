"""The NumPy version of the ``embed_solution`` kernel (see the Pyccel version)."""


def embed_solution(out, solution, values, start) -> None:
    """Set ``out`` to ``values`` with ``solution`` from ``start`` on."""
    out[:] = values
    out[start : start + solution.shape[0]] = solution
