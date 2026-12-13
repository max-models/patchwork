"""The NumPy version of the ``solve_source`` kernel (see the Pyccel version)."""


def solve_source(data, charge, weights, constant, start) -> None:
    """Set ``data = charge[start:start + n] * weights + constant``."""
    n = data.shape[0]
    data[:] = charge[start : start + n] * weights + constant
