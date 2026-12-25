"""The NumPy version of the ``line_sweep`` kernel (see ``line_sweep_pyccel.py``).

The same arguments and results: the sweeps row by row over all modes at once.
"""


def line_sweep(data, upper, inverse, off, modes) -> None:
    """Replace ``data`` by the solution of its systems."""
    values = data.reshape(-1, modes)
    upper = upper.reshape(values.shape)
    inverse = inverse.reshape(values.shape)
    values[0] *= inverse[0]
    for row in range(1, values.shape[0]):
        values[row] -= off * values[row - 1]
        values[row] *= inverse[row]
    for row in range(values.shape[0] - 2, -1, -1):
        values[row] -= upper[row] * values[row + 1]
