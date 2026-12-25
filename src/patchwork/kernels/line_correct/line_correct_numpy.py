"""The NumPy version of the ``line_correct`` kernel (see ``line_correct_pyccel.py``).

The same arguments and results.
"""


def line_correct(data, left, right, before, after) -> None:
    """Add the responses to the values beyond the ends."""
    modes = before.shape[0]
    values = data.reshape(-1, modes)
    values += before * left.reshape(values.shape)
    values += after * right.reshape(values.shape)
