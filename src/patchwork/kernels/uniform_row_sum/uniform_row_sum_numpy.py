"""The NumPy version of ``uniform_row_sum`` (see ``uniform_row_sum_pyccel.py``)."""


def uniform_row_sum(source, samples, result) -> None:
    """Write the mean of ``source[samples[row, :]]`` to ``result[row]``."""
    if samples.shape[0] == 0:
        return
    width = samples.shape[1]
    result[:] = source[samples].sum(axis=1) * (1.0 / width)
