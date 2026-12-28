"""The NumPy version of the ``cg_dot`` kernel, with its arguments explained."""


def cg_dot(num_threads, a, b, total) -> None:
    """``total[0] = a @ b`` in double precision; ``a`` may be single.

    ``num_threads`` is not used here; the C++ version adds thread by thread, so its rounding
    depends on it.
    """
    total[0] = a.astype(float, copy=False) @ b
