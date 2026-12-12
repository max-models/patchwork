"""The NumPy version of the ``diagonal_solve`` kernel (see ``diagonal_solve_pyccel.py``).

The same arguments and results: the seven passes as matrix products.
"""

import numpy as np


def diagonal_solve(
    data,
    work,
    inverse_volumes,
    forward0,
    forward1,
    forward2t,
    inverse,
    backward2t,
    backward1,
    backward0,
    shape,
) -> None:
    """Replace ``data`` by the solution for ``data / volumes``."""
    n0, n1, n2 = (int(n) for n in shape)
    values = (data * inverse_volumes).reshape(n0, n1, n2)
    values = np.einsum("ik,kjl->ijl", forward0.reshape(n0, n0), values)
    values = np.einsum("jk,ikl->ijl", forward1.reshape(n1, n1), values)
    values = (values @ forward2t.reshape(n2, n2)) * inverse.reshape(n0, n1, n2)
    values = values @ backward2t.reshape(n2, n2)
    values = np.einsum("jk,ikl->ijl", backward1.reshape(n1, n1), values)
    values = np.einsum("ik,kjl->ijl", backward0.reshape(n0, n0), values)
    data[:] = values.reshape(-1)
    work[:] = 0.0
