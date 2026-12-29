"""The NumPy version of the ``stencil_apply`` kernel, with its arguments explained."""

import numpy as np

from patchwork.kernels._stencil_numpy import NUM_ARGUMENTS, System


def stencil_apply(*arguments) -> None:
    """A part of the operator of one system, in double precision.

    The mesh (`patchwork.kernels._stencil_numpy`), then ``system``, ``what``, ``x`` and
    ``out``, two vectors over the nodes of the system. ``what`` is 0 for ``out`` = the
    operator on ``x`` at the unknowns (the links of ``x`` are filled first), 1 for the
    system's part of ``inverse`` (``out`` is work space), 2 for the sum of the linked nodes of
    ``x`` into their sources, in place, 3 for its transpose, the values of the linked nodes,
    and 4 for ``out`` = the transposed interpolation of ``x`` on the next system. The diagonal behind ``inverse`` takes the linked nodes' with their weights: twice
    it bounds the operator.
    """
    mesh, (number, what, x, out) = arguments[:NUM_ARGUMENTS], arguments[NUM_ARGUMENTS:]
    system = System(mesh, number)
    if what == 0:
        system.image(x, out)
    elif what == 1:
        system.irregular(None, out)
        system.reduce(out)
        values = out[system.spots]
        system.inverse[system.places] = np.divide(
            1.0, values, out=np.zeros(values.size), where=values > 0.0
        )
    elif what == 2:
        system.reduce(x)
    elif what == 3:
        system.fill(x)
    else:
        system.restrict(x, System(mesh, number + 1), out)
