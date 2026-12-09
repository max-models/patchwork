"""Compiled kernels of patchwork: Pyccel versions, with NumPy versions as the fallback.

Each kernel lives in a folder ``patchwork/kernels/<name>/`` with ``<name>_pyccel.py``
(compiled with Pyccel on its first call, the build cached on disk) and
``<name>_numpy.py`` (used where Pyccel is not installed or the build fails). Both take
the same arguments and give the same results. Pyccel is the optional extra
``patchwork-amr[pyccel]``.
"""

import cunumpy as xp

#: The build cache (``PATCHWORK_KERNEL_CACHE``, by default ``~/.cache/patchwork/kernels``)
#: and the options of every kernel folder: ``KERNEL_PACKAGE.from_folder(__name__)``.
KERNEL_PACKAGE = xp.kernels.KernelPackage("patchwork")


def points_of_charges(args: tuple) -> int:
    """The launch size of a deposit kernel: one thread per charge (its second argument).

    Parameters
    ----------
    args : tuple
        The kernel's arguments: ``points``, ``charges``, ...

    Returns:
    -------
    int
        The number of charges.
    """
    return int(args[1].shape[0])


def nodes_of_stencil(args: tuple) -> int:
    """The launch size of a block stencil kernel: one thread per own node of the block.

    Parameters
    ----------
    args : tuple
        The kernel's arguments: ``shape``, ``ghost``, ``shifts``, ``coef``, ...

    Returns:
    -------
    int
        The number of own nodes (the columns of ``coef``).
    """
    return int(args[3].shape[1])


def fine_nodes(args: tuple) -> int:
    """The launch size of ``block_prolong``: one thread per fine node of the block.

    Parameters
    ----------
    args : tuple
        The kernel's arguments; the sixth is ``active``, one entry per fine node.

    Returns:
    -------
    int
        The number of fine nodes.
    """
    return int(args[5].shape[0])


def coarse_cells(args: tuple) -> int:
    """The launch size of ``block_restrict``: one thread per cell of the coarse box.

    Parameters
    ----------
    args : tuple
        The kernel's arguments; the last is ``coarse``, the coarse box.

    Returns:
    -------
    int
        The number of cells of the coarse box.
    """
    return int(args[-1].shape[0])
