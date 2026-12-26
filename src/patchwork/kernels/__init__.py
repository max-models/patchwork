"""Compiled kernels of patchwork: Pyccel, C/C++ and CUDA versions, with NumPy fallbacks.

Each kernel lives in a folder ``patchwork/kernels/<name>/`` with ``<name>_pyccel.py``
(compiled with Pyccel on its first call, the build cached on disk), ``<name>_numpy.py``
(used where Pyccel is not installed or the build fails) and, for many, a CUDA and a
Metal version. All versions take the same arguments and give the same results. The
field kernels and their catalogue are described in `patchwork.kernels.catalog`.
"""

from types import ModuleType
from typing import NoReturn

import cunumpy as xp

#: The build cache (``PATCHWORK_KERNEL_CACHE``, by default ``~/.cache/patchwork/kernels``)
#: and the options of every kernel folder: ``KERNEL_PACKAGE.from_folder(__name__)``.
KERNEL_PACKAGE = xp.kernels.KernelPackage("patchwork")


def no_pyccel(module: ModuleType) -> NoReturn:
    """The ``compile_host`` of a kernel with C++ and NumPy versions only.

    Its ``<name>_pyccel.py`` holds the signature, not a body to run: without this the
    kernel takes that one, before the NumPy version, where there is no C++ compiler.

    Parameters
    ----------
    module : module
        The kernel's ``<name>_pyccel`` module.

    Raises:
    ------
    NotImplementedError
        Always, so that the next version is taken.
    """
    raise NotImplementedError(f"{module.__name__} has no body to compile")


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


def last_size(args: tuple) -> int:
    """The launch size of ``block_restrict``, ``block_cg`` and ``csr_apply``: one thread per element of the last argument.

    Parameters
    ----------
    args : tuple
        The kernel's arguments; the last is the array written (``block_restrict``:
        the coarse box; ``block_cg``: the residual; ``csr_apply``: the result).

    Returns:
    -------
    int
        The number of elements of the last argument.
    """
    return int(args[-1].shape[0])


def rows_of_colour(args: tuple) -> int:
    """The launch size of ``csr_relax``: one thread per row of the colour ``[low, high)``.

    Parameters
    ----------
    args : tuple
        The kernel's arguments: ``ptr``, ``idx``, ``val``, ``low``, ``high``, ...

    Returns:
    -------
    int
        The number of rows.
    """
    return int(args[4]) - int(args[3])
