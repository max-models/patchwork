"""Device copies of the host arrays that describe a mesh, for kernels on CuPy arrays.

The hierarchy and its spaces keep their geometry (lookup tables, node maps, cell
corners) as NumPy arrays: they are built once on the host. A kernel called with CuPy
points needs them on the device; `DeviceCopies` makes each copy once and keeps it while
the host array it came from stays the same object.
"""

from __future__ import annotations

from typing import Any

import cunumpy as xp
import numpy as np


def on_device(*arrays: Any) -> bool:
    """Whether any of ``arrays`` is a device (CuPy) array.

    Parameters
    ----------
    *arrays : Any
        Arrays, or other values (ignored).

    Returns:
    -------
    bool
        True if at least one is a CuPy array.
    """
    return any(xp.is_gpu(array) for array in arrays)


def array_module(*arrays: Any) -> Any:
    """The array module (NumPy or CuPy) of ``arrays``: CuPy if any is on the device.

    Parameters
    ----------
    *arrays : Any
        Arrays, or other values (ignored).

    Returns:
    -------
    module
        ``array_api_compat``'s numpy or cupy namespace.
    """
    for array in arrays:
        if xp.is_gpu(array):
            return xp.get_array_module(array)
    import numpy as np

    return np


def _to_device(host: Any) -> Any:
    """CuPy copies of an array or of the arrays in nested tuples."""
    if isinstance(host, tuple):
        return tuple(_to_device(item) for item in host)
    if isinstance(host, np.ndarray):
        return xp.to_cupy(host)
    return host  # a number or a slice


class DeviceCopies:
    """Device copies of host arrays, made once per host array.

    ``copies.get(key, host)`` returns the device copy of ``host`` (an array or a
    tuple of arrays) stored under ``key``, and copies again only when ``host`` is
    not the object it was made from (the owner rebuilt it).
    """

    def __init__(self) -> None:
        self._copies: dict[Any, tuple[Any, Any]] = {}

    def get(self, key: Any, host: Any) -> Any:
        """The device copy of ``host``, an array or a tuple of arrays.

        Parameters
        ----------
        key : Any
            Name of the copy.
        host : array or tuple of arrays
            The host arrays (tuples may nest).

        Returns:
        -------
        array or tuple of arrays
            Their CuPy copies.
        """
        entry = self._copies.get(key)
        if entry is None or entry[0] is not host:
            entry = (host, _to_device(host))
            self._copies[key] = entry
        return entry[1]

    def clear(self) -> None:
        """Drop every copy."""
        self._copies.clear()
