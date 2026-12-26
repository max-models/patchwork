"""Trilinear deposit of marker values onto a 3D grid, any number of components.

The Pyccel version (CPU) of the ``scatter_linear_3d`` kernel; ``scatter_linear_3d_cuda.cu`` next to
this file is the CUDA version (GPU), with the same arguments.  Both are loaded
by `patchwork.kernels.catalog`; this file is compiled with Pyccel there.

With OpenMP the markers are split over the threads in contiguous chunks, each
depositing into its own buffer, and the buffers are summed into ``field``: no
atomic updates, and the result is reproducible for a given number of threads (the
summation order, hence the last bits, differs from the serial one). A thread's
buffer covers only the x-planes its markers touch: markers sorted by cell
(e.g. picnic's ``Markers.sort_by_cell``) give each thread a narrow
band of planes, so zeroing and summing the buffers costs about one grid instead
of one grid per thread; unsorted markers give each thread the whole grid, as
before. On a periodic x axis the band runs past the last plane (``num_x`` is
plane 0 again) and is folded back in the sum. Few markers are deposited serially.

``positions`` is ``(3, N)`` and ``values`` ``(components, N)`` (component-major), both
float32 or both float64 (the type variable ``S``): the elements are read as double and the
arithmetic, like the field, is float64.
"""

from typing import TypeVar

import numpy as np
from pyccel.stdlib.internal.openmp import omp_get_max_threads

from patchwork.kernels.linear_cell_pyccel import (
    cell_fraction,
    clamped_left_node,
    left_node,
    next_node,
    periodic_position,
    wrapped_position,
)

# The markers' element type: float32 or float64 (the field and the arithmetic are float64).
S = TypeVar("S", "float32", "float64")

# Fewest markers worth the per-thread buffers.
MIN_PARALLEL_MARKERS = 20000


def _scatter_chunk_3d(
    positions: "S[:,:]",  # noqa: F821
    values: "S[:,:]",  # noqa: F821
    buffer: "float[:,:]",
    offset: int,
    first_plane: int,
    wrap: int,
    first: int,
    last: int,
    lower_x: float,
    lower_y: float,
    lower_z: float,
    cell_size_x: float,
    cell_size_y: float,
    cell_size_z: float,
    num_x: int,
    num_y: int,
    num_z: int,
    periodic_x: int,
    periodic_y: int,
    periodic_z: int,
) -> None:
    """Deposit the markers ``first`` to ``last`` into the rows ``offset`` onward of ``buffer``.

    Row ``offset`` of ``buffer`` is the first row of x-plane ``first_plane``.
    With ``wrap`` 1 the right x-node of a periodic axis wraps to plane 0 (the
    buffer is the whole grid); with 0 it is plane ``num_x`` of the band.
    """
    num_components = values.shape[0]
    # Multiplying by the inverse spacing, and the cell in one form for bounded and
    # periodic axes (`clamped_left_node`, `next_node`): the general helpers' periodic
    # flag would cost both arms of their conditionals for every marker.
    inverse_x = 1.0 / cell_size_x
    inverse_y = 1.0 / cell_size_y
    inverse_z = 1.0 / cell_size_z
    last_x = num_x - 2 + periodic_x
    last_y = num_y - 2 + periodic_y
    last_z = num_z - 2 + periodic_z
    # the right x-node wraps to plane 0 only in a whole-grid buffer (a band runs on to
    # plane num_x): one past the last node otherwise
    wrap_x = num_x if wrap == 1 else num_x + 1
    if num_components == 1:
        # the charge deposit: one value, no loop over components
        for marker in range(first, last):
            single = float(values[0, marker])
            # a zero-weight marker (a dead one left in storage) deposits nothing,
            # whatever its position (a NaN position times zero would still be NaN)
            if single == 0.0:
                continue
            rel_x = wrapped_position(
                (float(positions[0, marker]) - lower_x) * inverse_x, num_x, periodic_x
            )
            i_left = clamped_left_node(rel_x, last_x)
            fx = cell_fraction(rel_x, i_left)
            i_right = next_node(i_left, wrap_x)
            rel_y = wrapped_position(
                (float(positions[1, marker]) - lower_y) * inverse_y, num_y, periodic_y
            )
            j_left = clamped_left_node(rel_y, last_y)
            fy = cell_fraction(rel_y, j_left)
            j_right = next_node(j_left, num_y)
            rel_z = wrapped_position(
                (float(positions[2, marker]) - lower_z) * inverse_z, num_z, periodic_z
            )
            k_left = clamped_left_node(rel_z, last_z)
            fz = cell_fraction(rel_z, k_left)
            k_right = next_node(k_left, num_z)
            gx = 1.0 - fx
            gy = 1.0 - fy
            gz = 1.0 - fz
            w00 = gx * gy
            w01 = gx * fy
            w10 = fx * gy
            w11 = fx * fy
            r00 = offset + ((i_left - first_plane) * num_y + j_left) * num_z
            r01 = offset + ((i_left - first_plane) * num_y + j_right) * num_z
            r10 = offset + ((i_right - first_plane) * num_y + j_left) * num_z
            r11 = offset + ((i_right - first_plane) * num_y + j_right) * num_z
            buffer[r00 + k_left, 0] += w00 * gz * single
            buffer[r00 + k_right, 0] += w00 * fz * single
            buffer[r01 + k_left, 0] += w01 * gz * single
            buffer[r01 + k_right, 0] += w01 * fz * single
            buffer[r10 + k_left, 0] += w10 * gz * single
            buffer[r10 + k_right, 0] += w10 * fz * single
            buffer[r11 + k_left, 0] += w11 * gz * single
            buffer[r11 + k_right, 0] += w11 * fz * single
        return
    for marker in range(first, last):
        # a zero-weight marker (a dead one left in storage) deposits nothing,
        # whatever its position (a NaN position times zero would still be NaN)
        deposit = False
        for component in range(num_components):
            if values[component, marker] != 0.0:
                deposit = True
        if not deposit:
            continue
        rel_x = wrapped_position(
            (float(positions[0, marker]) - lower_x) * inverse_x, num_x, periodic_x
        )
        i_left = clamped_left_node(rel_x, last_x)
        fx = cell_fraction(rel_x, i_left)
        i_right = next_node(i_left, wrap_x)
        rel_y = wrapped_position(
            (float(positions[1, marker]) - lower_y) * inverse_y, num_y, periodic_y
        )
        j_left = clamped_left_node(rel_y, last_y)
        fy = cell_fraction(rel_y, j_left)
        j_right = next_node(j_left, num_y)
        rel_z = wrapped_position(
            (float(positions[2, marker]) - lower_z) * inverse_z, num_z, periodic_z
        )
        k_left = clamped_left_node(rel_z, last_z)
        fz = cell_fraction(rel_z, k_left)
        k_right = next_node(k_left, num_z)
        gx = 1.0 - fx
        gy = 1.0 - fy
        gz = 1.0 - fz
        w00 = gx * gy
        w01 = gx * fy
        w10 = fx * gy
        w11 = fx * fy
        r00 = offset + ((i_left - first_plane) * num_y + j_left) * num_z
        r01 = offset + ((i_left - first_plane) * num_y + j_right) * num_z
        r10 = offset + ((i_right - first_plane) * num_y + j_left) * num_z
        r11 = offset + ((i_right - first_plane) * num_y + j_right) * num_z
        for component in range(num_components):
            value = float(values[component, marker])
            buffer[r00 + k_left, component] += w00 * gz * value
            buffer[r00 + k_right, component] += w00 * fz * value
            buffer[r01 + k_left, component] += w01 * gz * value
            buffer[r01 + k_right, component] += w01 * fz * value
            buffer[r10 + k_left, component] += w10 * gz * value
            buffer[r10 + k_right, component] += w10 * fz * value
            buffer[r11 + k_left, component] += w11 * gz * value
            buffer[r11 + k_right, component] += w11 * fz * value


def _x_planes(
    positions: "S[:,:]",  # noqa: F821
    first: int,
    last: int,
    lower_x: float,
    cell_size_x: float,
    num_x: int,
    periodic_x: int,
) -> "tuple[int, int]":
    """The first x-plane and the number of planes the markers ``first`` to ``last`` touch.

    The band covers the left x-node of every marker (also the zero-value ones
    that deposit nothing, so the scan reads only ``positions[0]``) and the node
    after it, without the periodic wrap: up to plane ``num_x``. ``(0, 0)`` for
    no markers.
    """
    lowest = num_x
    highest = -1
    inverse_x = 1.0 / cell_size_x
    for marker in range(first, last):
        # the left x-node of _scatter_chunk_3d, compared without min/max
        rel_x = (float(positions[0, marker]) - lower_x) * inverse_x
        # a NaN or infinite position (a zero-value marker, which deposits nothing) has
        # no plane: int() of it is undefined in C, and the band would be garbage
        if not (rel_x > -1.0e300 and rel_x < 1.0e300):
            continue
        if periodic_x == 1:
            rel_x = periodic_position(rel_x, num_x)
        i_left = left_node(rel_x, num_x, periodic_x)
        if i_left < lowest:
            lowest = i_left
        if i_left > highest:
            highest = i_left
    if highest < 0:
        return 0, 0
    return lowest, highest + 2 - lowest


def scatter_linear_3d(
    positions: "S[:,:]",  # noqa: F821
    values: "S[:,:]",  # noqa: F821
    field: "float[:,:]",
    lower_x: float,
    lower_y: float,
    lower_z: float,
    cell_size_x: float,
    cell_size_y: float,
    cell_size_z: float,
    num_x: int,
    num_y: int,
    num_z: int,
    periodic_x: int,
    periodic_y: int,
    periodic_z: int,
) -> None:
    """Deposit ``values`` (components, N) onto ``field``.

    ``field`` is the grid ``(nx, ny, nz, components)`` reshaped to
    ``(nx * ny * nz, components)``: cell ``(i, j, k)`` is row ``(i * ny + j) * nz + k``.
    """
    num_markers = positions.shape[1]
    num_rows = field.shape[0]
    num_components = field.shape[1]
    num_threads = int(omp_get_max_threads())
    if num_threads == 1 or num_markers < MIN_PARALLEL_MARKERS or num_markers < num_rows:
        _scatter_chunk_3d(
            positions,
            values,
            field,
            0,
            0,
            1,
            0,
            num_markers,
            lower_x,
            lower_y,
            lower_z,
            cell_size_x,
            cell_size_y,
            cell_size_z,
            num_x,
            num_y,
            num_z,
            periodic_x,
            periodic_y,
            periodic_z,
        )
    else:
        plane = num_y * num_z
        chunk = (num_markers + num_threads - 1) // num_threads
        first_planes = np.zeros(num_threads, dtype=int)
        num_planes = np.zeros(num_threads, dtype=int)
        # a loop over the shares: the team may be smaller than asked for
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(first, last, band_first, band_planes) schedule(static)
        # fmt: on
        for thread in range(num_threads):
            first = min(thread * chunk, num_markers)
            last = min(first + chunk, num_markers)
            band_first, band_planes = _x_planes(
                positions, first, last, lower_x, cell_size_x, num_x, periodic_x
            )
            first_planes[thread] = band_first
            num_planes[thread] = band_planes
        offsets = np.zeros(num_threads, dtype=int)
        total_planes = 0
        for thread in range(num_threads):
            offsets[thread] = total_planes * plane
            total_planes += num_planes[thread]
        buffer = np.zeros((max(total_planes, 1) * plane, num_components))
        # a loop over the shares: the team may be smaller than asked for
        # fmt: off
        #$ omp parallel for num_threads(num_threads) private(first, last) schedule(static)
        # fmt: on
        for thread in range(num_threads):
            first = min(thread * chunk, num_markers)
            last = min(first + chunk, num_markers)
            _scatter_chunk_3d(
                positions,
                values,
                buffer,
                offsets[thread],
                first_planes[thread],
                0,
                first,
                last,
                lower_x,
                lower_y,
                lower_z,
                cell_size_x,
                cell_size_y,
                cell_size_z,
                num_x,
                num_y,
                num_z,
                periodic_x,
                periodic_y,
                periodic_z,
            )
        # the buffer rows that hold each x-plane, in thread order (so the sum is
        # reproducible); a band past the last plane wraps to the first ones
        starts = np.zeros((num_x, 2 * num_threads), dtype=int)
        num_starts = np.zeros(num_x, dtype=int)
        for thread in range(num_threads):
            for band_plane in range(num_planes[thread]):
                x_plane = (first_planes[thread] + band_plane) % num_x
                starts[x_plane, num_starts[x_plane]] = (
                    offsets[thread] + band_plane * plane
                )
                num_starts[x_plane] += 1
        # fmt: off
        #$ omp parallel for private(row, component, total, index) schedule(dynamic, 1)
        # fmt: on
        for x_plane in range(num_x):
            for row in range(plane):
                for component in range(num_components):
                    total = 0.0
                    for index in range(num_starts[x_plane]):
                        total += buffer[starts[x_plane, index] + row, component]
                    field[x_plane * plane + row, component] += total
