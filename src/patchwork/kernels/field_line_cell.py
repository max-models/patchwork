"""Where the field line of a marker meets the two planes around it, for the NumPy kernels.

The NumPy version of ``field_line_cell.hpp`` (C++) and ``field_line_cell.cuh`` (CUDA).
"""

import numpy as np


def field_line_cell(
    positions: np.ndarray,
    twist: np.ndarray,
    planes: int,
    num_angle: int,
    lower: float,
    cell_size: tuple[float, float, float],
) -> tuple:
    r"""The two planes around every marker and the points of its field line on them.

    Parameters
    ----------
    positions : np.ndarray
        $(s, \theta, \varphi)$, ``(3, N)``.
    twist : np.ndarray
        $\iota = d\theta/d\varphi$ of the lines and $d\iota/ds$ on the surfaces, ``(2, num_s)``.
    planes, num_angle : int
        The number of planes in a period of $\varphi$ and of nodes in $\theta$.
    lower : float
        The label of the first surface.
    cell_size : tuple of float
        The spacings of the surfaces, of the angles and of the planes.

    Returns:
    -------
    tuple
        The position in cells along s; along $\theta$ on the plane behind and on the one
        ahead; the two planes; the share of the one ahead; the angles $\varphi$ from both
        planes to the marker; $\iota$ and $d\iota/ds$ at the marker.
    """
    s, angle, turn = positions.astype(np.float64)
    surfaces = twist.shape[1]
    rel = np.clip((s - lower) / cell_size[0], 0.0, surfaces - 1.0)
    cell = np.minimum(rel.astype(np.int64), surfaces - 2)
    x = rel - cell
    left, right = twist[0, cell], twist[0, cell + 1]
    slope, after = cell_size[0] * twist[1, cell], cell_size[0] * twist[1, cell + 1]
    rise = right - left
    # the cubic with the values and slopes of the two surfaces
    second, third = 3.0 * rise - 2.0 * slope - after, slope + after - 2.0 * rise
    pitch = left + x * (slope + x * (second + x * third))
    shear = (slope + x * (2.0 * second + 3.0 * x * third)) / cell_size[0]
    along = turn / cell_size[2]
    along = np.clip(along - planes * np.floor(along / planes), 0.0, planes)
    first = np.minimum(along.astype(np.int64), planes - 1)
    share = along - first
    behind, ahead = share * cell_size[2], (share - 1.0) * cell_size[2]
    on_first = (angle - pitch * behind) / cell_size[1]
    on_next = (angle - pitch * ahead) / cell_size[1]
    following = np.where(first + 1 == planes, 0, first + 1)
    return (
        rel,
        (
            on_first - num_angle * np.floor(on_first / num_angle),
            on_next - num_angle * np.floor(on_next / num_angle),
        ),
        (first, following),
        share,
        (behind, ahead),
        pitch,
        shear,
    )
