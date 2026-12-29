"""The NumPy version of the ``gather_line_gradient`` kernel.

The reference of the C++ and CUDA versions (same arguments), run without a C++ compiler.
"""

from typing import TypeVar

import numpy as np

from patchwork.kernels.field_line_cell import field_line_cell
from patchwork.kernels.spline_cell import spline_cell
from patchwork.kernels.spline_edges import along

# the element type of the markers' arrays, for the C++ version too
S = TypeVar("S", "float32", "float64")  # noqa: F821


def gather_line_gradient(
    positions: "S[:,:]",  # noqa: F722
    field: "float[:,:,:]",  # noqa: F722
    result: "S[:,:]",  # noqa: F722
    twist: "float[:,:]",  # noqa: F722
    lower: float,
    size_s: float,
    size_angle: float,
    size_plane: float,
    degree: int,
) -> None:
    r"""The gradient at the markers of the field that `gather_field_lines` interpolates.

    It is the exact one, $(\partial_s, \partial_\theta, \partial_\varphi)$ with the shear of the lines.
    Then $\partial_\varphi + \iota\,\partial_\theta$, the derivative along a line, is the difference of
    the two planes over their spacing.

    Parameters
    ----------
    positions : np.ndarray
        The logical positions $(s, \theta, \varphi)$, ``(3, N)``; $s$ is clamped to the surfaces,
        the angles are wrapped.
    field : np.ndarray
        The values on the nodes, ``(planes, num_s, num_angle)``.
    result : np.ndarray
        The logical components of the gradient at every marker, ``(3, N)``.
    twist : np.ndarray
        $\iota = d\theta/d\varphi$ and $d\iota/ds$ on the surfaces, ``(2, num_s)``.
    lower : float
        The label $s$ of the first surface.
    size_s, size_angle, size_plane : float
        The spacings of the surfaces, of the angles and of the planes.
    degree : int
        The degree of the splines in the plane, 1 to 3.
    """
    planes, surfaces, angles = field.shape
    rel, sides, on, share, distance, pitch, shear = field_line_cell(
        positions, twist, planes, angles, lower, (size_s, size_angle, size_plane)
    )
    nodes_s, weights_s = spline_cell(rel, surfaces, 0, degree)
    edges_s, slopes_s, exists = along(rel, surfaces, False, degree)
    in_s, in_angle, across = (np.zeros(rel.shape) for _ in range(3))
    shares, signs = (1.0 - share, share), (-1.0, 1.0)
    for side, (plane, part) in enumerate(zip(on, shares, strict=True)):
        nodes, weights = spline_cell(sides[side], angles, 1, degree)
        edges, slopes, _ = along(sides[side], angles, True, degree)
        value, along_s, along_angle = (np.zeros(rel.shape) for _ in range(3))
        for i, wi in zip(nodes_s, weights_s, strict=True):
            for j, wj in zip(nodes, weights, strict=True):
                value += wi * wj * field[plane, i, j]
            for j, wj in zip(edges, slopes, strict=True):
                after = np.where(j + 1 == angles, 0, j + 1)
                rise = field[plane, i, after] - field[plane, i, j]
                along_angle += wi * wj * rise
        for i, wi, there in zip(edges_s, slopes_s, exists, strict=True):
            for j, wj in zip(nodes, weights, strict=True):
                rise = field[plane, i + 1, j] - field[plane, i, j]
                along_s += np.where(there, wi * wj * rise, 0.0)
        along_angle /= size_angle
        in_angle += part * along_angle
        in_s += part * (along_s / size_s - shear * distance[side] * along_angle)
        across += signs[side] * value
    result[0] = in_s
    result[1] = in_angle
    result[2] = across / size_plane - pitch * in_angle
