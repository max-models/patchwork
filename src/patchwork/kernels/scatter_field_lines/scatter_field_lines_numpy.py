"""The NumPy version of the ``scatter_field_lines`` kernel.

The reference of the C++ and CUDA versions (same arguments), run without a C++ compiler.
"""

from typing import TypeVar

import numpy as np

from patchwork.kernels.field_line_cell import field_line_cell
from patchwork.kernels.spline_cell import spline_cell

# the element type of the markers' arrays, for the C++ version too
S = TypeVar("S", "float32", "float64")  # noqa: F821


def scatter_field_lines(
    positions: "S[:,:]",  # noqa: F722
    values: "S[:]",  # noqa: F722
    field: "float[:,:,:]",  # noqa: F722
    twist: "float[:,:]",  # noqa: F722
    lower: float,
    size_s: float,
    size_angle: float,
    size_plane: float,
    degree: int,
) -> None:
    r"""Add the markers' values to the two planes around them, along the field lines.

    A marker at $\varphi$ between the planes $\varphi_k$ and $\varphi_{k+1}$ gives the shares
    linear in $\varphi$ to both, at the angles $\theta - \iota(s)\,(\varphi - \varphi_k)$ and
    $\theta - \iota(s)\,(\varphi - \varphi_{k+1})$ where its line meets them. A value of 0 is left
    out, whatever the position.

    Parameters
    ----------
    positions : np.ndarray
        The logical positions $(s, \theta, \varphi)$, ``(3, N)``; $s$ is clamped to the surfaces,
        the angles are wrapped.
    values : np.ndarray
        The value of every marker, ``(N,)``.
    field : np.ndarray
        The values on the nodes, ``(planes, num_s, num_angle)``, added to.
    twist : np.ndarray
        $\iota = d\theta/d\varphi$ and $d\iota/ds$ on the surfaces, ``(2, num_s)``.
    lower : float
        The label $s$ of the first surface.
    size_s, size_angle, size_plane : float
        The spacings of the surfaces, of the angles and of the planes.
    degree : int
        The degree of the splines in the plane, 1 to 3.
    """
    there = values != 0.0
    if not there.all():
        positions, values = positions[:, there], values[there]
    planes, surfaces, angles = field.shape
    rel, sides, on, share, _, _, _ = field_line_cell(
        positions, twist, planes, angles, lower, (size_s, size_angle, size_plane)
    )
    nodes_s, weights_s = spline_cell(rel, surfaces, 0, degree)
    flat = field.reshape(-1)  # a view
    for plane, part, rel_angle in zip(on, (1.0 - share, share), sides, strict=True):
        nodes, weights = spline_cell(rel_angle, angles, 1, degree)
        for i, wi in zip(nodes_s, weights_s, strict=True):
            for j, wj in zip(nodes, weights, strict=True):
                np.add.at(
                    flat, (plane * surfaces + i) * angles + j, part * wi * wj * values
                )
