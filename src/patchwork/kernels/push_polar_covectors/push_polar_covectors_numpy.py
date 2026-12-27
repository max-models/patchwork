"""The NumPy version of the ``push_polar_covectors`` kernel.

The reference of the C++ and CUDA versions (same arguments), run without a C++ compiler.
"""

from typing import TypeVar

import numpy as np

from patchwork.kernels.spline_cell import spline_cell
from patchwork.kernels.spline_edges import along

# the element type of the markers' arrays, for the C++ version too
S = TypeVar("S", "float32", "float64")  # noqa: F821


def push_polar_covectors(
    positions: "S[:,:]",  # noqa: F722
    covectors: "S[:,:]",  # noqa: F722
    result: "S[:,:]",  # noqa: F722
    circle: "float[:,:]",  # noqa: F722
    cell_size: float,
    degree: int,
    minor_radius: float,
    elongation: float,
    triangularity: float,
    major_radius: float,
    toroidal: int,
) -> None:
    r"""Turn logical covectors at the markers into physical vectors: $DF^{-\top} e$.

    The map is that of `patchwork.PolarSplineMap`: the disc $(p, q) = s\,(v_c, v_s)(\theta)$
    with the periodic splines $v_c, v_s$ of the coefficients ``circle``, the shaping
    $R = R_0 + a (p - \delta q^2)$, $Z = \kappa a q$, and in 3D a straight third axis or the
    toroidal angle. The angular part of the covector is divided by $s$, so $s$ must not be
    0: a gradient of a polar spline has an angular part of order $s$ there.

    Parameters
    ----------
    positions : np.ndarray
        The logical positions $(s, \theta[, z])$, ``(ndim, N)``, with $s > 0$.
    covectors : np.ndarray
        The logical components $(e_s, e_\theta[, e_z])$, ``(ndim, N)``.
    result : np.ndarray
        The physical components $(R, Z)$, $(R, Z, z)$ or, on the torus, $(x, y, z)$,
        ``(ndim, N)``. It may be ``covectors``.
    circle : np.ndarray
        The spline coefficients of $v_c$ and $v_s$, ``(2, num_angle)``.
    cell_size : float
        The angle between two coefficients.
    degree : int
        The degree of the splines, 2 or 3.
    minor_radius, elongation, triangularity, major_radius : float
        The shape $a$, $\kappa$, $\delta$ and $R_0$.
    toroidal : int
        1 if the third axis is the toroidal angle, 0 if it is straight.
    """
    ndim = positions.shape[0]
    s = positions[0].astype(np.float64)
    num = circle.shape[1]
    rel = positions[1].astype(np.float64) / cell_size
    nodes, weights = spline_cell(rel, num, 1, degree)
    vc = sum(w * circle[0, k] for k, w in zip(nodes, weights, strict=True))
    vs = sum(w * circle[1, k] for k, w in zip(nodes, weights, strict=True))
    edges, slopes, _ = along(rel, num, True, degree)
    dc, ds = np.zeros_like(rel), np.zeros_like(rel)
    for k, w in zip(edges, slopes, strict=True):
        after = (k + 1) % num
        dc += w * (circle[0, after] - circle[0, k]) / cell_size
        ds += w * (circle[1, after] - circle[1, k]) / cell_size
    along_s = covectors[0].astype(np.float64)
    along_angle = covectors[1] / s
    inverse = 1.0 / (vc * ds - vs * dc)
    in_p = (ds * along_s - vs * along_angle) * inverse
    in_q = (vc * along_angle - dc * along_s) * inverse
    p, q = s * vc, s * vs
    in_radius = in_p / minor_radius
    in_height = (in_q + 2.0 * triangularity * q * in_p) / (elongation * minor_radius)
    if ndim == 3 and toroidal == 1:
        radius = major_radius + minor_radius * (p - triangularity * q * q)
        turn = covectors[2] / radius
        angle = positions[2].astype(np.float64)
        cosine, sine = np.cos(angle), np.sin(angle)
        result[0] = in_radius * cosine - turn * sine
        result[1] = -in_radius * sine - turn * cosine
        result[2] = in_height
        return
    if ndim == 3:
        result[2] = covectors[2]
    result[0] = in_radius
    result[1] = in_height
