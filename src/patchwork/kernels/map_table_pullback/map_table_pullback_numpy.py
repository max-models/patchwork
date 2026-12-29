"""The NumPy version of the ``map_table_pullback`` kernel."""

import numpy as np

from patchwork.kernels.map_table_eval.map_table_eval_numpy import _evaluate


def map_table_pullback(
    table: "float[:]",
    positions: "float[:,:]",
    vectors: "float[:,:]",
    result: "float[:,:]",
    nx: int,
    ny: int,
    lower_x: float,
    lower_y: float,
    inverse_hx: float,
    inverse_hy: float,
    periodic_x: int,
    periodic_y: int,
) -> None:
    """Write ``DF^-1 v`` at the logical positions."""
    jacobian = np.empty((4, int(positions.shape[1])))
    _evaluate(
        table,
        positions,
        None,
        jacobian,
        nx,
        ny,
        lower_x,
        lower_y,
        inverse_hx,
        inverse_hy,
        periodic_x,
        periodic_y,
    )
    determinant = jacobian[0] * jacobian[3] - jacobian[1] * jacobian[2]
    result[0] = (jacobian[3] * vectors[0] - jacobian[1] * vectors[1]) / determinant
    result[1] = (jacobian[0] * vectors[1] - jacobian[2] * vectors[0]) / determinant
