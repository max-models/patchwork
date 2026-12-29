"""The NumPy version of the ``map_table_inverse_jacobian`` kernel."""

import numpy as np

from patchwork.kernels.map_table_eval.map_table_eval_numpy import _evaluate


def map_table_inverse_jacobian(
    table: "float[:]",
    positions: "float[:,:]",
    inverse: "float[:,:]",
    nx: int,
    ny: int,
    lower_x: float,
    lower_y: float,
    inverse_hx: float,
    inverse_hy: float,
    periodic_x: int,
    periodic_y: int,
) -> None:
    """Write DF^-1 of the table at the logical positions."""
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
    inverse[0] = jacobian[3] / determinant
    inverse[1] = -jacobian[1] / determinant
    inverse[2] = -jacobian[2] / determinant
    inverse[3] = jacobian[0] / determinant
