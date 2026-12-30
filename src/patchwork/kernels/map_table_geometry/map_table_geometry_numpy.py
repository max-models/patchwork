"""The NumPy version of the ``map_table_geometry`` kernel."""

import numpy as np

from patchwork.kernels.map_table_eval.map_table_eval_numpy import _evaluate


def map_table_geometry(
    table: "float[:]",
    positions: "float[:,:]",
    geometry: "float[:,:]",
    nx: int,
    ny: int,
    lower_x: float,
    lower_y: float,
    inverse_hx: float,
    inverse_hy: float,
    periodic_x: int,
    periodic_y: int,
) -> None:
    """Write det, metric, inverse metric and cofactor of the table into ``geometry``."""
    count = int(positions.shape[1])
    jacobian = np.empty((4, count))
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
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.empty((4, count))
        inverse[0] = jacobian[3] / determinant
        inverse[1] = -jacobian[1] / determinant
        inverse[2] = -jacobian[2] / determinant
        inverse[3] = jacobian[0] / determinant
        geometry[0] = determinant
        geometry[1] = jacobian[0] * jacobian[0] + jacobian[2] * jacobian[2]
        geometry[2] = jacobian[0] * jacobian[1] + jacobian[2] * jacobian[3]
        geometry[3] = jacobian[1] * jacobian[1] + jacobian[3] * jacobian[3]
        geometry[4] = inverse[0] * inverse[0] + inverse[1] * inverse[1]
        geometry[5] = inverse[0] * inverse[2] + inverse[1] * inverse[3]
        geometry[6] = inverse[2] * inverse[2] + inverse[3] * inverse[3]
        geometry[7] = determinant * inverse[0]
        geometry[8] = determinant * inverse[2]
        geometry[9] = determinant * inverse[1]
        geometry[10] = determinant * inverse[3]
