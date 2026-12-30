"""The NumPy version of the ``map_table_correct`` kernel."""

import numpy as np

from patchwork.kernels.map_table_pullback.map_table_pullback_numpy import (
    map_table_pullback,
)


def map_table_correct(
    table: "float[:]",
    positions: "float[:,:]",
    mapped: "float[:,:]",
    logical: "float[:,:]",
    again: "int32[:]",  # noqa: F821 -- a Pyccel type
    kinks: "float[:]",
    nx: int,
    ny: int,
    lower_x: float,
    lower_y: float,
    upper_x: float,
    upper_y: float,
    inverse_hx: float,
    inverse_hy: float,
    periodic_x: int,
    periodic_y: int,
    faces_x: int,
    faces_y: int,
    kinks_x: int,
    kinks_y: int,
    singular_corners: int,
    largest_step: float,
    face_margin: float,
    kink_margin: float,
    corner_margin: float,
) -> None:
    """Move the logical points by one Newton step, and mark those for the map's own inverse."""
    chosen = np.flatnonzero(again == 0)
    if not chosen.size:
        return
    points = logical[:, chosen]
    step = np.empty_like(points)
    with np.errstate(divide="ignore", invalid="ignore"):  # DF may vanish at a corner
        map_table_pullback(
            table,
            points,
            mapped[:, chosen] - positions[:, chosen],
            step,
            nx,
            ny,
            lower_x,
            lower_y,
            inverse_hx,
            inverse_hy,
            periodic_x,
            periodic_y,
        )
        points -= step
    bad = np.zeros(chosen.size, dtype=bool)
    corner = np.full(chosen.size, bool(singular_corners))
    for axis, (lower, upper, periodic, faces, lines) in enumerate(
        (
            (lower_x, upper_x, periodic_x, faces_x, kinks[:kinks_x]),
            (lower_y, upper_y, periodic_y, faces_y, kinks[kinks_x : kinks_x + kinks_y]),
        )
    ):
        width = upper - lower
        place = (points[axis] - lower) / width
        bad |= ~(np.abs(step[axis]) <= largest_step * width)
        bad |= np.abs(place * faces - np.rint(place * faces)) <= face_margin * faces
        if not periodic:
            bad |= (place < 0.0) | (place > 1.0)
        for line in lines:
            bad |= np.abs(points[axis] - line) <= kink_margin * width
        corner &= np.abs(place - 0.5) >= 0.5 - corner_margin
    logical[:, chosen] = points
    again[chosen] = bad | corner
