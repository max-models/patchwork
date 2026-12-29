// Where the field line of a marker meets the two planes around it, for the C++ kernels.
//
// The C++ version of field_line_cell.py, which documents the arguments; .cuh for CUDA.

#ifndef PATCHWORK_KERNELS_FIELD_LINE_CELL_HPP
#define PATCHWORK_KERNELS_FIELD_LINE_CELL_HPP

#include "patchwork/kernels/grid_cells.hpp"

namespace patchwork_grid {

struct FieldLineGrid {
    i64 planes, surfaces, angles;
    double lower;
    double cell_size[3];
    const double* pitch;  // iota on the surfaces, then its slope

    FieldLineGrid(const i64* field_shape, const double* twist, double lower, double size_s,
                  double size_angle, double size_plane)
        : planes(field_shape[0]), surfaces(field_shape[1]), angles(field_shape[2]),
          lower(lower), cell_size{size_s, size_angle, size_plane}, pitch(twist) {}
};

struct FieldLinePoint {
    double rel_s;         // in cells, on the axis
    double rel_angle[2];  // in cells, on the plane behind and the one ahead
    i64 plane[2];
    double share[2];
    double distance[2];  // the angle phi from each plane to the marker
    double pitch, shear;

    FieldLinePoint(const FieldLineGrid& grid, double s, double angle, double turn) {
        const double step = grid.cell_size[0];
        rel_s = clamped((s - grid.lower) / step, grid.surfaces);
        i64 cell = whole(rel_s);
        if (cell > grid.surfaces - 2) cell = grid.surfaces - 2;
        const double x = rel_s - cell;
        const double* slopes = grid.pitch + grid.surfaces;
        const double left = grid.pitch[cell], rise = grid.pitch[cell + 1] - left;
        const double slope = step * slopes[cell], after = step * slopes[cell + 1];
        const double second = 3.0 * rise - 2.0 * slope - after;
        const double third = slope + after - 2.0 * rise;
        pitch = left + x * (slope + x * (second + x * third));
        shear = (slope + x * (2.0 * second + 3.0 * x * third)) / step;
        const double along = wrapped(turn / grid.cell_size[2], grid.planes);
        i64 first = whole(along);
        if (first > grid.planes - 1) first = grid.planes - 1;
        plane[0] = first;
        plane[1] = first + 1 == grid.planes ? 0 : first + 1;
        share[1] = along - first;
        share[0] = 1.0 - share[1];
        distance[0] = share[1] * grid.cell_size[2];
        distance[1] = (share[1] - 1.0) * grid.cell_size[2];
        for (int side = 0; side < 2; ++side)
            rel_angle[side] =
                wrapped((angle - pitch * distance[side]) / grid.cell_size[1], grid.angles);
    }
};

}  // namespace patchwork_grid

#endif  // PATCHWORK_KERNELS_FIELD_LINE_CELL_HPP
