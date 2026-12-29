// patchwork/kernels/field_line_cell.cuh: where the field line of a marker meets the two
// planes around it, for the CUDA kernels.
//
// The CUDA version of field_line_cell.py, which documents the arguments. Templated on Real:
// the float instances of the kernels compute in float.

#ifndef PATCHWORK_KERNELS_FIELD_LINE_CELL_CUH
#define PATCHWORK_KERNELS_FIELD_LINE_CELL_CUH

#include "patchwork/kernels/spline_cell.cuh"

template <typename Real>
struct PatchworkFieldLinePoint {
    Real rel_s;
    Real rel_angle[2];
    int plane[2];
    Real share[2];
    Real distance[2];
    Real pitch;
    Real shear;
};

// `twist` holds iota on the surfaces and then its slope.
template <typename Real>
__device__ __forceinline__ void patchwork_field_line_point(
    Real s, Real angle, Real turn, const double* twist, int planes, int surfaces, int angles,
    double lower, double size_s, double size_angle, double size_plane,
    PatchworkFieldLinePoint<Real>* point
) {
    const Real step = Real(size_s);
    Real rel = (s - Real(lower)) / step;
    if (rel < Real(0)) rel = Real(0);
    if (rel > Real(surfaces - 1)) rel = Real(surfaces - 1);
    int cell = (int)rel;
    if (cell > surfaces - 2) cell = surfaces - 2;
    const Real x = rel - Real(cell);
    const Real left = Real(twist[cell]);
    const Real rise = Real(twist[cell + 1] - twist[cell]);
    const Real slope = step * Real(twist[surfaces + cell]);
    const Real after = step * Real(twist[surfaces + cell + 1]);
    const Real second = Real(3) * rise - Real(2) * slope - after;
    const Real third = slope + after - Real(2) * rise;
    point->rel_s = rel;
    point->pitch = left + x * (slope + x * (second + x * third));
    point->shear = (slope + x * (Real(2) * second + Real(3) * x * third)) / step;
    Real along = turn / Real(size_plane);
    along -= Real(planes) * patchwork_spline_floor(along / Real(planes));
    if (along < Real(0)) along = Real(0);
    if (along > Real(planes)) along = Real(planes);
    int first = (int)along;
    if (first > planes - 1) first = planes - 1;
    point->plane[0] = first;
    point->plane[1] = first + 1 == planes ? 0 : first + 1;
    point->share[1] = along - Real(first);
    point->share[0] = Real(1) - point->share[1];
    point->distance[0] = point->share[1] * Real(size_plane);
    point->distance[1] = (point->share[1] - Real(1)) * Real(size_plane);
    for (int side = 0; side < 2; ++side) {
        Real there = (angle - point->pitch * point->distance[side]) / Real(size_angle);
        there -= Real(angles) * patchwork_spline_floor(there / Real(angles));
        if (there < Real(0)) there = Real(0);
        point->rel_angle[side] = there;
    }
}

#endif  // PATCHWORK_KERNELS_FIELD_LINE_CELL_CUH
