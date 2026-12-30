// The torus (R cos phi, -R sin phi, Z) over the poloidal plane, and the way back.

#ifndef PATCHWORK_MAPS_TORUS_HPP
#define PATCHWORK_MAPS_TORUS_HPP

#if defined(__CUDACC__)
#define PATCHWORK_TORUS_HD __device__ __forceinline__
#else
#include <cmath>
#define PATCHWORK_TORUS_HD inline
#endif

namespace patchwork_torus {

PATCHWORK_TORUS_HD void bend(double radius, double angle, double* x, double* y) {
    *x = radius * cos(angle);
    *y = -radius * sin(angle);
}

// The angle is in [0, 2 pi).
PATCHWORK_TORUS_HD void unbend(double x, double y, double* radius, double* angle) {
    const double turn = 2.0 * 3.14159265358979323846;
    double phi = atan2(-y, x);
    if (phi < 0.0) phi += turn;
    if (phi >= turn) phi = 0.0;  // a tiny negative angle rounds to a whole turn
    *radius = hypot(x, y);
    *angle = phi + 0.0;  // no negative zero
}

}  // namespace patchwork_torus

#endif  // PATCHWORK_MAPS_TORUS_HPP
