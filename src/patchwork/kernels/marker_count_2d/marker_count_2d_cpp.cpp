// Count markers in the cells of a uniform 2D grid; a point on the upper bounds
// belongs to the last cell.
#include <cmath>
#include <cstdint>

extern "C" void marker_count_2d(
    const double* x, const int64_t* x_shape,
    const double* y, const int64_t* y_shape,
    double x0, double x1, double y0, double y1,
    double dx, double dy, int64_t nx, int64_t ny,
    double* counts, const int64_t* counts_shape) {
    (void)y_shape;
    for (int64_t k = 0; k < counts_shape[0]; ++k) counts[k] = 0.0;
    const int64_t n = x_shape[0];
    for (int64_t p = 0; p < n; ++p) {
        const double px = x[p], py = y[p];
        if (!(px >= x0 && px <= x1 && py >= y0 && py <= y1)) continue;
        int64_t ix = (int64_t)std::floor((px - x0) / dx);
        int64_t iy = (int64_t)std::floor((py - y0) / dy);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        counts[ix * ny + iy] += 1.0;
    }
}
