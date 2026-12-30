// One bicubic polynomial of F = (x, y) per cell, and its inverse.
//
// The table holds `nx * ny * 32` doubles: for each cell 4 x 4 x 2 values,
// `c[i][j][axis]` the coefficient of logical cell coordinate `s^i t^j` (C order,
// powers 0 to 3). `eval` gives F and its 2 x 2 Jacobian (row-major), `pull`
// applies DF^-1 to a vector and `invert` is Newton's method from a lookup grid
// of starting points in cell coordinates. The helpers are marked for the host
// and for CUDA (`__device__`), so C++ kernels, CUDA kernels and other packages
// can include this header unchanged. Kinks are cell faces; the cell of a point
// is clamped to the table.

#ifndef PATCHWORK_MAPS_TABLE_HPP
#define PATCHWORK_MAPS_TABLE_HPP

#if defined(__CUDACC__)
#define PATCHWORK_TABLE_HD __device__ __forceinline__
#else
#include <cmath>
#define PATCHWORK_TABLE_HD inline
#endif

namespace patchwork_table {

// floor without a library call and without undefined casts from NaN or infinity
template <class T>
PATCHWORK_TABLE_HD T floor_value(T x) {
    if (!(x == x) || x > T(1e300) || x < T(-1e300)) return x;
    const long long truncated = (long long)x;
    const T whole = T(truncated);
    return x < whole ? whole - T(1) : whole;
}

template <class T>
PATCHWORK_TABLE_HD bool finite(T x) {
    return x == x && x >= T(-1e300) && x <= T(1e300);
}

// The cell index and local coordinate in cells along one axis.
template <class T>
PATCHWORK_TABLE_HD void cell_position(
    T value, T lower, T inverse_h, long long cells, int periodic,
    long long* cell, T* local) {
    if (!finite(value)) {
        *cell = 0;
        *local = value;
        return;
    }
    T s = (value - lower) * inverse_h;
    // Fast path for the usual point inside the table: no wrap or floor call.
    if (s >= T(0) && s < T(cells)) {
        const long long index = (long long)s;
        *cell = index;
        *local = s - T(index);
        return;
    }
    if (periodic) {
        s = s - T(cells) * floor_value(s / T(cells));
        if (s < T(0)) s = T(0);
        if (s > T(cells)) s = T(cells);
    }
    long long index = (long long)floor_value(s);
    if (index < 0) index = 0;
    if (index >= cells) index = cells - 1;
    *cell = index;
    *local = s - T(index);
}

// F and DF at local cell coordinates `s`, `t` in the cell's coefficients.
// `jacobian` is [J_00, J_01, J_10, J_11] (physical row, logical column).
template <class T, bool NeedValue>
PATCHWORK_TABLE_HD void eval_impl(
    const T* coefficients, T s, T t, T inverse_hx, T inverse_hy,
    T* value, T* jacobian) {
    for (int axis = 0; axis < 2; ++axis) {
        T row[4], along_t[4];
        for (int i = 0; i < 4; ++i) {
            const T* q = coefficients + 8 * i + axis;
            row[i] = q[0] + t * (q[2] + t * (q[4] + t * q[6]));
            along_t[i] = q[2] + t * (T(2) * q[4] + t * T(3) * q[6]);
        }
        if (NeedValue)
            value[axis] = row[0] + s * (row[1] + s * (row[2] + s * row[3]));
        jacobian[2 * axis] =
            (row[1] + s * (T(2) * row[2] + s * T(3) * row[3])) * inverse_hx;
        jacobian[2 * axis + 1] =
            (along_t[0] + s * (along_t[1] + s * (along_t[2] + s * along_t[3])))
            * inverse_hy;
    }
}

template <class T>
PATCHWORK_TABLE_HD void eval(
    const T* coefficients, T s, T t, T inverse_hx, T inverse_hy,
    T* value, T* jacobian) {
    eval_impl<T, true>(coefficients, s, t, inverse_hx, inverse_hy, value, jacobian);
}

template <class T>
PATCHWORK_TABLE_HD void eval_jacobian(
    const T* coefficients, T s, T t, T inverse_hx, T inverse_hy, T* jacobian) {
    eval_impl<T, false>(coefficients, s, t, inverse_hx, inverse_hy, nullptr, jacobian);
}

template <class T>
PATCHWORK_TABLE_HD bool inverse_jacobian(const T* jacobian, T* inverse) {
    const T determinant =
        jacobian[0] * jacobian[3] - jacobian[1] * jacobian[2];
    if (determinant == T(0) || !finite(determinant)) return false;
    const T weight = T(1) / determinant;
    inverse[0] = weight * jacobian[3];
    inverse[1] = -weight * jacobian[1];
    inverse[2] = -weight * jacobian[2];
    inverse[3] = weight * jacobian[0];
    return true;
}

// det DF, the metric G = DF^T DF (upper triangle), G^-1 (upper triangle) and
// cof(DF) = det DF * DF^-T (row-major) in 11 outputs at local coordinates `s`, `t`.
template <class T>
PATCHWORK_TABLE_HD void geometry(
    const T* coefficients, T s, T t, T inverse_hx, T inverse_hy, T* out) {
    T jac[4];
    eval_jacobian<T>(coefficients, s, t, inverse_hx, inverse_hy, jac);
    const T determinant = jac[0] * jac[3] - jac[1] * jac[2];
    const T weight = T(1) / determinant;
    const T i00 = weight * jac[3];
    const T i01 = -weight * jac[1];
    const T i10 = -weight * jac[2];
    const T i11 = weight * jac[0];
    out[0] = determinant;
    out[1] = jac[0] * jac[0] + jac[2] * jac[2];
    out[2] = jac[0] * jac[1] + jac[2] * jac[3];
    out[3] = jac[1] * jac[1] + jac[3] * jac[3];
    out[4] = i00 * i00 + i01 * i01;
    out[5] = i00 * i10 + i01 * i11;
    out[6] = i10 * i10 + i11 * i11;
    out[7] = determinant * i00;
    out[8] = determinant * i10;
    out[9] = determinant * i01;
    out[10] = determinant * i11;
}

template <class T>
PATCHWORK_TABLE_HD void pull(
    const T* jacobian, T vx, T vy, T* out_x, T* out_y) {
    const T determinant =
        jacobian[0] * jacobian[3] - jacobian[1] * jacobian[2];
    const T weight = T(1) / determinant;
    *out_x = weight * (jacobian[3] * vx - jacobian[1] * vy);
    *out_y = weight * (jacobian[0] * vy - jacobian[2] * vx);
}

// Newton's method for one physical point. Returns false if it does not converge
// in `max_steps`; a non-finite point returns true with NaN output.
template <class T>
PATCHWORK_TABLE_HD bool invert(
    const T* table, long long nx, long long ny,
    T lower_x, T lower_y, T inverse_hx, T inverse_hy,
    const T* guess, long long guess_size,
    T lookup_lower_x, T lookup_lower_y,
    T lookup_inverse_x, T lookup_inverse_y,
    long long max_steps, int periodic_x, int periodic_y,
    T x, T y, T* out_x, T* out_y) {
    if (!finite(x) || !finite(y)) {
        const T nan = (x - x) + (y - y);
        *out_x = nan;
        *out_y = nan;
        return true;
    }
    long long grid_x =
        (long long)floor_value((x - lookup_lower_x) * lookup_inverse_x);
    long long grid_y =
        (long long)floor_value((y - lookup_lower_y) * lookup_inverse_y);
    if (grid_x < 0) grid_x = 0;
    if (grid_x >= guess_size) grid_x = guess_size - 1;
    if (grid_y < 0) grid_y = 0;
    if (grid_y >= guess_size) grid_y = guess_size - 1;
    const long long entry = grid_x * guess_size + grid_y;
    T s = guess[2 * entry];
    T t = guess[2 * entry + 1];
    bool converged = false;
    for (long long iteration = 0; iteration < max_steps; ++iteration) {
        if (periodic_x) s = s - T(nx) * floor_value(s / T(nx));
        if (periodic_y) t = t - T(ny) * floor_value(t / T(ny));
        long long cell_x = (long long)floor_value(s);
        long long cell_y = (long long)floor_value(t);
        if (cell_x < 0) cell_x = 0;
        if (cell_x >= nx) cell_x = nx - 1;
        if (cell_y < 0) cell_y = 0;
        if (cell_y >= ny) cell_y = ny - 1;
        T value[2], jacobian[4];
        eval(table + 32 * (cell_x * ny + cell_y), s - T(cell_x), t - T(cell_y),
             T(1), T(1), value, jacobian);
        const T determinant =
            jacobian[0] * jacobian[3] - jacobian[1] * jacobian[2];
        const T weight = T(1) / determinant;
        const T residual_x = value[0] - x;
        const T residual_y = value[1] - y;
        const T ds =
            weight * (jacobian[3] * residual_x - jacobian[1] * residual_y);
        const T dt =
            weight * (jacobian[0] * residual_y - jacobian[2] * residual_x);
        s -= ds;
        t -= dt;
        const T size = (ds < T(0) ? -ds : ds) + (dt < T(0) ? -dt : dt);
        if (size < T(1e-11)) {
            converged = true;
            break;
        }
    }
    if (periodic_x) {
        s = s - T(nx) * floor_value(s / T(nx));
        if (s < T(0)) s = T(0);
    }
    if (periodic_y) {
        t = t - T(ny) * floor_value(t / T(ny));
        if (t < T(0)) t = T(0);
    }
    *out_x = lower_x + s / inverse_hx;
    *out_y = lower_y + t / inverse_hy;
    return converged;
}

// Clips an inverted point to the box. One that failed or is not finite goes to the lower
// corner and returns false.
PATCHWORK_TABLE_HD bool into_box(
    bool converged, double lower_x, double lower_y, double upper_x, double upper_y,
    double* x, double* y) {
    if (!converged || !finite(*x) || !finite(*y)) {
        *x = lower_x;
        *y = lower_y;
        return false;
    }
    *x = *x < lower_x ? lower_x : *x > upper_x ? upper_x : *x;
    *y = *y < lower_y ? lower_y : *y > upper_y ? upper_y : *y;
    return true;
}

// What a point corrected by `correct` has to keep away from; the margins are in widths of the box.
struct Checks {
    double lower[2], upper[2], faces[2];
    bool periodic[2];
    const double* kinks[2];
    long long num_kinks[2];
    bool singular_corners;
    double largest_step, face_margin, kink_margin, corner_margin;
};

// One Newton step at the logical `point`, whose exact image is off by the residual. Returns
// false if the inverse of the map itself has to take the point.
PATCHWORK_TABLE_HD bool correct(
    const double* table, long long nx, long long ny, double inverse_hx, double inverse_hy,
    const Checks& checks, double residual_x, double residual_y, double* point) {
    long long cell_x, cell_y;
    double s, t, jacobian[4], step[2];
    cell_position<double>(point[0], checks.lower[0], inverse_hx, nx, checks.periodic[0], &cell_x, &s);
    cell_position<double>(point[1], checks.lower[1], inverse_hy, ny, checks.periodic[1], &cell_y, &t);
    eval_jacobian<double>(
        table + 32 * (cell_x * ny + cell_y), s, t, inverse_hx, inverse_hy, jacobian);
    pull<double>(jacobian, residual_x, residual_y, &step[0], &step[1]);
    bool good = true, corner = checks.singular_corners;
    for (int axis = 0; axis < 2; ++axis) {
        point[axis] -= step[axis];
        const double width = checks.upper[axis] - checks.lower[axis];
        const double place = (point[axis] - checks.lower[axis]) / width;
        const double on_lattice = place * checks.faces[axis];
        good &= fabs(step[axis]) <= checks.largest_step * width;  // false for NaN
        good &= !(fabs(on_lattice - rint(on_lattice)) <= checks.face_margin * checks.faces[axis]);
        good &= checks.periodic[axis] || (place >= 0.0 && place <= 1.0);
        for (long long line = 0; line < checks.num_kinks[axis]; ++line)
            good &= !(fabs(point[axis] - checks.kinks[axis][line]) <= checks.kink_margin * width);
        corner &= fabs(place - 0.5) >= 0.5 - checks.corner_margin;
    }
    return good && !corner;
}

}  // namespace patchwork_table

#endif  // PATCHWORK_MAPS_TABLE_HPP
