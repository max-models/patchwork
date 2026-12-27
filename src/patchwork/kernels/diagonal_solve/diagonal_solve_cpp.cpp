// The C++ version (CPU) of the diagonal_solve kernel: see diagonal_solve_pyccel.py.
//
// The same seven passes, with the arrays read through __restrict pointers and every
// row summed in a local buffer of the last axis, so the inner loops vectorize (the
// Pyccel version reads its arrays through descriptors there). Taken for C-contiguous
// arrays; cunumpy runs the Pyccel version for strided ones. Equal to the Pyccel
// version to round-off (the compiler may fuse multiply-adds).
#include <cstdint>
#include <cstring>

// the longest last axis of the buffer on the stack (the solver takes at most 64)
constexpr int64_t MAX_AXIS = 256;

// dst[i, j, :] = sum_k matrix[i, k] src[k, j, :] (axis 0)
static inline void axis0_row(double *__restrict dst, const double *__restrict src,
                             const double *__restrict matrix, int64_t i, int64_t j,
                             int64_t n0, int64_t n1, int64_t n2) {
    double sum[MAX_AXIS];
    for (int64_t m = 0; m < n2; m++) sum[m] = 0.0;
    const double *__restrict row = matrix + i * n0;
    const int64_t stride = n1 * n2;
    const double *__restrict s = src + j * n2;
    int64_t k = 0;
    for (; k + 4 <= n0; k += 4) {
        const double c0 = row[k], c1 = row[k + 1], c2 = row[k + 2], c3 = row[k + 3];
        const double *__restrict s0 = s + k * stride, *__restrict s1 = s0 + stride,
                               *__restrict s2 = s1 + stride, *__restrict s3 = s2 + stride;
        for (int64_t m = 0; m < n2; m++)
            sum[m] += c0 * s0[m] + c1 * s1[m] + c2 * s2[m] + c3 * s3[m];
    }
    for (; k < n0; k++) {
        const double c = row[k];
        const double *__restrict s0 = s + k * stride;
        for (int64_t m = 0; m < n2; m++) sum[m] += c * s0[m];
    }
    memcpy(dst + (i * n1 + j) * n2, sum, (size_t)n2 * sizeof(double));
}

// dst[i, j, :] = sum_k matrix[j, k] src[i, k, :] (axis 1)
static inline void axis1_row(double *__restrict dst, const double *__restrict src,
                             const double *__restrict matrix, int64_t i, int64_t j,
                             int64_t n1, int64_t n2) {
    double sum[MAX_AXIS];
    for (int64_t m = 0; m < n2; m++) sum[m] = 0.0;
    const double *__restrict row = matrix + j * n1;
    const double *__restrict s = src + i * n1 * n2;
    int64_t k = 0;
    for (; k + 4 <= n1; k += 4) {
        const double c0 = row[k], c1 = row[k + 1], c2 = row[k + 2], c3 = row[k + 3];
        const double *__restrict s0 = s + k * n2, *__restrict s1 = s0 + n2,
                               *__restrict s2 = s1 + n2, *__restrict s3 = s2 + n2;
        for (int64_t m = 0; m < n2; m++)
            sum[m] += c0 * s0[m] + c1 * s1[m] + c2 * s2[m] + c3 * s3[m];
    }
    for (; k < n1; k++) {
        const double c = row[k];
        const double *__restrict s0 = s + k * n2;
        for (int64_t m = 0; m < n2; m++) sum[m] += c * s0[m];
    }
    memcpy(dst + (i * n1 + j) * n2, sum, (size_t)n2 * sizeof(double));
}

// dst[row, :] = scale[row, :] * sum_k src[row, k] transposed[k, :] (axis 2)
static inline void axis2_row(double *__restrict dst, const double *__restrict src,
                             const double *__restrict transposed,
                             const double *__restrict scale, int64_t row, int64_t n2) {
    double sum[MAX_AXIS];
    const double *__restrict s = src + row * n2;
    for (int64_t m = 0; m < n2; m++) sum[m] = 0.0;
    int64_t k = 0;
    for (; k + 4 <= n2; k += 4) {
        const double c0 = s[k], c1 = s[k + 1], c2 = s[k + 2], c3 = s[k + 3];
        const double *__restrict t0 = transposed + k * n2, *__restrict t1 = t0 + n2,
                               *__restrict t2 = t1 + n2, *__restrict t3 = t2 + n2;
        for (int64_t m = 0; m < n2; m++)
            sum[m] += c0 * t0[m] + c1 * t1[m] + c2 * t2[m] + c3 * t3[m];
    }
    for (; k < n2; k++) {
        const double c = s[k];
        const double *__restrict t0 = transposed + k * n2;
        for (int64_t m = 0; m < n2; m++) sum[m] += c * t0[m];
    }
    double *__restrict d = dst + row * n2;
    if (scale) {
        const double *__restrict f = scale + row * n2;
        for (int64_t m = 0; m < n2; m++) d[m] = sum[m] * f[m];
    } else {
        for (int64_t m = 0; m < n2; m++) d[m] = sum[m];
    }
}

extern "C" void diagonal_solve(double *data, const int64_t *data_shape, double *work,
                               const int64_t *work_shape, double *inverse_volumes,
                               const int64_t *inverse_volumes_shape, double *forward0,
                               const int64_t *forward0_shape, double *forward1,
                               const int64_t *forward1_shape, double *forward2t,
                               const int64_t *forward2t_shape, double *inverse,
                               const int64_t *inverse_shape, double *backward2t,
                               const int64_t *backward2t_shape, double *backward1,
                               const int64_t *backward1_shape, double *backward0,
                               const int64_t *backward0_shape, int64_t *shape,
                               const int64_t *shape_shape) {
    (void)data_shape; (void)work_shape; (void)inverse_volumes_shape;
    (void)forward0_shape; (void)forward1_shape; (void)forward2t_shape;
    (void)inverse_shape; (void)backward2t_shape; (void)backward1_shape;
    (void)backward0_shape; (void)shape_shape;
    const int64_t n0 = shape[0], n1 = shape[1], n2 = shape[2];
    const int64_t rows = n0 * n1;
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++) {
            double *__restrict d = data + row * n2;
            const double *__restrict v = inverse_volumes + row * n2;
            for (int64_t m = 0; m < n2; m++) d[m] *= v[m];
        }
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++)
            axis0_row(work, data, forward0, row / n1, row % n1, n0, n1, n2);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++)
            axis1_row(data, work, forward1, row / n1, row % n1, n1, n2);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++)
            axis2_row(work, data, forward2t, inverse, row, n2);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++)
            axis2_row(data, work, backward2t, nullptr, row, n2);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++)
            axis1_row(work, data, backward1, row / n1, row % n1, n1, n2);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; row++)
            axis0_row(data, work, backward0, row / n1, row % n1, n0, n1, n2);
    }
}
