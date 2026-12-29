// One step of conjugate gradients on the matrix-free nodal operator, the C++ version (CPU) of
// the stencil_cg kernel (see stencil_cg_numpy.py).

#include "patchwork/kernels/stencil_levels.hpp"

template <typename W>
void stencil_cg(
    PATCHWORK_STENCIL_ARGUMENTS,
    double scale,
    const W* z, const int64_t* /*z_shape*/,
    double* direction, const int64_t* /*direction_shape*/,
    double* image, const int64_t* /*image_shape*/,
    double* x, const int64_t* x_shape,
    double* residual, const int64_t* /*residual_shape*/,
    double* sums, const int64_t* /*sums_shape*/) {
    using namespace patchwork_stencil;
    using patchwork_threads::split;
    using patchwork_threads::sum_rows;
    const Mesh mesh = PATCHWORK_STENCIL_MESH;
    const System s(mesh, 0);
    const i64 rows = x_shape[0];
    const double rz =
        sum_rows(rows, s.threads, [&](i64 i) { return residual[i] * (scale * double(z[i])); });
    const double beta = sums[0] != 0.0 ? rz / sums[0] : 0.0;
    split(rows, s.threads, [&](i64 first, i64 last) {
        for (i64 i = first; i < last; ++i)
            direction[i] = scale * double(z[i]) + beta * direction[i];
    });
    const double along = product<double>(s, s.own(direction), s.own(image));
    const double alpha = rz / along;
    sums[2] = sum_rows(rows, s.threads, [&](i64 i) {
        x[i] += alpha * direction[i];
        residual[i] -= alpha * image[i];
        return residual[i] * residual[i];
    });
    sums[0] = rz;
    sums[1] = along;
}
