// The operator of the matrix-free nodal multigrid and its parts in double precision, the C++
// version (CPU) of the stencil_apply kernel (see stencil_apply_numpy.py).

#include "patchwork/kernels/stencil_levels.hpp"

extern "C" void stencil_apply(
    PATCHWORK_STENCIL_ARGUMENTS,
    int64_t system, int64_t what,
    double* x, const int64_t* /*x_shape*/,
    double* out, const int64_t* /*out_shape*/) {
    using namespace patchwork_stencil;
    const Mesh mesh = PATCHWORK_STENCIL_MESH;
    const System s(mesh, system);
    double *values = s.own(x), *result = s.own(out);
    if (what == 0) {
        product<double>(s, values, result);
    } else if (what == 1) {
        irregular<double>(s, nullptr, result, 1.0);
        reduce(s, result);
        i64 place = s.row[3];
        s.list_nodes([&](i64 i) {
            inverse[place++] = result[i] > 0.0 ? 1.0 / result[i] : 0.0;
        });
    } else if (what == 2) {
        reduce(s, values);
    } else if (what == 3) {
        fill(s, values);
    } else {
        const System below(mesh, system + 1);
        restrict_rest(s, below, values, below.own(out));
    }
}
