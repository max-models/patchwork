#include <cstdint>

#include "../cell_stencil.hpp"

template <typename T>
void cell_vector(
    T* a, const int64_t* a_shape,
    T* b, const int64_t* b_shape,
    T* c, const int64_t* c_shape,
    T* out, const int64_t* out_shape,
    double alpha, double beta, double gamma,
    int64_t n, int64_t mode) {
    (void)a_shape; (void)b_shape; (void)c_shape; (void)out_shape; (void)gamma;
    const T al = T(alpha);
    const T be = T(beta);
    patchwork_threads::split(
        n, patchwork_threads::team(n, CELL_MIN_PARALLEL), [&](int64_t first, int64_t last) {
            if (mode == 0) {
                for (int64_t i = first; i < last; ++i)
                    out[i] = a[i] + al * b[i] + be * c[i];
            } else {
                for (int64_t i = first; i < last; ++i)
                    out[i] = a[i] + al * b[i];
            }
        });
}
