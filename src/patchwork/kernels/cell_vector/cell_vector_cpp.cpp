#include <cstdint>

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
    if (mode == 0) {
        for (int64_t i = 0; i < n; ++i)
            out[i] = a[i] + al * b[i] + be * c[i];
    } else {
        for (int64_t i = 0; i < n; ++i)
            out[i] = a[i] + al * b[i];
    }
}
