// Build dense per-patch diffusion fields for a nested central patch hierarchy.
// Patches are ordered level 0 (base) to the finest; each patch has n by n cells
// in C order (id = i*n + j). Every patch but the finest is a ring; its central
// hole is filled by averaging the 2x2 child cells.
#include <cstdint>
#include <cstring>

template <typename T>
void cell_hierarchy_coeff(
    T* diffusion, const int64_t* diffusion_shape,
    T* coeff, const int64_t* coeff_shape,
    int64_t n, int64_t npatches,
    int64_t* offsets, const int64_t* offsets_shape) {
    (void)diffusion_shape; (void)coeff_shape; (void)offsets_shape;
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    for (int64_t l = npatches - 1; l >= 0; --l) {
        const int64_t off = l * nc;
        const int64_t start = offsets[l];
        T* __restrict__ dst = coeff + off;
        if (l == npatches - 1) {
            std::memcpy(dst, diffusion + start, sizeof(T) * nc);
            continue;
        }
        const T* __restrict__ src = diffusion + start;
        const T* __restrict__ child = coeff + off + nc;
        int64_t rank = 0;
        for (int64_t i = 0; i < lo; ++i) {
            std::memcpy(dst + i * n, src + rank, sizeof(T) * n);
            rank += n;
        }
        for (int64_t i = lo; i < hi; ++i) {
            std::memcpy(dst + i * n, src + rank, sizeof(T) * lo);
            rank += lo;
            std::memcpy(dst + i * n + hi, src + rank, sizeof(T) * (n - hi));
            rank += n - hi;
        }
        for (int64_t i = hi; i < n; ++i) {
            std::memcpy(dst + i * n, src + rank, sizeof(T) * n);
            rank += n;
        }
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t ci = 2 * (i - lo);
            const T* __restrict__ c0 = child + ci * n;
            const T* __restrict__ c1 = child + (ci + 1) * n;
            T* __restrict__ out = dst + i * n;
            for (int64_t j = lo; j < hi; ++j) {
                const int64_t cj = 2 * (j - lo);
                out[j] = (c0[cj] + c1[cj] + c0[cj + 1] + c1[cj + 1]) / T(4.0);
            }
        }
    }
}
