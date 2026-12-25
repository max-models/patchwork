// Build dense per-patch diffusion fields for a nested central patch hierarchy.
// Patches are ordered level 0 (base) to the finest; each patch has n by n cells
// in C order (id = i*n + j). Every patch but the finest is a ring; its central
// hole is filled by averaging the 2x2 child cells.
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
        if (l == npatches - 1) {
            for (int64_t k = 0; k < nc; ++k)
                coeff[off + k] = diffusion[start + k];
            continue;
        }
        int64_t rank = 0;
        const T* child = coeff + (l + 1) * nc;
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j) {
                const int64_t id = i * n + j;
                if (i >= lo && i < hi && j >= lo && j < hi) {
                    const int64_t ci = 2 * (i - lo);
                    const int64_t cj = 2 * (j - lo);
                    T sum = child[ci * n + cj] + child[(ci + 1) * n + cj]
                          + child[ci * n + cj + 1]
                          + child[(ci + 1) * n + cj + 1];
                    coeff[off + id] = sum / T(4.0);
                } else {
                    coeff[off + id] = diffusion[start + rank];
                    ++rank;
                }
            }
    }
}
