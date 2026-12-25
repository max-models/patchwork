#include <cstdint>
#include "../cell_stencil.hpp"

// The stencil on the rows [first, last) of one patch, without the coarse-fine faces.
template <typename T, int MODE>
inline void apply_base_patch(
    const T* __restrict__ dgl, const T* __restrict__ sxl,
    const T* __restrict__ syl, const T* __restrict__ xl,
    const T* __restrict__ bl, T* __restrict__ ol, int n, T om, bool ring,
    int lo, int hi, int first, int last) {
    if (n >= 2) {
        const int nn = n;
        const int inner_first = std::max(first, 1), inner_last = std::min(last, nn - 1);
        for (int i = inner_first; i < inner_last; ++i) {
            const int64_t row = int64_t(i) * n;
            if (ring && i >= lo && i < hi) {
                for (int j = 1; j < lo; ++j) {
                    const int64_t id = row + j;
                    const T base = dgl[id] * xl[id]
                        - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                        - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
                    if constexpr (MODE == 0) ol[id] = base;
                    else if constexpr (MODE == 1) ol[id] = bl[id] - base;
                    else ol[id] = xl[id] + om * (bl[id] - base) / dgl[id];
                }
                for (int j = hi; j + 1 < nn; ++j) {
                    const int64_t id = row + j;
                    const T base = dgl[id] * xl[id]
                        - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                        - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
                    if constexpr (MODE == 0) ol[id] = base;
                    else if constexpr (MODE == 1) ol[id] = bl[id] - base;
                    else ol[id] = xl[id] + om * (bl[id] - base) / dgl[id];
                }
            } else {
                for (int j = 1; j + 1 < nn; ++j) {
                    const int64_t id = row + j;
                    const T base = dgl[id] * xl[id]
                        - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                        - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
                    if constexpr (MODE == 0) ol[id] = base;
                    else if constexpr (MODE == 1) ol[id] = bl[id] - base;
                    else ol[id] = xl[id] + om * (bl[id] - base) / dgl[id];
                }
            }
        }
        for (int k = 0; k < 2; ++k) {
            const int i = (k == 0) ? 0 : (nn - 1);
            if (i < first || i >= last) continue;
            const int64_t row = int64_t(i) * n;
            for (int j = 0; j < nn; ++j) {
                const int64_t id = row + j;
                T v = dgl[id] * xl[id];
                if (i > 0) v -= sxl[id - n] * xl[id - n];
                if (i + 1 < nn) v -= sxl[id] * xl[id + n];
                if (j > 0) v -= syl[id - 1] * xl[id - 1];
                if (j + 1 < nn) v -= syl[id] * xl[id + 1];
                if constexpr (MODE == 0) ol[id] = v;
                else if constexpr (MODE == 1) ol[id] = bl[id] - v;
                else ol[id] = xl[id] + om * (bl[id] - v) / dgl[id];
            }
        }
        for (int k = 0; k < 2; ++k) {
            const int j = (k == 0) ? 0 : (nn - 1);
            for (int i = inner_first; i < inner_last; ++i) {
                const int64_t id = int64_t(i) * n + j;
                T v = dgl[id] * xl[id];
                if (i > 0) v -= sxl[id - n] * xl[id - n];
                if (i + 1 < nn) v -= sxl[id] * xl[id + n];
                if (j > 0) v -= syl[id - 1] * xl[id - 1];
                if (j + 1 < nn) v -= syl[id] * xl[id + 1];
                if constexpr (MODE == 0) ol[id] = v;
                else if constexpr (MODE == 1) ol[id] = bl[id] - v;
                else ol[id] = xl[id] + om * (bl[id] - v) / dgl[id];
            }
        }
    } else {
        for (int64_t id = 0; id < int64_t(n) * n; ++id) {
            const T base = dgl[id] * xl[id];
            if constexpr (MODE == 0) ol[id] = base;
            else if constexpr (MODE == 1) ol[id] = bl[id] - base;
            else ol[id] = xl[id] + om * (bl[id] - base) / dgl[id];
        }
    }
}

template <typename T, int MODE>
inline void apply_cf_face(
    int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a,
    T S, int64_t lower, T* __restrict__ out, const T* __restrict__ x,
    const T* __restrict__ inv, int64_t symmetric, T om) {
    auto put = [&](int64_t row, T value) {
        if constexpr (MODE == 0) out[row] += value;
        else if constexpr (MODE == 1) out[row] -= value;
        else out[row] -= om * value / inv[row];
    };
    if (symmetric != 0) {
        const T Ssym = T(2.0 / 3.0) * S;
        const T wc = T(15.0 / 16.0);
        const T wb = lower ? T(5.0 / 32.0) : T(-3.0 / 32.0);
        const T wa = lower ? T(-3.0 / 32.0) : T(5.0 / 32.0);
        const T diff = x[f] - wc * x[c] - wb * x[b] - wa * x[a];
        const T t = Ssym * diff;
        put(f, t - Ssym * x[f]);
        put(c, -wc * t - Ssym * wc * wc * x[c]);
        put(b, -wb * t - Ssym * wb * wb * x[b]);
        put(a, -wa * t - Ssym * wa * wa * x[a]);
    } else {
        const T wb = lower ? T(1.0 / 12.0) : T(-1.0 / 20.0);
        const T wa = lower ? T(-1.0 / 20.0) : T(1.0 / 12.0);
        const T fl = S * (T(-0.2) * x[iid] - T(1.0 / 3.0) * x[f]
                          + T(0.5) * x[c] + wb * x[b] + wa * x[a]);
        put(f, -fl - T(1.0 / 3.0) * S * x[f]);
        put(c, fl - T(0.5) * S * x[c]);
    }
}

template <typename T, int MODE>
inline void apply_level_mode(
    const T* __restrict__ cf, const T* __restrict__ sx,
    const T* __restrict__ sy, const T* __restrict__ diag,
    const T* __restrict__ inv, const T* __restrict__ x,
    const T* __restrict__ b, T* __restrict__ out,
    int n, int64_t npatches, int64_t arithmetic, int64_t symmetric,
    T om) {
    const int64_t nc = int64_t(n) * n;
    const int lo = n / 4;
    const int hi = 3 * n / 4;
    if constexpr (MODE == 3) {
        for_each_patch_rows(n, npatches, [&](int64_t l, int64_t first, int64_t last) {
            const int64_t off = l * nc;
            const T* __restrict__ il = diag + off;
            const T* __restrict__ bl = b + off;
            T* __restrict__ ol = out + off;
            if (n < 2 || l + 1 == npatches) {
                for (int64_t k = first * n; k < last * n; ++k) ol[k] = om * bl[k] / il[k];
                return;
            }
            for (int64_t i = first; i < last; ++i) {
                const int64_t row = i * n;
                const bool whole = i < lo || i >= hi;
                const int64_t stop = whole ? n : lo;
                for (int64_t j = 0; j < stop; ++j)
                    ol[row + j] = om * bl[row + j] / il[row + j];
                for (int64_t j = whole ? n : hi; j < n; ++j)
                    ol[row + j] = om * bl[row + j] / il[row + j];
            }
        });
        return;
    }
    for_each_patch_rows(n, npatches, [&](int64_t l, int64_t first, int64_t last) {
        const int64_t off = l * nc;
        const bool ring = (l + 1 < npatches);
        apply_base_patch<T, MODE>(diag + off, sx + off, sy + off,
            x + off, b + off, out + off, n, om, ring, lo, hi, int(first), int(last));
    });
    // on one thread: neighbouring faces add to the same coarse cells
    for_each_cf_face_compact<T>(n, npatches, cf, arithmetic,
        [&](int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a,
            T S, int64_t lower) {
            apply_cf_face<T, MODE>(f, iid, c, b, a, S, lower, out, x,
                                   diag, symmetric, om);
        });
}

template <typename T>
void cell_level_apply(
    T* cf, const int64_t* cf_shape,
    T* sx, const int64_t* sx_shape,
    T* sy, const int64_t* sy_shape,
    T* diag, const int64_t* diag_shape,
    T* inv, const int64_t* inv_shape,
    T* x, const int64_t* x_shape,
    T* b, const int64_t* b_shape,
    T* out, const int64_t* out_shape,
    int64_t n64, int64_t npatches,
    int64_t arithmetic, int64_t symmetric,
    int64_t mode, double omega) {
    (void)cf_shape; (void)sx_shape; (void)sy_shape; (void)diag_shape;
    (void)inv_shape; (void)x_shape; (void)b_shape; (void)out_shape;
    const int n = int(n64);
    const T om = T(omega);
    if (mode == 0) {
        apply_level_mode<T, 0>(cf, sx, sy, diag, inv, x, b, out, n,
                               npatches, arithmetic, symmetric, om);
    } else if (mode == 1) {
        apply_level_mode<T, 1>(cf, sx, sy, diag, inv, x, b, out, n,
                               npatches, arithmetic, symmetric, om);
    } else if (mode == 2) {
        apply_level_mode<T, 2>(cf, sx, sy, diag, inv, x, b, out, n,
                               npatches, arithmetic, symmetric, om);
    } else {
        apply_level_mode<T, 3>(cf, sx, sy, diag, inv, x, b, out, n,
                               npatches, arithmetic, symmetric, om);
    }
}
