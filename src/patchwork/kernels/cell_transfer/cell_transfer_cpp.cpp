#include <algorithm>
#include <cstdint>
#include <cstring>

#include "../cell_stencil.hpp"

namespace {

template <typename T, bool Add>
inline void ring_copy(T* __restrict__ dst, const T* __restrict__ src,
                      int64_t nf, int64_t lo, int64_t hi,
                      int64_t first_row, int64_t last_row) {
    for (int64_t i = first_row; i < last_row; ++i) {
        const int64_t row = i * nf;
        if (i < lo || i >= hi) {
            if constexpr (Add) {
                for (int64_t j = 0; j < nf; ++j) dst[row + j] += src[row + j];
            } else {
                std::memcpy(dst + row, src + row, sizeof(T) * nf);
            }
        } else {
            if constexpr (Add) {
                for (int64_t j = 0; j < lo; ++j) dst[row + j] += src[row + j];
            } else {
                std::memcpy(dst + row, src + row, sizeof(T) * lo);
            }
            if (hi < nf) {
                if constexpr (Add) {
                    for (int64_t j = hi; j < nf; ++j) dst[row + j] += src[row + j];
                } else {
                    std::memcpy(dst + row + hi, src + row + hi,
                                sizeof(T) * (nf - hi));
                }
            }
        }
    }
}

// The rows [first_row, last_row) of patch l of the finer level.
template <typename T, bool Add>
inline void prolong_drop(const T* __restrict__ first, T* __restrict__ second,
                         int64_t nf, int64_t pf, int64_t l,
                         int64_t first_row, int64_t last_row) {
    const int64_t nc = nf * nf;
    const int64_t pc = pf - 1;
    const int64_t lo = nf / 4;
    if constexpr (!Add)
        std::fill(second + l * nc + first_row * nf, second + l * nc + last_row * nf,
                  T(0.0));
    if (l < pc) {
        ring_copy<T, Add>(second + l * nc, first + l * nc, nf, lo, 3 * nf / 4,
                          first_row, last_row);
        return;
    }
    const T* parent = first + (pc - 1) * nc;
    T* child = second + (pf - 1) * nc;
    const int64_t half = nf / 2;
    for (int64_t i = first_row; i < last_row; ++i) {
        const int64_t m = i >> 1;
        const bool even = (i & 1) == 0;
        const int64_t x0 = even ? (lo + m - 1) : (lo + m);
        const int64_t x1 = x0 + 1;
        const T wx0 = even ? T(0.25) : T(0.75);
        const T wx1 = T(1.0) - wx0;
        const T* __restrict__ row0 = parent + x0 * nf;
        const T* __restrict__ row1 = parent + x1 * nf;
        T* __restrict__ dst = child + i * nf;
        T r0 = wx0 * row0[lo - 1] + wx1 * row1[lo - 1];
        T r1 = wx0 * row0[lo] + wx1 * row1[lo];
        for (int64_t mm = 0; mm < half; ++mm) {
            const int64_t y1 = lo + mm;
            const T r2 = wx0 * row0[y1 + 1] + wx1 * row1[y1 + 1];
            const T v0 = T(0.25) * r0 + T(0.75) * r1;
            const T v1 = T(0.75) * r1 + T(0.25) * r2;
            if constexpr (Add) {
                dst[2 * mm] += v0;
                dst[2 * mm + 1] += v1;
            } else {
                dst[2 * mm] = v0;
                dst[2 * mm + 1] = v1;
            }
            r0 = r1;
            r1 = r2;
        }
    }
}

// Add the restriction of the finest patch to the rows [first_row, last_row) of its parent.
template <typename T>
inline void restrict_child(const T* __restrict__ child, T* __restrict__ parent,
                           int64_t nf, int64_t first_row, int64_t last_row) {
    const int64_t lo = nf / 4;
    const int64_t hi = 3 * nf / 4;
    // Gather transpose of the interpolation above. Only parent coordinates in
    // [lo-1, hi] receive child values; each has at most 4 contributing child
    // indices per axis.
    const int64_t p0 = lo - 1;
    const int64_t p1 = hi;
    const int64_t x_first = std::max(p0, first_row), x_last = std::min(p1 + 1, last_row);
    auto index4 = [&](int64_t m, int64_t idx[4], T w[4]) {
        const int64_t cand[4] = {2 * m, 2 * (m + 1), 2 * m + 1, 2 * m - 1};
        const T ww[4] = {T(0.75), T(0.25), T(0.75), T(0.25)};
        for (int a = 0; a < 4; ++a) {
            if (cand[a] < 0 || cand[a] >= nf) { idx[a] = 0; w[a] = T(0.0); }
            else { idx[a] = cand[a]; w[a] = ww[a]; }
        }
    };
    for (int64_t px = x_first; px < x_last; ++px) {
        int64_t cx[4]; T wx[4];
        index4(px - lo, cx, wx);
        const T* __restrict__ r0 = child + cx[0] * nf;
        const T* __restrict__ r1 = child + cx[1] * nf;
        const T* __restrict__ r2 = child + cx[2] * nf;
        const T* __restrict__ r3 = child + cx[3] * nf;
        T* __restrict__ prow = parent + px * nf;
        for (int64_t py = p0; py <= p1; ++py) {
            int64_t cy[4]; T wy[4];
            index4(py - lo, cy, wy);
            const T row0 = wy[0] * r0[cy[0]] + wy[1] * r0[cy[1]]
                         + wy[2] * r0[cy[2]] + wy[3] * r0[cy[3]];
            const T row1 = wy[0] * r1[cy[0]] + wy[1] * r1[cy[1]]
                         + wy[2] * r1[cy[2]] + wy[3] * r1[cy[3]];
            const T row2 = wy[0] * r2[cy[0]] + wy[1] * r2[cy[1]]
                         + wy[2] * r2[cy[2]] + wy[3] * r2[cy[3]];
            const T row3 = wy[0] * r3[cy[0]] + wy[1] * r3[cy[1]]
                         + wy[2] * r3[cy[2]] + wy[3] * r3[cy[3]];
            prow[py] += wx[0] * row0 + wx[1] * row1
                      + wx[2] * row2 + wx[3] * row3;
        }
    }
}

// The rows [first_row, last_row) of patch l of the coarser level.
template <typename T>
inline void restrict_drop(const T* __restrict__ first, T* __restrict__ second,
                          int64_t nf, int64_t pf, int64_t l,
                          int64_t first_row, int64_t last_row) {
    const int64_t nc = nf * nf;
    const int64_t pc = pf - 1;
    const int64_t lo = nf / 4;
    const int64_t hi = 3 * nf / 4;
    std::fill(second + l * nc + first_row * nf, second + l * nc + last_row * nf,
              T(0.0));
    ring_copy<T, true>(second + l * nc, first + l * nc, nf, lo, hi, first_row, last_row);
    if (l + 1 == pc)
        restrict_child<T>(first + (pf - 1) * nc, second + (pc - 1) * nc, nf, first_row,
                          last_row);
}

}  // namespace

template <typename T>
void cell_transfer(
    T* first, const int64_t* first_shape,
    T* second, const int64_t* second_shape,
    int64_t n_fine, int64_t n_patches_fine,
    int64_t mode, int64_t boundary_mask) {
    (void)first_shape; (void)second_shape;
    const int64_t nf = n_fine;
    if (mode == 0 || mode == 4) {
        for_each_patch_rows(
            nf, n_patches_fine, [&](int64_t l, int64_t first_row, int64_t last_row) {
                if (mode == 0)
                    prolong_drop<T, false>(first, second, nf, n_patches_fine, l,
                                           first_row, last_row);
                else
                    prolong_drop<T, true>(first, second, nf, n_patches_fine, l,
                                          first_row, last_row);
            });
        return;
    }
    if (mode == 1) {
        // the hole of the last coarse patch is filled here too: about even rows
        for_each_patch_rows(
            nf, n_patches_fine - 1, [&](int64_t l, int64_t first_row, int64_t last_row) {
                restrict_drop<T>(first, second, nf, n_patches_fine, l, first_row,
                                 last_row);
            });
        return;
    }
    const int64_t nci = nf / 2;
    // The correction beyond a side is mirrored: with a minus sign where the value is fixed,
    // unchanged where the flux is. In the cell next to the side the weights add up to this.
    auto beside = [&](int64_t bit) { return (boundary_mask & bit) ? T(0.5) : T(1.0); };
    const T x_lower = beside(1), x_upper = beside(2), y_lower = beside(4), y_upper = beside(8);
    if (mode == 2 || mode == 5) {
        const bool add = (mode == 5);
        for_each_patch_rows(nf, 1, [&](int64_t, int64_t first_row, int64_t last_row) {
        for (int64_t i = first_row; i < last_row; ++i) {
            const int64_t m = i / 2;
            const bool even = (i % 2) == 0;
            int64_t x0 = even ? (m - 1) : m;
            int64_t x1 = x0 + 1;
            T wx0 = even ? T(0.25) : T(0.75);
            T wx1 = T(1.0) - wx0;
            if (x0 < 0) { x0 = 0; wx0 = x_lower - wx1; }
            if (x1 >= nci) { x1 = nci - 1; wx1 = x_upper - wx0; }
            const T* __restrict__ c0 = first + x0 * nci;
            const T* __restrict__ c1 = first + x1 * nci;
            T* __restrict__ dst = second + i * nf;
            auto interp = [&](int64_t y) {
                return wx0 * c0[y] + wx1 * c1[y];
            };
            T rcur = interp(0);
            if (add) dst[0] += y_lower * rcur;
            else dst[0] = y_lower * rcur;
            int64_t j = 1;
            for (int64_t mm = 0; mm + 1 < nci; ++mm) {
                const T rnext = interp(mm + 1);
                const T v0 = T(0.75) * rcur + T(0.25) * rnext;
                const T v1 = T(0.25) * rcur + T(0.75) * rnext;
                if (add) {
                    dst[j] += v0;
                    dst[j + 1] += v1;
                } else {
                    dst[j] = v0;
                    dst[j + 1] = v1;
                }
                rcur = rnext;
                j += 2;
            }
            if (add) dst[nf - 1] += y_upper * rcur;
            else dst[nf - 1] = y_upper * rcur;
        }
        });
    } else {
        auto index4 = [&](int64_t p, T lower, T upper, int64_t idx[4], T w[4]) {
            int64_t cand[4] = {2 * p, 2 * p + 2, 2 * p + 1, 2 * p - 1};
            T ww[4] = {
                p == 0 ? lower : T(0.75),
                (2 * p + 2 < nf) ? T(0.25) : T(0.0),
                p == nci - 1 ? upper : T(0.75),
                (p > 0) ? T(0.25) : T(0.0),
            };
            for (int a = 0; a < 4; ++a) {
                if (cand[a] < 0 || cand[a] >= nf) { idx[a] = 0; w[a] = T(0.0); }
                else { idx[a] = cand[a]; w[a] = ww[a]; }
            }
        };
        for_each_patch_rows(nci, 1, [&](int64_t, int64_t first_row, int64_t last_row) {
        for (int64_t px = first_row; px < last_row; ++px) {
            int64_t cx[4]; T wx[4];
            index4(px, x_lower, x_upper, cx, wx);
            const T* __restrict__ r0 = first + cx[0] * nf;
            const T* __restrict__ r1 = first + cx[1] * nf;
            const T* __restrict__ r2 = first + cx[2] * nf;
            const T* __restrict__ r3 = first + cx[3] * nf;
            T* __restrict__ dst = second + px * nci;
            for (int64_t py = 0; py < nci; ++py) {
                int64_t cy[4]; T wy[4];
                index4(py, y_lower, y_upper, cy, wy);
                const T row0 = wy[0] * r0[cy[0]] + wy[1] * r0[cy[1]]
                             + wy[2] * r0[cy[2]] + wy[3] * r0[cy[3]];
                const T row1 = wy[0] * r1[cy[0]] + wy[1] * r1[cy[1]]
                             + wy[2] * r1[cy[2]] + wy[3] * r1[cy[3]];
                const T row2 = wy[0] * r2[cy[0]] + wy[1] * r2[cy[1]]
                             + wy[2] * r2[cy[2]] + wy[3] * r2[cy[3]];
                const T row3 = wy[0] * r3[cy[0]] + wy[1] * r3[cy[1]]
                             + wy[2] * r3[cy[2]] + wy[3] * r3[cy[3]];
                dst[py] = wx[0] * row0 + wx[1] * row1
                        + wx[2] * row2 + wx[3] * row3;
            }
        }
        });
    }
}
