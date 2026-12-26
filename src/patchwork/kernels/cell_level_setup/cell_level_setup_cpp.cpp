#include <algorithm>
#include <cstdint>
#include "../cell_stencil.hpp"

template <typename T, bool Arithmetic>
inline T setup_mean(T a, T b) {
    if constexpr (Arithmetic) {
        return T(0.5) * (a + b);
    } else {
        const T total = a + b;
        return (total > T(0.0)) ? (T(2.0) * a * b / total) : T(0.0);
    }
}

template <typename T, bool Arithmetic>
void cell_level_setup_impl(
    T* coeff,
    T* sx,
    T* sy,
    T* diag,
    T* inv,
    int64_t n, int64_t npatches,
    double vol0, double reaction,
    int64_t symmetric, int64_t boundary_mask, int64_t compute_inv) {
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    const T react = T(reaction);
    for (int64_t l = 0; l < npatches; ++l) {
        const int64_t off = l * nc;
        const T* __restrict__ a = coeff + off;
        T* __restrict__ sxl = sx + off;
        T* __restrict__ syl = sy + off;
        T* __restrict__ dgl = diag + off;
        const bool last = (l == npatches - 1);
        double vold = vol0;
        for (int64_t k = 0; k < l; ++k) vold *= 0.25;
        const T vol = T(vold);
        const T rv = react * vol;

        // x faces: sx[i*n+j] between (i,j) and (i+1,j)
        if (n > 1) {
            for (int64_t i = 0; i + 1 < n; ++i) {
                const int64_t row = i * n;
                const int64_t next = row + n;
                for (int64_t j = 0; j < n; ++j) {
                    sxl[row + j] = setup_mean<T, Arithmetic>(a[row + j], a[next + j]);
                }
            }
            std::fill(sxl + (n - 1) * n, sxl + nc, T(0.0));
            // y faces: sy[i*n+j] between (i,j) and (i,j+1)
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row = i * n;
                for (int64_t j = 0; j + 1 < n; ++j) {
                    syl[row + j] = setup_mean<T, Arithmetic>(a[row + j], a[row + j + 1]);
                }
                syl[row + n - 1] = T(0.0);
            }
        } else {
            std::fill(sxl, sxl + nc, T(0.0));
            std::fill(syl, syl + nc, T(0.0));
        }
        if (!last) {
            // Inner hole [lo, hi)^2 is covered by finer levels: zero every face
            // that touches an inactive cell.
            for (int64_t i = (lo > 0 ? lo - 1 : 0); i <= hi - 1 && i + 1 < n; ++i) {
                std::fill(sxl + i * n + lo, sxl + i * n + hi, T(0.0));
            }
            for (int64_t i = lo; i < hi; ++i) {
                const int64_t row = i * n;
                std::fill(syl + row + (lo > 0 ? lo - 1 : 0),
                          syl + row + (hi < n ? hi : n), T(0.0));
            }
        }

        if (compute_inv == 2) continue;
        // Diagonal of the base operator.
        if (n > 1) {
            dgl[0] = rv + sxl[0] + syl[0];
            for (int64_t j = 1; j < n; ++j) {
                dgl[j] = rv + sxl[j] + syl[j - 1] + syl[j];
            }
            for (int64_t i = 1; i < n; ++i) {
                const int64_t row = i * n;
                const int64_t prev = row - n;
                dgl[row] = rv + sxl[prev] + sxl[row] + syl[row];
                for (int64_t j = 1; j < n; ++j) {
                    const int64_t id = row + j;
                    dgl[id] = rv + sxl[prev + j] + sxl[id]
                            + syl[id - 1] + syl[id];
                }
            }
        } else {
            for (int64_t id = 0; id < nc; ++id) dgl[id] = rv;
        }
        if (l == 0 && boundary_mask != 0) {
            if (boundary_mask & 1) {
                for (int64_t j = 0; j < n; ++j)
                    dgl[j] += T(2.0) * a[j];
            }
            if (boundary_mask & 2) {
                const int64_t row = (n - 1) * n;
                for (int64_t j = 0; j < n; ++j)
                    dgl[row + j] += T(2.0) * a[row + j];
            }
            if (boundary_mask & 4) {
                for (int64_t i = 0; i < n; ++i)
                    dgl[i * n] += T(2.0) * a[i * n];
            }
            if (boundary_mask & 8) {
                for (int64_t i = 0; i < n; ++i) {
                    const int64_t id = i * n + (n - 1);
                    dgl[id] += T(2.0) * a[id];
                }
            }
        }
        if (!last) {
            for (int64_t i = lo; i < hi; ++i) {
                std::fill(dgl + i * n + lo, dgl + i * n + hi, T(1.0));
            }
        }
    }
    if (compute_inv == 2) return;
    const int64_t total = npatches * nc;
    if (npatches > 1) {
        if (symmetric != 0) {
            for_each_cf_face<T>(n, npatches, coeff, Arithmetic ? 1 : 0,
                [&](int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a,
                    T S, int64_t lower) {
                    (void)iid;
                    const T Ssym = T(2.0 / 3.0) * S;
                    const T wc = T(15.0 / 16.0);
                    const T wb = lower ? T(5.0 / 32.0) : T(-3.0 / 32.0);
                    const T wa = lower ? T(-3.0 / 32.0) : T(5.0 / 32.0);
                    diag[f] += Ssym;
                    diag[c] += Ssym * wc * wc;
                    diag[b] += Ssym * wb * wb;
                    diag[a] += Ssym * wa * wa;
                });
        } else {
            for_each_cf_face<T>(n, npatches, coeff, Arithmetic ? 1 : 0,
                [&](int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a,
                    T S, int64_t lower) {
                    (void)iid; (void)b; (void)a; (void)lower;
                    diag[f] += T(1.0 / 3.0) * S;
                    diag[c] += T(0.5) * S;
                });
        }
    }
    if (compute_inv == 0) return;
    for (int64_t k = 0; k < total; ++k) {
        const T d = diag[k];
        inv[k] = (d != T(0.0)) ? T(1.0) / d : T(0.0);
    }
}

template <typename T>
void cell_level_setup(
    T* coeff, const int64_t* coeff_shape,
    T* sx, const int64_t* sx_shape,
    T* sy, const int64_t* sy_shape,
    T* diag, const int64_t* diag_shape,
    T* inv, const int64_t* inv_shape,
    int64_t n, int64_t npatches,
    double vol0, double reaction,
    int64_t arithmetic, int64_t symmetric,
    int64_t boundary_mask, int64_t compute_inv) {
    (void)coeff_shape; (void)sx_shape; (void)sy_shape; (void)diag_shape;
    (void)inv_shape;
    if (arithmetic != 0) {
        cell_level_setup_impl<T, true>(coeff, sx, sy, diag, inv, n, npatches,
            vol0, reaction, symmetric, boundary_mask, compute_inv);
    } else {
        cell_level_setup_impl<T, false>(coeff, sx, sy, diag, inv, n, npatches,
            vol0, reaction, symmetric, boundary_mask, compute_inv);
    }
}
