#include <algorithm>
#include <cstdint>
#include "../cell_stencil.hpp"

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
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    const T react = T(reaction);
    for (int64_t l = 0; l < npatches; ++l) {
        const int64_t off = l * nc;
        const T* a = coeff + off;
        T* sxl = sx + off;
        T* syl = sy + off;
        T* dgl = diag + off;
        const bool last = (l == npatches - 1);
        double vold = vol0;
        for (int64_t k = 0; k < l; ++k) vold *= 0.25;
        const T vol = T(vold);
        const T rv = react * vol;

        // x faces: sx[i*n+j] between (i,j) and (i+1,j)
        std::fill(sxl, sxl + nc, T(0.0));
        if (n > 1) {
            for (int64_t i = 0; i + 1 < n; ++i) {
                const int64_t row = i * n;
                const int64_t next = row + n;
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t id = row + j;
                    sxl[id] = cell_mean(a[id], a[next + j], arithmetic);
                }
            }
        }
        // y faces: sy[i*n+j] between (i,j) and (i,j+1)
        std::fill(syl, syl + nc, T(0.0));
        if (n > 1) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row = i * n;
                for (int64_t j = 0; j + 1 < n; ++j) {
                    const int64_t id = row + j;
                    syl[id] = cell_mean(a[id], a[id + 1], arithmetic);
                }
            }
        }
        if (!last) {
            // Inner hole [lo, hi)^2 is covered by finer levels: zero every face
            // that touches an inactive cell.
            for (int64_t i = (lo > 0 ? lo - 1 : 0); i <= hi - 1 && i + 1 < n; ++i) {
                const int64_t row = i * n;
                for (int64_t j = lo; j < hi; ++j) sxl[row + j] = T(0.0);
            }
            for (int64_t i = lo; i < hi; ++i) {
                const int64_t row = i * n;
                for (int64_t j = (lo > 0 ? lo - 1 : 0); j <= hi - 1 && j + 1 < n; ++j)
                    syl[row + j] = T(0.0);
            }
        }

        if (compute_inv == 2) continue;
        // Diagonal of the base operator.
        if (n > 1) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t row = i * n;
                for (int64_t j = 0; j < n; ++j) {
                    const int64_t id = row + j;
                    T d = rv;
                    if (i > 0) d += sxl[id - n];
                    if (i + 1 < n) d += sxl[id];
                    if (j > 0) d += syl[id - 1];
                    if (j + 1 < n) d += syl[id];
                    dgl[id] = d;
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
                const int64_t row = i * n;
                for (int64_t j = lo; j < hi; ++j) dgl[row + j] = T(1.0);
            }
        }
    }
    if (compute_inv == 2) return;
    const int64_t total = npatches * nc;
    if (npatches > 1) {
        if (symmetric != 0) {
            for_each_cf_face<T>(n, npatches, coeff, arithmetic,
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
            for_each_cf_face<T>(n, npatches, coeff, arithmetic,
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
