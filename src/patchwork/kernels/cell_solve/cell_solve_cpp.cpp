#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "../cell_level_apply/cell_level_apply_cpp.cpp"
#include "../cell_transfer/cell_transfer_cpp.cpp"

namespace {

constexpr int META_STRIDE = 16;

template <typename T>
struct LevelView {
    int kind;
    int n;
    int P;
    int dense;
    T* sx;
    T* sy;
    T* diag;
    T* inv;
    T* cf;
    T* buf0;
    T* buf1;
    T* rhs;
    T* cinv;
    int64_t cinv_m;
};

template <typename T>
inline void apply_level_view(
    const LevelView<T>& lv, const T* x, const T* b, T* out,
    int mode, double omega, int64_t arithmetic, int64_t symmetric) {
    cell_level_apply<T>(
        lv.cf, nullptr, lv.sx, nullptr, lv.sy, nullptr,
        lv.diag, nullptr, lv.inv, nullptr, const_cast<T*>(x), nullptr,
        const_cast<T*>(b), nullptr, out, nullptr,
        int64_t(lv.n), int64_t(lv.P), arithmetic, symmetric, mode, omega);
}

template <typename F, typename D, int MODE>
inline void apply_top_mixed(
    const LevelView<F>& lv, const F* x, const D* b, F* out,
    double omega, int64_t arithmetic, int64_t symmetric) {
    const int n = lv.n;
    const int lo = n / 4;
    const int hi = 3 * n / 4;
    const F omf = F(omega);
    const F* dgl_all = lv.diag;
    const F* sxl_all = lv.sx;
    const F* syl_all = lv.sy;
    const F* xl_all = x;
    const F* inv_all = lv.diag;
    if constexpr (MODE == 3) {
        for_each_patch_rows(n, lv.P, [&](int64_t l, int64_t first, int64_t last) {
            const int64_t off = l * n * n;
            const F* __restrict__ dl = dgl_all + off;
            const D* __restrict__ bl = b + off;
            F* __restrict__ ol = out + off;
            if (l + 1 == lv.P) {
                for (int64_t k = first * n; k < last * n; ++k)
                    ol[k] = omf * F(bl[k]) / dl[k];
                return;
            }
            for (int64_t i = first; i < last; ++i) {
                const int64_t row = i * n;
                if (i >= lo && i < hi) {
                    for (int j = 0; j < lo; ++j)
                        ol[row + j] = omf * F(bl[row + j]) / dl[row + j];
                    for (int j = hi; j < n; ++j)
                        ol[row + j] = omf * F(bl[row + j]) / dl[row + j];
                } else {
                    for (int j = 0; j < n; ++j)
                        ol[row + j] = omf * F(bl[row + j]) / dl[row + j];
                }
            }
        });
        return;
    }
    for_each_patch_rows(n, lv.P, [&](int64_t l, int64_t first, int64_t last) {
        const int64_t off = l * n * n;
        const F* __restrict__ dl = dgl_all + off;
        const F* __restrict__ sxl = sxl_all + off;
        const F* __restrict__ syl = syl_all + off;
        const F* __restrict__ xl = xl_all + off;
        const D* __restrict__ bl = b + off;
        F* __restrict__ ol = out + off;
        const bool ring = (l + 1 < lv.P);
        const int inner_first = std::max(int(first), 1);
        const int inner_last = std::min(int(last), n - 1);
        if (n >= 2) {
            for (int i = inner_first; i < inner_last; ++i) {
                const int64_t row = int64_t(i) * n;
                if (ring && i >= lo && i < hi) {
                    for (int j = 1; j < lo; ++j) {
                        const int64_t id = row + j;
                        const F base = dl[id] * xl[id]
                            - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                            - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
                        if constexpr (MODE == 1) ol[id] = F(bl[id]) - base;
                        else ol[id] = xl[id] + omf * (F(bl[id]) - base) / dl[id];
                    }
                    for (int j = hi; j + 1 < n; ++j) {
                        const int64_t id = row + j;
                        const F base = dl[id] * xl[id]
                            - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                            - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
                        if constexpr (MODE == 1) ol[id] = F(bl[id]) - base;
                        else ol[id] = xl[id] + omf * (F(bl[id]) - base) / dl[id];
                    }
                } else {
                    for (int j = 1; j + 1 < n; ++j) {
                        const int64_t id = row + j;
                        const F base = dl[id] * xl[id]
                            - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                            - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
                        if constexpr (MODE == 1) ol[id] = F(bl[id]) - base;
                        else ol[id] = xl[id] + omf * (F(bl[id]) - base) / dl[id];
                    }
                }
            }
            for (int k = 0; k < 2; ++k) {
                const int i = (k == 0) ? 0 : (n - 1);
                if (i < first || i >= last) continue;
                const int64_t row = int64_t(i) * n;
                for (int j = 0; j < n; ++j) {
                    const int64_t id = row + j;
                    F v = dl[id] * xl[id];
                    if (i > 0) v -= sxl[id - n] * xl[id - n];
                    if (i + 1 < n) v -= sxl[id] * xl[id + n];
                    if (j > 0) v -= syl[id - 1] * xl[id - 1];
                    if (j + 1 < n) v -= syl[id] * xl[id + 1];
                    if constexpr (MODE == 1) ol[id] = F(bl[id]) - v;
                    else ol[id] = xl[id] + omf * (F(bl[id]) - v) / dl[id];
                }
            }
            for (int k = 0; k < 2; ++k) {
                const int j = (k == 0) ? 0 : (n - 1);
                for (int i = inner_first; i < inner_last; ++i) {
                    const int64_t id = int64_t(i) * n + j;
                    F v = dl[id] * xl[id]
                        - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n];
                    if (j > 0) v -= syl[id - 1] * xl[id - 1];
                    if (j + 1 < n) v -= syl[id] * xl[id + 1];
                    if constexpr (MODE == 1) ol[id] = F(bl[id]) - v;
                    else ol[id] = xl[id] + omf * (F(bl[id]) - v) / dl[id];
                }
            }
        } else {
            for (int64_t k = 0; k < int64_t(n) * n; ++k) {
                if constexpr (MODE == 1) ol[k] = F(bl[k]) - xl[k];
                else ol[k] = xl[k] + omf * (F(bl[k]) - xl[k]) / dl[k];
            }
        }
    });
    // on one thread: neighbouring faces add to the same coarse cells
    for_each_cf_face_compact<F>(n, lv.P, lv.cf, arithmetic,
        [&](int64_t f, int64_t iid, int64_t c, int64_t b_, int64_t a,
            F S, int64_t lower) {
            if (symmetric != 0) {
                const F Ssym = F(2.0 / 3.0) * S;
                const F wc = F(15.0 / 16.0);
                const F wb = lower ? F(5.0 / 32.0) : F(-3.0 / 32.0);
                const F wa = lower ? F(-3.0 / 32.0) : F(5.0 / 32.0);
                const F diff = x[f] - wc * x[c] - wb * x[b_] - wa * x[a];
                const F t = Ssym * diff;
                const F vals[4] = {
                    t - Ssym * x[f],
                    -wc * t - Ssym * wc * wc * x[c],
                    -wb * t - Ssym * wb * wb * x[b_],
                    -wa * t - Ssym * wa * wa * x[a],
                };
                const int64_t rows[4] = {f, c, b_, a};
                for (int q = 0; q < 4; ++q) {
                    if constexpr (MODE == 1) out[rows[q]] -= vals[q];
                    else out[rows[q]] -= omf * vals[q] / inv_all[rows[q]];
                }
            } else {
                const F wb = lower ? F(1.0 / 12.0) : F(-1.0 / 20.0);
                const F wa = lower ? F(-1.0 / 20.0) : F(1.0 / 12.0);
                const F fl = S * (F(-0.2) * x[iid] - F(1.0 / 3.0) * x[f]
                                  + F(0.5) * x[c] + wb * x[b_] + wa * x[a]);
                const F vf = -fl - F(1.0 / 3.0) * S * x[f];
                const F vc = fl - F(0.5) * S * x[c];
                if constexpr (MODE == 1) {
                    out[f] -= vf;
                    out[c] -= vc;
                } else {
                    out[f] -= omf * vf / inv_all[f];
                    out[c] -= omf * vc / inv_all[c];
                }
            }
        });
}

template <typename T>
inline T* vcycle_view(
    LevelView<T>* levels, int idx, int nlevels, T* b,
    int64_t arithmetic, int64_t symmetric, double omega,
    int64_t smoothing_steps, int64_t extra_smoothing) {
    LevelView<T>& lv = levels[idx];
    if (idx + 1 == nlevels) {
        const T* cinv = lv.cinv;
        const int m = lv.dense;
        T* out = lv.buf0;
        for (int i = 0; i < m; ++i) {
            T sum = T(0.0);
            const T* row = cinv + int64_t(i) * m;
            for (int j = 0; j < m; ++j) sum += row[j] * b[j];
            out[i] = sum;
        }
        return out;
    }
    T* x = lv.buf0;
    T* work = lv.buf1;
    const int extra = (extra_smoothing != 0 && idx >= 2 && smoothing_steps > 0) ? 1 : 0;
    const int nu = int(smoothing_steps) + extra;
    if (nu >= 1) {
        apply_level_view(lv, b, b, x, 3, omega, arithmetic, symmetric);
        for (int s = 1; s < nu; ++s) {
            apply_level_view(lv, x, b, work, 2, omega, arithmetic, symmetric);
            std::swap(x, work);
        }
    }
    apply_level_view(lv, x, b, work, 1, omega, arithmetic, symmetric);
    LevelView<T>& child = levels[idx + 1];
    T* child_b = child.rhs;
    if (child.kind == 0) {
        cell_transfer<T>(work, nullptr, child_b, nullptr, lv.n, lv.P, 1);
    } else {
        cell_transfer<T>(work, nullptr, child_b, nullptr, lv.n, 1, 3);
    }
    T* child_x = vcycle_view(levels, idx + 1, nlevels, child_b,
                             arithmetic, symmetric, omega, smoothing_steps,
                             extra_smoothing);
    if (child.kind == 0) {
        cell_transfer<T>(child_x, nullptr, x, nullptr, lv.n, lv.P, 4);
    } else {
        cell_transfer<T>(child_x, nullptr, x, nullptr, lv.n, 1, 5);
    }
    apply_level_view(lv, x, b, work, 2, omega, arithmetic, symmetric);
    for (int s = 0; s < extra; ++s) {
        apply_level_view(lv, work, b, x, 2, omega, arithmetic, symmetric);
        std::swap(x, work);
    }
    return work;
}

template <typename D>
inline void outer_apply_dynamic(
    const D* cf, const D* sx, const D* sy, const D* side,
    int n, int P, int64_t arithmetic, int64_t symmetric,
    int64_t boundary_mask, double reaction, double vol0,
    const D* in, D* out) {
    const int64_t nc = int64_t(n) * n;
    const int lo = n / 4;
    const int hi = 3 * n / 4;
    for_each_patch_rows(n, P, [&](int64_t l, int64_t first, int64_t last) {
        const double vol = std::ldexp(vol0, -2 * int(l));
        const D* sxl = sx + l * nc;
        const D* syl = sy + l * nc;
        const D* xl = in + l * nc;
        D* ol = out + l * nc;
        const D rv = D(reaction * vol);
        const bool ring = (l + 1 < P);
        const int inner_first = std::max(int(first), 1);
        const int inner_last = std::min(int(last), n - 1);
        auto diag_at = [&](int i, int j) -> D {
            const int64_t id = int64_t(i) * n + j;
            D d = rv;
            if (i > 0) d += sxl[id - n];
            if (i + 1 < n) d += sxl[id];
            if (j > 0) d += syl[id - 1];
            if (j + 1 < n) d += syl[id];
            if (l == 0) {
                if ((boundary_mask & 1) && i == 0) d += D(2.0) * side[j];
                if ((boundary_mask & 2) && i == n - 1)
                    d += D(2.0) * side[n + j];
                if ((boundary_mask & 4) && j == 0)
                    d += D(2.0) * side[2 * n + i];
                if ((boundary_mask & 8) && j == n - 1)
                    d += D(2.0) * side[3 * n + i];
            }
            return d;
        };
        auto cell_fast = [&](int i, int j) {
            const int64_t id = int64_t(i) * n + j;
            const D d = rv + sxl[id - n] + sxl[id] + syl[id - 1] + syl[id];
            ol[id] = d * xl[id]
                   - sxl[id - n] * xl[id - n] - sxl[id] * xl[id + n]
                   - syl[id - 1] * xl[id - 1] - syl[id] * xl[id + 1];
        };
        auto cell = [&](int i, int j) {
            const int64_t id = int64_t(i) * n + j;
            D v = diag_at(i, j) * xl[id];
            if (i > 0) v -= sxl[id - n] * xl[id - n];
            if (i + 1 < n) v -= sxl[id] * xl[id + n];
            if (j > 0) v -= syl[id - 1] * xl[id - 1];
            if (j + 1 < n) v -= syl[id] * xl[id + 1];
            ol[id] = v;
        };
        if (n >= 2) {
            for (int i = inner_first; i < inner_last; ++i) {
                if (ring && i >= lo && i < hi) {
                    for (int j = 1; j < lo; ++j) cell_fast(i, j);
                    for (int j = hi; j + 1 < n; ++j) cell_fast(i, j);
                } else {
                    for (int j = 1; j + 1 < n; ++j) cell_fast(i, j);
                }
            }
            for (int k = 0; k < 2; ++k) {
                const int i = (k == 0) ? 0 : (n - 1);
                if (i < first || i >= last) continue;
                for (int j = 0; j < n; ++j) cell(i, j);
            }
            for (int k = 0; k < 2; ++k) {
                const int j = (k == 0) ? 0 : (n - 1);
                for (int i = inner_first; i < inner_last; ++i) cell(i, j);
            }
        } else {
            for (int64_t id = 0; id < nc; ++id) ol[id] = diag_at(0, 0) * xl[id];
        }
    });
    // Add the full coarse-fine terms (including their diagonal).
    for_each_cf_face_compact<D>(n, P, cf, arithmetic,
        [&](int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a,
            D S, int64_t lower) {
            if (symmetric != 0) {
                const D Ssym = D(2.0 / 3.0) * S;
                const D wc = D(15.0 / 16.0);
                const D wb = lower ? D(5.0 / 32.0) : D(-3.0 / 32.0);
                const D wa = lower ? D(-3.0 / 32.0) : D(5.0 / 32.0);
                const D diff = in[f] - wc * in[c] - wb * in[b] - wa * in[a];
                const D t = Ssym * diff;
                out[f] += t;
                out[c] -= wc * t;
                out[b] -= wb * t;
                out[a] -= wa * t;
            } else {
                const D wb = lower ? D(1.0 / 12.0) : D(-1.0 / 20.0);
                const D wa = lower ? D(-1.0 / 20.0) : D(1.0 / 12.0);
                const D fl = S * (D(-0.2) * in[iid] - D(1.0 / 3.0) * in[f]
                                  + D(0.5) * in[c] + wb * in[b] + wa * in[a]);
                out[f] -= fl;
                out[c] += fl;
            }
        });
}

template <typename F, typename D>
inline F* vcycle_top(
    LevelView<F>* levels, int nlevels, const D* b,
    int64_t arithmetic, int64_t symmetric, double omega,
    int64_t smoothing_steps, int64_t extra_smoothing) {
    LevelView<F>& lv = levels[0];
    if (nlevels == 1) {
        const F* cinv = lv.cinv;
        const int m = lv.dense;
        F* out = lv.buf0;
        for (int i = 0; i < m; ++i) {
            D sum = D(0.0);
            const F* row = cinv + int64_t(i) * m;
            for (int j = 0; j < m; ++j) sum += D(row[j]) * b[j];
            out[i] = F(sum);
        }
        return out;
    }
    F* x = lv.buf0;
    F* work = lv.buf1;
    const int extra = (extra_smoothing != 0 && smoothing_steps > 0) ? 1 : 0;
    const int nu = int(smoothing_steps) + extra;
    if (nu >= 1) {
        apply_top_mixed<F, D, 3>(lv, nullptr, b, x, omega, arithmetic, symmetric);
        for (int s = 1; s < nu; ++s) {
            apply_top_mixed<F, D, 2>(lv, x, b, work, omega, arithmetic, symmetric);
            std::swap(x, work);
        }
    }
    apply_top_mixed<F, D, 1>(lv, x, b, work, omega, arithmetic, symmetric);
    LevelView<F>& child = levels[1];
    F* child_b = child.rhs;
    if (child.kind == 0) {
        cell_transfer<F>(work, nullptr, child_b, nullptr, lv.n, lv.P, 1);
    } else {
        cell_transfer<F>(work, nullptr, child_b, nullptr, lv.n, 1, 3);
    }
    F* child_x = vcycle_view(levels, 1, nlevels, child_b, arithmetic,
                             symmetric, omega, smoothing_steps, extra_smoothing);
    if (child.kind == 0) {
        cell_transfer<F>(child_x, nullptr, x, nullptr, lv.n, lv.P, 4);
    } else {
        cell_transfer<F>(child_x, nullptr, x, nullptr, lv.n, 1, 5);
    }
    apply_top_mixed<F, D, 2>(lv, x, b, work, omega, arithmetic, symmetric);
    for (int s = 0; s < extra; ++s) {
        apply_top_mixed<F, D, 2>(lv, work, b, x, omega, arithmetic, symmetric);
        std::swap(x, work);
    }
    return work;
}

}  // namespace

template <typename F, typename D>
void cell_solve(
    F* data, const int64_t* data_shape,
    int64_t* meta, const int64_t* meta_shape,
    D* outer_sx, const int64_t* outer_sx_shape,
    D* outer_sy, const int64_t* outer_sy_shape,
    D* outer_cf, const int64_t* outer_cf_shape,
    D* outer_side, const int64_t* outer_side_shape,
    D* b, const int64_t* b_shape,
    D* x, const int64_t* x_shape,
    D* r, const int64_t* r_shape,
    D* p, const int64_t* p_shape,
    D* v, const int64_t* v_shape,
    D* z, const int64_t* z_shape,
    D* t, const int64_t* t_shape,
    double* stats, const int64_t* stats_shape,
    int64_t m, int64_t n, int64_t npatches, int64_t nlevels,
    int64_t arithmetic, int64_t symmetric, int64_t max_iterations,
    double rtol, double omega, int64_t smoothing_steps,
    int64_t extra_smoothing, double reaction, double vol0,
    int64_t boundary_mask) {
    (void)data_shape; (void)meta_shape; (void)outer_sx_shape; (void)outer_sy_shape;
    (void)outer_cf_shape; (void)outer_side_shape; (void)b_shape; (void)x_shape;
    (void)r_shape; (void)p_shape; (void)v_shape; (void)z_shape; (void)t_shape;
    (void)stats_shape;
    const int nl = int(nlevels);
    LevelView<F> levels[64];
    for (int l = 0; l < nl; ++l) {
        const int64_t* row = meta + int64_t(l) * META_STRIDE;
        LevelView<F>& lv = levels[l];
        lv.kind = int(row[0]);
        lv.n = int(row[1]);
        lv.P = int(row[2]);
        lv.dense = int(row[3]);
        lv.sx = data + row[4];
        lv.sy = data + row[5];
        lv.diag = data + row[6];
        lv.inv = data + row[7];
        lv.cf = data + row[8];
        lv.buf0 = data + row[9];
        lv.buf1 = data + row[10];
        lv.rhs = row[11] ? data + row[11] : nullptr;
        lv.cinv = row[12] ? data + row[12] : nullptr;
        lv.cinv_m = row[13];
    }
    const int threads = patchwork_threads::team(m, CELL_MIN_PARALLEL);
    auto each = [&](auto&& body) {
        patchwork_threads::split(m, threads, [&](int64_t first, int64_t last) {
            for (int64_t i = first; i < last; ++i) body(i);
        });
    };
    // Two sums of body(i, first_sum, second_sum) over the cells. The threads' shares are
    // added in their order, so a thread count always gives the same bits.
    auto sums = [&](auto&& body) {
        std::pair<double, double> total{0.0, 0.0};
        if (threads == 1) {
            for (int64_t i = 0; i < m; ++i) body(i, total.first, total.second);
            return total;
        }
        struct alignas(64) Share { double one = 0.0, two = 0.0; };
        std::vector<Share> shares(static_cast<size_t>(threads));
        patchwork_threads::split(threads, threads, [&](int64_t begin, int64_t end) {
            for (int64_t share = begin; share < end; ++share) {
                double one = 0.0, two = 0.0;
                const int64_t last = m * (share + 1) / threads;
                for (int64_t i = m * share / threads; i < last; ++i) body(i, one, two);
                shares[share] = {one, two};
            }
        });
        for (const Share& share : shares) {
            total.first += share.one;
            total.second += share.two;
        }
        return total;
    };
    auto outer_apply = [&](const D* in, D* out) {
        outer_apply_dynamic<D>(
            outer_cf, outer_sx, outer_sy, outer_side, int(n), int(npatches),
            arithmetic, symmetric, boundary_mask, reaction, vol0, in, out);
    };
    auto precondition = [&](const D* source, D* target) {
        F* result = vcycle_top<F, D>(levels, nl, source, arithmetic,
                                     symmetric, omega, smoothing_steps,
                                     extra_smoothing);
        each([&](int64_t i) { target[i] = D(result[i]); });
    };
    auto true_residual = [&](D* work) {
        outer_apply(x, work);
        each([&](int64_t i) { work[i] = b[i] - work[i]; });
    };
    auto dot = [&](const D* a, const D* c) {
        return sums([&](int64_t i, double& sum, double&) {
            sum += double(a[i]) * double(c[i]);
        }).first;
    };
    auto norm = [&](const D* a) { return std::sqrt(dot(a, a)); };
    each([&](int64_t i) { x[i] = D(0.0); });
    double bnorm = norm(b);
    stats[0] = 0.0;
    stats[1] = 1.0;
    stats[2] = 0.0;
    stats[3] = 0.0;
    if (bnorm == 0.0) {
        stats[1] = 0.0;
        stats[2] = 1.0;
        return;
    }
    each([&](int64_t i) { r[i] = b[i]; });
    double rho = 1.0, alpha = 1.0, om = 1.0;
    double rho_current = bnorm * bnorm;
    int64_t iterations = 0;
    double last_rel = 1.0;
    bool converged = false;
    bool failed = false;
    while (iterations < max_iterations) {
        ++iterations;
        const double rho_new = rho_current;
        if (!std::isfinite(rho_new) || rho_new == 0.0) {
            failed = true;
            break;
        }
        if (iterations == 1) {
            each([&](int64_t i) { p[i] = r[i]; });
        } else {
            if (om == 0.0 || !std::isfinite(om)) { failed = true; break; }
            double beta = (rho_new / rho) * (alpha / om);
            if (!std::isfinite(beta)) { failed = true; break; }
            const D bd = D(beta);
            const D bdom = D(beta * om);
            each([&](int64_t i) { p[i] = r[i] + bd * p[i] - bdom * v[i]; });
        }
        precondition(p, z);
        outer_apply(z, v);
        double denom = dot(b, v);
        if (denom == 0.0 || !std::isfinite(denom)) { failed = true; break; }
        alpha = rho_new / denom;
        if (alpha != 0.0) each([&](int64_t i) { x[i] += D(alpha) * z[i]; });
        each([&](int64_t i) { r[i] -= D(alpha) * v[i]; });
        precondition(r, z);
        outer_apply(z, t);
        const auto [tt, ts] = sums([&](int64_t i, double& square, double& product) {
            const double ti = double(t[i]);
            square += ti * ti;
            product += ti * double(r[i]);
        });
        if (tt == 0.0 || !std::isfinite(tt)) { failed = true; break; }
        om = ts / tt;
        if (!std::isfinite(om)) { failed = true; break; }
        if (om != 0.0) each([&](int64_t i) { x[i] += D(om) * z[i]; });
        const auto [r2, rho_next] = sums([&](int64_t i, double& square, double& product) {
            const D ri = r[i] - D(om) * t[i];
            r[i] = ri;
            square += double(ri) * double(ri);
            product += double(b[i]) * double(ri);
        });
        rho = rho_new;
        rho_current = rho_next;
        if (om == 0.0) { failed = true; break; }
        const double rnorm = std::sqrt(r2);
        if (rnorm <= rtol * bnorm) {
            true_residual(t);
            const double rel = norm(t) / bnorm;
            last_rel = rel;
            if (rel <= rtol) { converged = true; break; }
            each([&](int64_t i) {
                r[i] = t[i];
                p[i] = D(0.0);
                v[i] = D(0.0);
            });
            rho_current = dot(b, t);
            rho = alpha = om = 1.0;
        }
    }
    if (!converged) {
        true_residual(t);
        last_rel = norm(t) / bnorm;
    }
    stats[0] = double(iterations);
    stats[1] = last_rel;
    stats[2] = converged ? 1.0 : 0.0;
    stats[3] = failed ? 1.0 : 0.0;
}
