#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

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
    int band;  // cells in the band below the diagonal of the factor in cinv, 0 for a dense inverse
};

// The loops over a run of cells: functions of their own, so that the compiler knows that
// the output overlaps no input and keeps the constants in registers.

// The first Jacobi step, from zero.
template <typename F, typename B>
inline void jacobi_run(F* __restrict__ out, const B* __restrict__ b,
                       const F* __restrict__ d, F omega, int64_t count) {
#pragma omp simd
    for (int64_t j = 0; j < count; ++j) out[j] = omega * F(b[j]) / d[j];
}

// The residual (Residual) or a weighted Jacobi step at the cells [first, last) of a row of
// n cells; sx, sy and d start at the row.
template <bool Residual, typename F, typename B>
inline void stencil_run(
    F* __restrict__ out, const B* __restrict__ b, const F* __restrict__ d,
    const F* __restrict__ sx, const F* __restrict__ sy, const F* __restrict__ up,
    const F* __restrict__ at, const F* __restrict__ down, F omega, int64_t n,
    int64_t first, int64_t last) {
#pragma omp simd
    for (int64_t j = first; j < last; ++j) {
        const F value = d[j] * at[j] - sx[j - n] * up[j] - sx[j] * down[j]
            - sy[j - 1] * at[j - 1] - sy[j] * at[j + 1];
        if constexpr (Residual) out[j] = F(b[j]) - value;
        else out[j] = at[j] + omega * (F(b[j]) - value) / d[j];
    }
}

// The operator at the cells [first, last), away from the sides of the patch.
template <typename D, typename X>
inline void operator_run(
    D* __restrict__ out, const D* __restrict__ sx, const D* __restrict__ sy,
    const X* __restrict__ in, D reaction, int64_t n, int64_t first, int64_t last) {
#pragma omp simd
    for (int64_t id = first; id < last; ++id) {
        const D d = reaction + sx[id - n] + sx[id] + sy[id - 1] + sy[id];
        out[id] = d * D(in[id]) - sx[id - n] * D(in[id - n]) - sx[id] * D(in[id + n])
            - sy[id - 1] * D(in[id - 1]) - sy[id] * D(in[id + 1]);
    }
}

// Adds the products of two pairs of vectors.
template <typename D>
struct Products {
    const D *a, *c, *d, *e;

    void operator()(int64_t first, int64_t last, CellSums& total) const {
        const D *const a_ = a, *const c_ = c, *const d_ = d, *const e_ = e;
        double one = 0.0, two = 0.0;
#pragma omp simd reduction(+ : one, two)
        for (int64_t i = first; i < last; ++i) {
            one += double(a_[i]) * double(c_[i]);
            two += double(d_[i]) * double(e_[i]);
        }
        total.one += one;
        total.two += two;
    }

    void cell(int64_t i, CellSums& total) const {
        total.one += double(a[i]) * double(c[i]);
        total.two += double(d[i]) * double(e[i]);
    }
};

// p = r + beta p - omega v
template <typename D>
inline void combine_run(D* __restrict__ p, const D* __restrict__ r,
                        const D* __restrict__ v, D beta, D omega, int64_t count) {
#pragma omp simd
    for (int64_t i = 0; i < count; ++i) p[i] = r[i] + beta * p[i] - omega * v[i];
}

template <typename D>
inline void subtract_run(D* __restrict__ r, const D* __restrict__ v, D alpha,
                         int64_t count) {
#pragma omp simd
    for (int64_t i = 0; i < count; ++i) r[i] -= alpha * v[i];
}

// The end of an iteration: x and r, and the sums of r r and b r.
template <typename F, typename D>
inline void finish_run(
    D* __restrict__ x, D* __restrict__ r, const F* __restrict__ step,
    const F* __restrict__ second, const D* __restrict__ t, const D* __restrict__ b,
    D alpha, D omega, int64_t count, CellSums& total) {
    double one = 0.0, two = 0.0;
#pragma omp simd reduction(+ : one, two)
    for (int64_t i = 0; i < count; ++i) {
        x[i] += alpha * D(step[i]) + omega * D(second[i]);
        const D left = r[i] - omega * t[i];
        r[i] = left;
        one += double(left) * double(left);
        two += double(b[i]) * double(left);
    }
    total.one += one;
    total.two += two;
}

// One row of the residual (Residual) or of a weighted Jacobi step, without the coarse-fine
// faces. `up`, `at` and `down` are the rows i - 1, i and i + 1 of x.
template <bool Residual, typename F, typename B>
inline void stencil_row(
    const LevelView<F>& lv, int64_t l, int64_t i, const F* __restrict__ up,
    const F* __restrict__ at, const F* __restrict__ down, const B* b_all, F* out_all,
    F omega) {
    const int64_t n = lv.n, row = (l * n + i) * n;
    const F* __restrict__ d = lv.diag + row;
    const F* __restrict__ sx = lv.sx + row;
    const F* __restrict__ sy = lv.sy + row;
    const B* __restrict__ b = b_all + row;
    F* __restrict__ out = out_all + row;
    auto put = [&](int64_t j, F value) {
        if constexpr (Residual) out[j] = F(b[j]) - value;
        else out[j] = at[j] + omega * (F(b[j]) - value) / d[j];
    };
    auto edge_cell = [&](int64_t j) {
        F value = d[j] * at[j];
        if (i > 0) value -= sx[j - n] * up[j];
        if (i + 1 < n) value -= sx[j] * down[j];
        if (j > 0) value -= sy[j - 1] * at[j - 1];
        if (j + 1 < n) value -= sy[j] * at[j + 1];
        put(j, value);
    };
    if (i == 0 || i == n - 1) {
        for (int64_t j = 0; j < n; ++j) edge_cell(j);
        return;
    }
    auto inner = [&](int64_t first, int64_t last) {
        stencil_run<Residual>(out, b, d, sx, sy, up, at, down, omega, n, first, last);
    };
    const int64_t lo = n / 4, hi = 3 * n / 4;
    edge_cell(0);
    if (l + 1 < lv.P && i >= lo && i < hi) {
        inner(1, lo);
        inner(hi, n - 1);
    } else {
        inner(1, n - 1);
    }
    edge_cell(n - 1);
}

// The coarse-fine faces of `stencil_row`: patch l is written to out + l n^2, the finest
// patch to last + l n^2.
template <bool Residual, typename F>
inline void stencil_faces(
    const LevelView<F>& lv, const F* x, F* out, F* last, F omega,
    int64_t arithmetic, int64_t symmetric) {
    const int64_t finest = int64_t(lv.P - 1) * lv.n * lv.n;
    const F* const diag = lv.diag;
    auto put = [=](int64_t id, F value) {
        if constexpr (Residual) (id < finest ? out : last)[id] -= value;
        else out[id] -= omega * value / diag[id];
    };
    // symmetric faces on one thread: neighbours add to the same coarse cells
    const int threads = symmetric != 0 ? 1 : PatchRows(lv.n, lv.P).threads;
    for_each_cf_face_compact<F>(lv.n, lv.P, lv.cf, arithmetic,
        [&](int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a, F S, int64_t lower) {
            if (symmetric != 0) {
                const F Ssym = F(2.0 / 3.0) * S;
                const F wc = F(15.0 / 16.0);
                const F wb = lower ? F(5.0 / 32.0) : F(-3.0 / 32.0);
                const F wa = lower ? F(-3.0 / 32.0) : F(5.0 / 32.0);
                const F t = Ssym * (x[f] - wc * x[c] - wb * x[b] - wa * x[a]);
                put(f, t - Ssym * x[f]);
                put(c, -wc * t - Ssym * wc * wc * x[c]);
                put(b, -wb * t - Ssym * wb * wb * x[b]);
                put(a, -wa * t - Ssym * wa * wa * x[a]);
            } else {
                const F wb = lower ? F(1.0 / 12.0) : F(-1.0 / 20.0);
                const F wa = lower ? F(-1.0 / 20.0) : F(1.0 / 12.0);
                const F fl = S * (F(-0.2) * x[iid] - F(1.0 / 3.0) * x[f]
                                  + F(0.5) * x[c] + wb * x[b] + wa * x[a]);
                put(f, -fl - F(1.0 / 3.0) * S * x[f]);
                put(c, fl - F(0.5) * S * x[c]);
            }
        }, threads);
}

// A weighted Jacobi step from x to out, or the residual of x, as `stencil_faces` writes it.
template <bool Residual, typename F, typename B>
inline void stencil(
    const LevelView<F>& lv, const F* x, const B* b, F* out, F* last, F omega,
    int64_t arithmetic, int64_t symmetric) {
    const int64_t n = lv.n;
    for_each_patch_rows(n, lv.P, [&](int64_t l, int64_t first, int64_t end) {
        F* to = l + 1 < lv.P ? out : last;
        for (int64_t i = first; i < end; ++i) {
            const F* at = x + (l * n + i) * n;
            stencil_row<Residual>(lv, l, i, at - n, at, at + n, b, to, omega);
        }
    });
    stencil_faces<Residual>(lv, x, out, last, omega, arithmetic, symmetric);
}

// The first Jacobi step, from zero, into x and its residual, in one pass over the memory.
// The rows of x next to a thread's own are computed a second time, in a buffer of its own.
template <typename F, typename B>
inline void smooth_and_residual(
    const LevelView<F>& lv, const B* b, F* x, F* out, F* last, F omega,
    int64_t arithmetic, int64_t symmetric) {
    const int64_t n = lv.n;
    const PatchRows rows(n, lv.P);
    for_each_patch_rows(n, lv.P, [&](int64_t l, int64_t first, int64_t end) {
        std::vector<F> beside(static_cast<size_t>(2 * n), F(0.0));
        auto smooth = [&](int64_t i, F* to) {
            const int64_t row = (l * n + i) * n;
            rows.runs(l, i, i + 1, [&](int64_t begin, int64_t stop) {
                jacobi_run(to + (begin - row), b + begin, lv.diag + begin, omega,
                           stop - begin);
            });
            return static_cast<const F*>(to);
        };
        F* own = x + l * n * n;
        F* to = l + 1 < lv.P ? out : last;
        const F* up = first > 0 ? smooth(first - 1, beside.data()) : nullptr;
        const F* at = smooth(first, own + first * n);
        for (int64_t i = first; i < end; ++i) {
            const F* down = nullptr;
            if (i + 1 < end) down = smooth(i + 1, own + (i + 1) * n);
            else if (i + 1 < n) down = smooth(i + 1, beside.data() + n);
            stencil_row<true>(lv, l, i, up, at, down, b, to, omega);
            up = at;
            at = down;
        }
    });
    stencil_faces<true>(lv, static_cast<const F*>(x), out, last, omega, arithmetic, symmetric);
}

// y -= factor * c and the sum of c * y over the band below the diagonal.
template <typename F>
inline void band_subtract(F* __restrict__ y, const F* __restrict__ c, F factor, int count) {
#pragma omp simd
    for (int k = 0; k < count; ++k) y[k] -= c[k] * factor;
}

template <typename F>
inline F band_product(const F* __restrict__ y, const F* __restrict__ c, int count) {
    F sum = F(0.0);
#pragma omp simd reduction(+ : sum)
    for (int k = 0; k < count; ++k) sum += c[k] * y[k];
    return sum;
}

// Solve L D L^T x = b. Column j of the factor holds 1 / D_j and the `band` entries of L below it.
template <typename F, typename B>
inline void band_solve(const F* factor, int m, int band, const B* b, F* x) {
    const int64_t stride = int64_t(band) + 1;
    for (int j = 0; j < m; ++j) x[j] = F(b[j]);
    for (int j = 0; j < m; ++j)
        band_subtract(x + j + 1, factor + j * stride + 1, x[j], std::min(band, m - 1 - j));
    for (int j = m - 1; j >= 0; --j) {
        const F* column = factor + j * stride;
        x[j] = x[j] * column[0]
            - band_product(x + j + 1, column + 1, std::min(band, m - 1 - j));
    }
}

// One V-cycle for the right-hand side b of level idx, from zero; returns the buffer of the
// level that holds the result.
template <typename F, typename B>
inline F* vcycle(
    LevelView<F>* levels, int idx, int nlevels, const B* b,
    int64_t arithmetic, int64_t symmetric, double omega,
    int64_t smoothing_steps, int64_t extra_smoothing, int64_t boundary_mask) {
    LevelView<F>& lv = levels[idx];
    if (idx + 1 == nlevels) {
        const F* cinv = lv.cinv;
        const int m = lv.dense;
        F* out = lv.buf0;
        if (lv.band > 0) {
            band_solve(cinv, m, lv.band, b, out);
            return out;
        }
        for (int i = 0; i < m; ++i) {
            B sum = B(0.0);
            const F* row = cinv + int64_t(i) * m;
            for (int j = 0; j < m; ++j) sum += B(row[j]) * b[j];
            out[i] = F(sum);
        }
        return out;
    }
    F* x = lv.buf0;
    F* work = lv.buf1;
    const F om = F(omega);
    const int64_t n = lv.n;
    const int extra = (extra_smoothing != 0 && idx >= 2 && smoothing_steps > 0) ? 1 : 0;
    const int nu = int(smoothing_steps) + extra;
    LevelView<F>& child = levels[idx + 1];
    F* child_b = child.rhs;
    // The next level keeps all patches but the finest: their residual goes there at once.
    F* const outside = child.kind == 0 ? child_b : work;
    // one pass saves memory traffic, but costs time where the level is in the cache anyway
    if (nu == 1 && PatchRows(n, lv.P).cells >= CELL_MIN_PARALLEL) {
        smooth_and_residual(lv, b, x, outside, work, om, arithmetic, symmetric);
    } else {
        // the first step from zero; without any the cycle starts at zero
        const PatchRows rows(n, lv.P);
        for_each_patch_rows(n, lv.P, [&](int64_t l, int64_t first, int64_t end) {
            rows.runs(l, first, end, [&](int64_t begin, int64_t stop) {
                if (nu > 0)
                    jacobi_run(x + begin, b + begin, lv.diag + begin, om, stop - begin);
                else
                    std::fill(x + begin, x + stop, F(0.0));
            });
        });
        for (int s = 1; s < nu; ++s) {
            stencil<false>(lv, x, b, work, work, om, arithmetic, symmetric);
            std::swap(x, work);
        }
        stencil<true>(lv, x, b, outside, work, om, arithmetic, symmetric);
    }
    if (child.kind == 0) {
        const F* finest = work + int64_t(lv.P - 1) * n * n;
        F* parent = child_b + int64_t(lv.P - 2) * n * n;
        for_each_patch_rows(n, 1, [&](int64_t, int64_t first, int64_t end) {
            for (int64_t i = std::max(first, n / 4); i < std::min(end, 3 * n / 4); ++i)
                std::fill(parent + i * n + n / 4, parent + i * n + 3 * n / 4, F(0.0));
            restrict_child<F>(finest, parent, n, first, end);
        });
    } else {
        cell_transfer<F>(work, nullptr, child_b, nullptr, n, 1, 3, boundary_mask);
    }
    F* child_x = vcycle<F, F>(levels, idx + 1, nlevels, child_b, arithmetic, symmetric,
                              omega, smoothing_steps, extra_smoothing, boundary_mask);
    if (child.kind == 0) cell_transfer<F>(child_x, nullptr, x, nullptr, n, lv.P, 4, boundary_mask);
    else cell_transfer<F>(child_x, nullptr, x, nullptr, n, 1, 5, boundary_mask);
    stencil<false>(lv, x, b, work, work, om, arithmetic, symmetric);
    for (int s = 0; s < extra; ++s) {
        stencil<false>(lv, work, b, x, x, om, arithmetic, symmetric);
        std::swap(x, work);
    }
    return work;
}

// out = A in on the cells outside the holes, and the sums that `add(first, last, sums)` and
// `add.cell(id, sums)` take over the finished cells. The cells next to a coarse-fine face get their last
// terms after the rows, so they are summed at the end.
template <typename D, typename X, typename Add>
inline CellSums outer_apply(
    const PatchRows& rows, const D* cf, const D* sx, const D* sy, const D* side,
    int64_t arithmetic, int64_t symmetric, int64_t boundary_mask,
    double reaction, double vol0, const X* in, D* out, Add&& add) {
    const int64_t n = rows.n, P = rows.npatches;
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    // Call body(first, last) for the runs of row i that no coarse-fine face changes later.
    auto finished = [&](int64_t l, int64_t i, auto&& body) {
        const bool outside = l > 0, beside = l + 1 < P && i >= lo - 1 && i <= hi;
        if (outside && (i == 0 || i == n - 1)) return;
        const int64_t row = (l * n + i) * n;
        const int64_t first = row + (outside ? 1 : 0), last = row + n - (outside ? 1 : 0);
        if (beside) {
            if (first < row + lo - 1) body(first, row + lo - 1);
            if (row + hi + 1 < last) body(row + hi + 1, last);
        } else if (first < last) {
            body(first, last);
        }
    };
    CellSums total = sum_patch_rows(rows, [&](int64_t l, int64_t begin, int64_t end,
                                                  CellSums& sums) {
        const double vol = std::ldexp(vol0, -2 * int(l));
        const D* __restrict__ sxl = sx + l * nc;
        const D* __restrict__ syl = sy + l * nc;
        const X* __restrict__ xl = in + l * nc;
        D* __restrict__ ol = out + l * nc;
        const D rv = D(reaction * vol);
        for (int64_t i = begin; i < end; ++i) {
            auto edge_cell = [&](int64_t j) {
                const int64_t id = i * n + j;
                D d = rv;
                if (i > 0) d += sxl[id - n];
                if (i + 1 < n) d += sxl[id];
                if (j > 0) d += syl[id - 1];
                if (j + 1 < n) d += syl[id];
                if (l == 0) {
                    if ((boundary_mask & 1) && i == 0) d += D(2.0) * side[j];
                    if ((boundary_mask & 2) && i == n - 1) d += D(2.0) * side[n + j];
                    if ((boundary_mask & 4) && j == 0) d += D(2.0) * side[2 * n + i];
                    if ((boundary_mask & 8) && j == n - 1) d += D(2.0) * side[3 * n + i];
                }
                D v = d * D(xl[id]);
                if (i > 0) v -= sxl[id - n] * D(xl[id - n]);
                if (i + 1 < n) v -= sxl[id] * D(xl[id + n]);
                if (j > 0) v -= syl[id - 1] * D(xl[id - 1]);
                if (j + 1 < n) v -= syl[id] * D(xl[id + 1]);
                ol[id] = v;
            };
            if (i == 0 || i == n - 1) {
                for (int64_t j = 0; j < n; ++j) edge_cell(j);
            } else {
                auto inner = [&](int64_t first, int64_t last) {
                    operator_run(ol, sxl, syl, xl, rv, n, i * n + first, i * n + last);
                };
                edge_cell(0);
                if (l + 1 < P && i >= lo && i < hi) {
                    inner(1, lo);
                    inner(hi, n - 1);
                } else {
                    inner(1, n - 1);
                }
                edge_cell(n - 1);
            }
            finished(l, i, [&](int64_t first, int64_t last) { add(first, last, sums); });
        }
    });
    if (P < 2) return total;
    // Add the full coarse-fine terms (including their diagonal), symmetric ones on one
    // thread: neighbouring faces add to the same coarse cells.
    for_each_cf_face_compact<D>(n, P, cf, arithmetic,
        [&](int64_t f, int64_t iid, int64_t c, int64_t b, int64_t a,
            D S, int64_t lower) {
            if (symmetric != 0) {
                const D Ssym = D(2.0 / 3.0) * S;
                const D wc = D(15.0 / 16.0);
                const D wb = lower ? D(5.0 / 32.0) : D(-3.0 / 32.0);
                const D wa = lower ? D(-3.0 / 32.0) : D(5.0 / 32.0);
                const D diff = D(in[f]) - wc * D(in[c]) - wb * D(in[b]) - wa * D(in[a]);
                const D t = Ssym * diff;
                out[f] += t;
                out[c] -= wc * t;
                out[b] -= wb * t;
                out[a] -= wa * t;
            } else {
                const D wb = lower ? D(1.0 / 12.0) : D(-1.0 / 20.0);
                const D wa = lower ? D(-1.0 / 20.0) : D(1.0 / 12.0);
                const D fl = S * (D(-0.2) * D(in[iid]) - D(1.0 / 3.0) * D(in[f])
                                  + D(0.5) * D(in[c]) + wb * D(in[b]) + wa * D(in[a]));
                out[f] -= fl;
                out[c] += fl;
            }
        }, symmetric != 0 ? 1 : rows.threads);
    // what `finished` left out: the outer cells of a finer patch, and those around the hole
    const CellSums faces = sum_patch_rows(rows, [&](int64_t l, int64_t begin, int64_t end,
                                                  CellSums& sums) {
        const int64_t outside = l > 0 ? 1 : 0;
        for (int64_t i = begin; i < end; ++i) {
            const int64_t row = (l * n + i) * n;
            if (outside && (i == 0 || i == n - 1)) {
                rows.runs(l, i, i + 1, [&](int64_t first, int64_t last) {
                    add(first, last, sums);
                });
                continue;
            }
            if (outside) {
                add.cell(row, sums);
                add.cell(row + n - 1, sums);
            }
            if (l + 1 == P || i < lo - 1 || i > hi) continue;
            const int64_t left = std::max(lo - 1, outside);
            const int64_t right = std::min(hi, n - 1 - outside);
            if (i >= lo && i < hi) {
                if (left < lo) add.cell(row + left, sums);
                if (right >= hi) add.cell(row + right, sums);
            } else {
                add(row + left, row + right + 1, sums);
            }
        }
    });
    total.one += faces.one;
    total.two += faces.two;
    return total;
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
        lv.band = int(row[14]);
    }
    PatchRows rows(n, npatches);
    rows.threads = patchwork_threads::team(m, CELL_MIN_PARALLEL);
    // Calls body(first, last) with runs of cells outside the holes, which stay zero.
    auto each = [&](auto&& body) {
        for_each_patch_rows(rows, [&](int64_t l, int64_t first, int64_t last) {
            rows.runs(l, first, last, body);
        });
    };
    auto sums = [&](auto&& body) {
        return sum_patch_rows(rows, [&](int64_t l, int64_t begin, int64_t end,
                                        CellSums& total) {
            rows.runs(l, begin, end, [&](int64_t first, int64_t last) {
                body(first, last, total);
            });
        });
    };
    auto apply = [&](const auto* in, D* out, auto&& add) {
        return outer_apply<D>(rows, outer_cf, outer_sx, outer_sy, outer_side, arithmetic,
                              symmetric, boundary_mask, reaction, vol0, in, out, add);
    };
    auto products = [](const D* a, const D* c, const D* d, const D* e) {
        return Products<D>{a, c, d, e};
    };
    // The cycle's result stays in its buffer. The second one of an iteration goes to the
    // memory of z, so that both are there for one update of x.
    std::vector<F> own;
    F* spare = reinterpret_cast<F*>(z);
    if (sizeof(F) > sizeof(D)) {
        own.resize(static_cast<size_t>(m));
        spare = own.data();
    }
    for (int64_t l = 0; l + 1 < npatches; ++l)
        for (int64_t i = n / 4; i < 3 * n / 4; ++i)
            std::fill(spare + (l * n + i) * n + n / 4, spare + (l * n + i) * n + 3 * n / 4,
                      F(0.0));
    auto precondition = [&](const D* source) {
        F* result = vcycle<F, D>(levels, 0, nl, source, arithmetic, symmetric, omega,
                                 smoothing_steps, extra_smoothing, boundary_mask);
        if (nl == 1 || result == levels[0].buf0) std::swap(levels[0].buf0, spare);
        else std::swap(levels[0].buf1, spare);
        return static_cast<const F*>(result);
    };
    // work = b - A x; its norm
    auto true_residual = [&](D* work) {
        const auto add = products(work, work, work, work);
        apply(static_cast<const D*>(x), work, add);
        return std::sqrt(sums([&](int64_t first, int64_t last, CellSums& total) {
            for (int64_t i = first; i < last; ++i) work[i] = b[i] - work[i];
            add(first, last, total);
        }).one);
    };
    std::fill(x, x + m, D(0.0));
    const double square = sums(products(b, b, b, b)).one;
    const double bnorm = std::sqrt(square);
    stats[0] = 0.0;
    stats[1] = 1.0;
    stats[2] = 0.0;
    stats[3] = 0.0;
    if (bnorm == 0.0) {
        stats[1] = 0.0;
        stats[2] = 1.0;
        return;
    }
    each([&](int64_t first, int64_t last) {
        std::copy(b + first, b + last, r + first);
        std::copy(b + first, b + last, p + first);
    });
    double rho = 1.0, alpha = 1.0, om = 1.0;
    double rho_current = square;
    int64_t iterations = 0;
    double last_rel = 1.0;
    bool converged = false;
    bool failed = false;
    bool stalled = false;
    double restarted_at = std::numeric_limits<double>::infinity();
    while (iterations < max_iterations) {
        ++iterations;
        const double rho_new = rho_current;
        if (!std::isfinite(rho_new) || rho_new == 0.0) {
            failed = true;
            break;
        }
        if (iterations > 1) {
            if (om == 0.0 || !std::isfinite(om)) { failed = true; break; }
            double beta = (rho_new / rho) * (alpha / om);
            if (!std::isfinite(beta)) { failed = true; break; }
            const D bd = D(beta);
            const D bdom = D(beta * om);
            each([&](int64_t first, int64_t last) {
                combine_run(p + first, r + first, v + first, bd, bdom, last - first);
            });
        }
        const F* step = precondition(p);
        const double denom = apply(step, v, products(b, v, b, v)).one;
        if (denom == 0.0 || !std::isfinite(denom)) { failed = true; break; }
        alpha = rho_new / denom;
        const D ad = D(alpha);
        each([&](int64_t first, int64_t last) {
            subtract_run(r + first, v + first, ad, last - first);
        });
        const F* second = precondition(r);
        const CellSums both = apply(second, t, products(t, t, t, r));
        const double tt = both.one, ts = both.two;
        om = ts / tt;
        if (tt == 0.0 || !std::isfinite(tt) || !std::isfinite(om)) {
            each([&](int64_t first, int64_t last) {
                for (int64_t i = first; i < last; ++i) x[i] += ad * D(step[i]);
            });
            failed = true;
            break;
        }
        const D od = D(om);
        const CellSums next = sums([&](int64_t first, int64_t last, CellSums& total) {
            finish_run(x + first, r + first, step + first, second + first, t + first,
                       b + first, ad, od, last - first, total);
        });
        rho = rho_new;
        rho_current = next.two;
        if (om == 0.0) { failed = true; break; }
        const double rnorm = std::sqrt(next.one);
        if (rnorm <= rtol * bnorm) {
            const double rel = true_residual(t) / bnorm;
            last_rel = rel;
            if (rel <= rtol) { converged = true; break; }
            // a restart that did not halve the residual: rounding leaves the rest
            if (rel > 0.5 * restarted_at) { stalled = true; break; }
            restarted_at = rel;
            each([&](int64_t first, int64_t last) {
                std::copy(t + first, t + last, r + first);
                std::fill(p + first, p + last, D(0.0));
                std::fill(v + first, v + last, D(0.0));
            });
            rho_current = sums(products(b, t, b, t)).one;
            rho = alpha = om = 1.0;
        }
    }
    if (!converged && !stalled) {
        last_rel = true_residual(t) / bnorm;
    }
    stats[0] = double(iterations);
    stats[1] = last_rel;
    stats[2] = converged ? 1.0 : 0.0;
    stats[3] = failed ? 1.0 : stalled ? 2.0 : 0.0;
}
