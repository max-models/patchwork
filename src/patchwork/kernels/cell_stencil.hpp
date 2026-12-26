// Shared helpers for the 2D structured cell multigrid kernels.
#pragma once
#include <algorithm>
#include <cstdint>

#include "patchwork/kernels/threads.hpp"

// Fewest cells worth waking the threads.
constexpr int64_t CELL_MIN_PARALLEL = 16384;

// Call body(l, first, last) for the rows [first, last) of every patch l of a level of
// central nested patches (n by n cells, all but the last with a hole in the middle). On
// several threads each takes contiguous rows, of about as many cells outside the holes.
template <typename Body>
inline void for_each_patch_rows(int64_t n, int64_t npatches, Body&& body) {
    const int64_t lo = n / 4;
    const int64_t hole = 3 * n / 4 - lo;
    // the cells outside the holes in the rows before `row`, counted through the patches
    const auto before = [&](int64_t row) {
        const int64_t l = row / n, i = row % n;
        const int64_t holes = std::min(l, npatches - 1) * hole
            + (l + 1 < npatches ? std::clamp(i - lo, int64_t(0), hole) : 0);
        return row * n - holes * hole;
    };
    const int64_t rows = n * npatches;
    const int64_t cells = rows > 0 ? before(rows) : 0;
    const int threads = patchwork_threads::team(cells, CELL_MIN_PARALLEL);
    if (threads == 1) {
        for (int64_t l = 0; l < npatches; ++l) body(l, int64_t(0), n);
        return;
    }
    const auto row_of = [&](int64_t cell) {
        int64_t low = 0, high = rows;
        while (low < high) {
            const int64_t middle = (low + high) / 2;
            if (before(middle) < cell) low = middle + 1;
            else high = middle;
        }
        return low;
    };
    patchwork_threads::split(cells, threads, [&](int64_t first, int64_t last) {
        const int64_t stop = row_of(last);
        for (int64_t row = row_of(first); row < stop;) {
            const int64_t l = row / n, end = std::min(stop, (l + 1) * n);
            body(l, row - l * n, end - l * n);
            row = end;
        }
    });
}

template <typename T>
inline T cell_mean(T a, T b, int64_t arithmetic) {
    if (arithmetic != 0) return T(0.5) * (a + b);
    T total = a + b;
    if (!(total > T(0.0))) return T(0.0);
    return T(2.0) * a * b / total;
}

// Call body(fine, inner, coarse, below, above, S, lower) for every coarse-fine
// face of a level with npatches central nested patches on an n by n grid.
// Cell layout is C order: id = i * n + j (x outer, y inner).
template <typename T, typename Body>
inline void for_each_cf_face(
    int64_t n, int64_t npatches, const T* coeff, int64_t arithmetic,
    Body&& body) {
    if (npatches < 2) return;
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    for (int64_t l = 0; l + 1 < npatches; ++l) {
        const int64_t off_f = (l + 1) * nc;
        const int64_t off_c = l * nc;
        for (int64_t t = 0; t < n; ++t) {
            const int64_t m = t / 2;
            const int64_t cj = lo + m;
            const int64_t ci = lo + m;
            const int lower = ((t & 1) == 0) ? 1 : 0;
            auto emit = [&](int64_t fid, int64_t iid, int64_t cid,
                            int64_t bid, int64_t aid) {
                T S = cell_mean(coeff[off_f + fid], coeff[off_c + cid],
                                arithmetic);
                body(off_f + fid, off_f + iid, off_c + cid, off_c + bid,
                     off_c + aid, S, lower);
            };
            // left x face: fine (0,t), inner (1,t), coarse (lo-1,cj)
            emit(0 * n + t, 1 * n + t, (lo - 1) * n + cj,
                 (lo - 1) * n + (cj - 1), (lo - 1) * n + (cj + 1));
            // right x face: fine (n-1,t), inner (n-2,t), coarse (hi,cj)
            emit((n - 1) * n + t, (n - 2) * n + t, hi * n + cj,
                 hi * n + (cj - 1), hi * n + (cj + 1));
            // bottom y face: fine (t,0), inner (t,1), coarse (ci,lo-1)
            emit(t * n + 0, t * n + 1, ci * n + (lo - 1),
                 (ci - 1) * n + (lo - 1), (ci + 1) * n + (lo - 1));
            // top y face: fine (t,n-1), inner (t,n-2), coarse (ci,hi)
            emit(t * n + (n - 1), t * n + (n - 2), ci * n + hi,
                 (ci - 1) * n + hi, (ci + 1) * n + hi);
        }
    }
}

// Call body for every coarse-fine face using a compact coefficient list: for
// each patch pair and t, four faces (left x, right x, bottom y, top y), each
// with a pair (fine coefficient, coarse coefficient).  This is the layout
// precomputed by the solver so applying a level does not revisit the dense
// coefficient fields.
template <typename T, typename Body>
inline void for_each_cf_face_compact(
    int64_t n, int64_t npatches, const T* cf, int64_t arithmetic,
    Body&& body) {
    if (npatches < 2) return;
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    int64_t pos = 0;
    for (int64_t l = 0; l + 1 < npatches; ++l) {
        const int64_t off_f = (l + 1) * nc;
        const int64_t off_c = l * nc;
        for (int64_t t = 0; t < n; ++t) {
            const int64_t m = t / 2;
            const int64_t cj = lo + m;
            const int64_t ci = lo + m;
            const int64_t lower = ((t & 1) == 0) ? 1 : 0;
            auto emit = [&](int64_t fid, int64_t iid, int64_t cid,
                            int64_t bid, int64_t aid) {
                const T S = cell_mean(cf[2 * pos], cf[2 * pos + 1], arithmetic);
                ++pos;
                body(off_f + fid, off_f + iid, off_c + cid, off_c + bid,
                     off_c + aid, S, lower);
            };
            emit(0 * n + t, 1 * n + t, (lo - 1) * n + cj,
                 (lo - 1) * n + (cj - 1), (lo - 1) * n + (cj + 1));
            emit((n - 1) * n + t, (n - 2) * n + t, hi * n + cj,
                 hi * n + (cj - 1), hi * n + (cj + 1));
            emit(t * n + 0, t * n + 1, ci * n + (lo - 1),
                 (ci - 1) * n + (lo - 1), (ci + 1) * n + (lo - 1));
            emit(t * n + (n - 1), t * n + (n - 2), ci * n + hi,
                 (ci - 1) * n + hi, (ci + 1) * n + hi);
        }
    }
}
