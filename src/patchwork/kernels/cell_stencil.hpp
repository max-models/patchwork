// Shared helpers for the 2D structured cell multigrid kernels.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "patchwork/kernels/threads.hpp"

// Fewest cells worth waking the threads.
constexpr int64_t CELL_MIN_PARALLEL = 16384;

// The rows of a level of central nested patches (n by n cells, all but the last with a
// hole in the middle), shared among threads: contiguous rows for each, of about as many
// cells outside the holes.
struct PatchRows {
    int64_t n, npatches, lo, hole, cells;
    int threads;

    PatchRows(int64_t n_, int64_t npatches_)
        : n(n_), npatches(npatches_), lo(n_ / 4), hole(3 * n_ / 4 - n_ / 4) {
        const int64_t rows = n * npatches;
        cells = rows > 0 ? before(rows) : 0;
        threads = patchwork_threads::team(cells, CELL_MIN_PARALLEL);
    }

    // the cells outside the holes in the rows before `row`, counted through the patches
    int64_t before(int64_t row) const {
        const int64_t l = row / n, i = row % n;
        const int64_t holes = std::min(l, npatches - 1) * hole
            + (l + 1 < npatches ? std::clamp(i - lo, int64_t(0), hole) : 0);
        return row * n - holes * hole;
    }

    int64_t row_of(int64_t cell) const {
        int64_t low = 0, high = n * npatches;
        while (low < high) {
            const int64_t middle = (low + high) / 2;
            if (before(middle) < cell) low = middle + 1;
            else high = middle;
        }
        return low;
    }

    // Call body(l, first, last) for the rows of the cells [first_cell, last_cell).
    template <typename Body>
    void part(int64_t first_cell, int64_t last_cell, Body&& body) const {
        const int64_t stop = row_of(last_cell);
        for (int64_t row = row_of(first_cell); row < stop;) {
            const int64_t l = row / n, end = std::min(stop, (l + 1) * n);
            body(l, row - l * n, end - l * n);
            row = end;
        }
    }

    // Call body(first, last) for the runs of cells outside the hole in the rows [begin, end)
    // of patch l, as long as they come: from one row into the next.
    template <typename Body>
    void runs(int64_t l, int64_t begin, int64_t end, Body&& body) const {
        const int64_t patch = l * n * n;
        int64_t at = begin * n;
        if (l + 1 < npatches) {
            for (int64_t i = std::max(begin, lo); i < std::min(end, lo + hole); ++i) {
                body(patch + at, patch + i * n + lo);
                at = i * n + lo + hole;
            }
        }
        if (at < end * n) body(patch + at, patch + end * n);
    }
};

// Call body(l, first, last) for the rows [first, last) of every patch l of a level.
template <typename Body>
inline void for_each_patch_rows(const PatchRows& rows, Body&& body) {
    if (rows.threads == 1) {
        for (int64_t l = 0; l < rows.npatches; ++l) body(l, int64_t(0), rows.n);
        return;
    }
    patchwork_threads::split(rows.cells, rows.threads, [&](int64_t first, int64_t last) {
        rows.part(first, last, body);
    });
}

template <typename Body>
inline void for_each_patch_rows(int64_t n, int64_t npatches, Body&& body) {
    for_each_patch_rows(PatchRows(n, npatches), body);
}

struct alignas(64) CellSums {
    double one = 0.0, two = 0.0;
};

// The sums of body(l, first, last, sums) over the rows of a level. The threads' shares are added in
// their order, so a thread count always gives the same bits.
template <typename Body>
inline CellSums sum_patch_rows(const PatchRows& rows, Body&& body) {
    CellSums total;
    if (rows.threads == 1) {
        for (int64_t l = 0; l < rows.npatches; ++l) body(l, int64_t(0), rows.n, total);
        return total;
    }
    const int64_t count = rows.threads;
    std::vector<CellSums> shares(static_cast<size_t>(count));
    patchwork_threads::split(count, rows.threads, [&](int64_t begin, int64_t end) {
        for (int64_t share = begin; share < end; ++share) {
            CellSums sums;
            rows.part(rows.cells * share / count, rows.cells * (share + 1) / count,
                      [&](int64_t l, int64_t first, int64_t last) {
                          body(l, first, last, sums);
                      });
            shares[share] = sums;
        }
    });
    for (const CellSums& share : shares) {
        total.one += share.one;
        total.two += share.two;
    }
    return total;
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
//
// The x faces come before the y faces. Among the faces of one direction no two with
// another coarse cell have the same fine or coarse cell, so several threads may take them
// if body writes to no other cells (not to below and above).
template <typename T, typename Body>
inline void for_each_cf_face_compact(
    int64_t n, int64_t npatches, const T* cf, int64_t arithmetic,
    Body&& body, int threads = 1) {
    if (npatches < 2) return;
    const int64_t nc = n * n;
    const int64_t lo = n / 4;
    const int64_t hi = 3 * n / 4;
    auto faces = [&](bool along_y, int64_t first, int64_t last) {
        for (int64_t l = 0; l + 1 < npatches; ++l) {
            const int64_t off_f = (l + 1) * nc;
            const int64_t off_c = l * nc;
            for (int64_t t = 2 * first; t < std::min(2 * last, n); ++t) {
                const int64_t at = lo + t / 2;
                const int64_t lower = ((t & 1) == 0) ? 1 : 0;
                const T* values = cf + 8 * (l * n + t);
                auto emit = [&](int side, int64_t fid, int64_t iid, int64_t cid,
                                int64_t step) {
                    const T S = cell_mean(values[2 * side], values[2 * side + 1], arithmetic);
                    body(off_f + fid, off_f + iid, off_c + cid, off_c + cid - step,
                         off_c + cid + step, S, lower);
                };
                if (along_y) {
                    emit(2, t * n, t * n + 1, at * n + lo - 1, n);
                    emit(3, t * n + n - 1, t * n + n - 2, at * n + hi, n);
                } else {
                    emit(0, t, n + t, (lo - 1) * n + at, 1);
                    emit(1, (n - 1) * n + t, (n - 2) * n + t, hi * n + at, 1);
                }
            }
        }
    };
    for (const bool along_y : {false, true})
        patchwork_threads::split((n + 1) / 2, threads, [&](int64_t first, int64_t last) {
            faces(along_y, first, last);
        });
}
