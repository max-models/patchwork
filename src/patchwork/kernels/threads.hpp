// The OpenMP threads of a kernel call: all of them, or one when there is too little work.

#ifndef PATCHWORK_KERNELS_THREADS_HPP
#define PATCHWORK_KERNELS_THREADS_HPP

#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace patchwork_threads {

using i64 = std::int64_t;

// The threads for `work` elements: one below `least`, else OMP_NUM_THREADS. There is no size
// in between: libgomp ends the threads that a smaller team leaves out, and the next larger
// one has to start them again. In a process forked from Python cunumpy sets one thread.
inline int team(i64 work, i64 least) {
#ifdef _OPENMP
    return work < least ? 1 : omp_get_max_threads();
#else
    (void)work;
    (void)least;
    return 1;
#endif
}

// Calls body(first, last) with the whole range on one thread, else with an equal
// contiguous part of [0, count) on each thread. Returns when every thread is done.
template <typename Body>
inline void split(i64 count, int threads, Body&& body) {
    if (threads <= 1 || count <= 1) {
        if (count > 0) body(i64(0), count);
        return;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
    {
        const i64 size = omp_get_num_threads(), me = omp_get_thread_num();
        const i64 first = count * me / size, last = count * (me + 1) / size;
        if (first < last) body(first, last);
    }
#else
    body(i64(0), count);  // built without OpenMP (Apple clang): one thread, all the work
#endif
}

// The sum of body(row) over the rows, added per thread and then in thread order: the bits
// repeat at one thread count, between counts the rounding differs.
template <typename Body>
double sum_rows(i64 rows, int threads, Body&& body) {
    const auto part = [&](i64 first, i64 last) {
        double total = 0.0;
        #pragma omp simd reduction(+ : total)
        for (i64 row = first; row < last; ++row) total += body(row);
        return total;
    };
    if (threads <= 1) return part(0, rows);
    std::vector<double> totals(threads, 0.0);
    split(threads, threads, [&](i64 begin, i64 end) {
        for (i64 share = begin; share < end; ++share)
            totals[share] = part(rows * share / threads, rows * (share + 1) / threads);
    });
    double total = 0.0;
    for (const double one : totals) total += one;
    return total;
}

}  // namespace patchwork_threads

#endif  // PATCHWORK_KERNELS_THREADS_HPP
