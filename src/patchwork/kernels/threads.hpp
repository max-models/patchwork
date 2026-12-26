// The OpenMP threads of a kernel call: all of them, or one when there is too little work.

#ifndef PATCHWORK_KERNELS_THREADS_HPP
#define PATCHWORK_KERNELS_THREADS_HPP

#include <cstdint>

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
#endif
}

}  // namespace patchwork_threads

#endif  // PATCHWORK_KERNELS_THREADS_HPP
