// The OpenMP threads of a kernel call: all of them, or one when there is too little work.

#ifndef PATCHWORK_KERNELS_THREADS_HPP
#define PATCHWORK_KERNELS_THREADS_HPP

#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace patchwork_threads {

using i64 = std::int64_t;

// Whether this process was forked after the kernel was loaded. The threads of libgomp do
// not survive a fork, and a parallel region in the child would wait for them forever.
#if defined(__unix__) || defined(__APPLE__)
static const pid_t loaded_by = getpid();
inline bool forked() { return getpid() != loaded_by; }
#else
inline bool forked() { return false; }
#endif

// The threads for `work` elements: one below `least` and in a forked child, else
// OMP_NUM_THREADS. There is no size in between, because libgomp ends the threads that a smaller team leaves out and the
// next larger one has to start them again.
inline int team(i64 work, i64 least) {
#ifdef _OPENMP
    return work < least || forked() ? 1 : omp_get_max_threads();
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
