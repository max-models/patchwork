// Pack data[indices] into buffer or scatter buffer into data[indices].
//
// Mode 0/1 take one index per element. Modes 2/3 take precomputed
// (start, length) runs of consecutive indices: mode 2 packs the data run into
// the buffer at the running position, mode 3 scatters the buffer at the
// running position into the data run starting at ``start``.
#include <cstdint>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

using i64 = int64_t;

inline void copy_run(double* __restrict dst, const double* __restrict src,
                     i64 length) {
    i64 i = 0;
#if defined(__AVX2__)
    if (length == 8) {
        _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
        _mm256_storeu_pd(dst + 4, _mm256_loadu_pd(src + 4));
        return;
    }
    if (length == 16) {
        _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
        _mm256_storeu_pd(dst + 4, _mm256_loadu_pd(src + 4));
        _mm256_storeu_pd(dst + 8, _mm256_loadu_pd(src + 8));
        _mm256_storeu_pd(dst + 12, _mm256_loadu_pd(src + 12));
        return;
    }
    for (; i + 8 <= length; i += 8) {
        _mm256_storeu_pd(dst + i, _mm256_loadu_pd(src + i));
        _mm256_storeu_pd(dst + i + 4, _mm256_loadu_pd(src + i + 4));
    }
    for (; i + 4 <= length; i += 4)
        _mm256_storeu_pd(dst + i, _mm256_loadu_pd(src + i));
#endif
    for (; i < length; ++i) dst[i] = src[i];
}

}  // namespace

extern "C" void fast_index_transfer(
    int64_t mode, double* data, const int64_t* data_shape, int32_t* indices,
    const int64_t* indices_shape, double* buffer, const int64_t* buffer_shape) {
    (void)data_shape;
    (void)buffer_shape;
    const i64 count = indices_shape[0];
    if (mode == 2) {
        const i64 runs = count / 2;
        constexpr i64 ahead = 8;
        i64 dest = 0;
        for (i64 r = 0; r < runs; ++r) {
            if (r + ahead < runs) {
                const i64 at = 2 * (r + ahead);
                const i64 next = indices[at];
                __builtin_prefetch(data + next, 0, 1);
                if (indices[at + 1] > 1)
                    __builtin_prefetch(data + next + indices[at + 1] - 1, 0, 1);
            }
            const i64 src = indices[2 * r];
            const i64 length = indices[2 * r + 1];
            copy_run(buffer + dest, data + src, length);
            dest += length;
        }
        return;
    }
    if (mode == 3) {
        const i64 runs = count / 2;
        constexpr i64 ahead = 8;
        i64 src = 0;
        for (i64 r = 0; r < runs; ++r) {
            if (r + ahead < runs) {
                const i64 at = 2 * (r + ahead);
                const i64 next = indices[at];
                __builtin_prefetch(data + next, 1, 1);
                if (indices[at + 1] > 1)
                    __builtin_prefetch(data + next + indices[at + 1] - 1, 1, 1);
            }
            const i64 dst = indices[2 * r];
            const i64 length = indices[2 * r + 1];
            copy_run(data + dst, buffer + src, length);
            src += length;
        }
        return;
    }
    i64 k = 0;
    if (mode == 0) {
        for (; k + 8 <= count; k += 8) {
            buffer[k] = data[indices[k]];
            buffer[k + 1] = data[indices[k + 1]];
            buffer[k + 2] = data[indices[k + 2]];
            buffer[k + 3] = data[indices[k + 3]];
            buffer[k + 4] = data[indices[k + 4]];
            buffer[k + 5] = data[indices[k + 5]];
            buffer[k + 6] = data[indices[k + 6]];
            buffer[k + 7] = data[indices[k + 7]];
        }
        for (; k + 4 <= count; k += 4) {
            buffer[k] = data[indices[k]];
            buffer[k + 1] = data[indices[k + 1]];
            buffer[k + 2] = data[indices[k + 2]];
            buffer[k + 3] = data[indices[k + 3]];
        }
        for (; k < count; ++k) buffer[k] = data[indices[k]];
    } else {
        while (k < count) {
            i64 j = k + 1;
            while (j < count && indices[j] == indices[j - 1] + 1) ++j;
            const i64 length = j - k;
            if (length >= 4) {
                copy_run(data + indices[k], buffer + k, length);
            } else {
                for (; k < j; ++k) data[indices[k]] = buffer[k];
            }
            k = j;
        }
    }
}
