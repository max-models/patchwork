// The C++ version (CPU) of the embed_solution kernel.
//
// Writes the solved nodes into the plain grid, the fixed values elsewhere.

#include <cstdint>

template <typename S>
void embed_solution(
    S* out, const int64_t* out_shape,
    double* solution, const int64_t* solution_shape,
    double* values, const int64_t* /*values_shape*/,
    int64_t start) {
    const int64_t size = out_shape[0], stop = start + solution_shape[0];
    #pragma omp parallel
    {
    #pragma omp for simd schedule(static) nowait
        for (int64_t i = 0; i < start; ++i) out[i] = (S)values[i];
    #pragma omp for simd schedule(static) nowait
        for (int64_t i = start; i < stop; ++i) out[i] = (S)solution[i - start];
    #pragma omp for simd schedule(static) nowait
        for (int64_t i = stop; i < size; ++i) out[i] = (S)values[i];
    }
}
