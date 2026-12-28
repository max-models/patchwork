// One multigrid V-cycle with multicolour Gauss--Seidel smoothing, from zero.
//
// The CUDA version of the multigrid_vcycle kernel, with the arguments of
// multigrid_vcycle_pyccel.py (see its docstring). The cycle is a sequence of phases
// (the colours of each sweep, the residual, the restriction, the coarse solve, the
// interpolation), each one parallel over its rows and dependent on the one before:
// the kernel runs as a single thread block, its threads striding over the rows of a
// phase and meeting at __syncthreads() between phases. The rows of a colour do not
// couple, so the result is the one of the host versions up to rounding. num_threads
// (the OpenMP threads of the host version) is not used: the block size sets the
// threads. Launch with grid=1. A template over the types of the columns, of the matrices'
// values and of the work vectors, deduced from the arrays; the sums
// over a row have the type of the vectors.

#include "cunumpy/array_view.cuh"

template <typename Index, typename Value, typename Real>
__global__ void multigrid_vcycle(
    long long levels,
    Array1D<long long> offsets,
    Array1D<long long> a_ptr,
    Array1D<long long> a_start,
    Array1D<Index> a_idx,
    Array1D<Value> a_val,
    Array1D<long long> p_ptr,
    Array1D<long long> p_start,
    Array1D<Index> p_idx,
    Array1D<Value> p_val,
    Array1D<long long> r_ptr,
    Array1D<long long> r_start,
    Array1D<Index> r_idx,
    Array1D<Value> r_val,
    Array2D<double> coarse,
    Array1D<long long> color_start,
    Array1D<long long> color_level,
    long long sweeps,
    long long num_threads,
    double scale,
    Array1D<Index> order,
    Array1D<double> b,
    Array1D<double> x,
    Array1D<Real> bs,
    Array1D<Real> xs,
    Array1D<Real> rs
) {
    (void)num_threads;
    const long long first_thread = threadIdx.x;
    const long long step = blockDim.x;
    const long long fine = offsets(1) - offsets(0);
    for (long long i = first_thread; i < fine; i += step) bs(i) = Real(b(order(i)) * scale);
    __syncthreads();
    for (long long level = 0; level < levels - 1; ++level) {
        const long long offset = offsets(level);
        const long long size = offsets(level + 1) - offset;
        const long long start = a_start(level);
        const long long first = color_level(level);
        const long long colors = color_level(level + 1) - first - 1;
        for (long long i = first_thread; i < size; i += step) xs(offset + i) = 0;
        __syncthreads();
        for (long long sweep = 0; sweep < sweeps; ++sweep) {
            for (long long color = 0; color < colors; ++color) {
                const long long low = color_start(first + color);
                const long long high = color_start(first + color + 1);
                for (long long row = low + first_thread; row < high; row += step) {
                    Real total = bs(offset + row);
                    Real diagonal = 0;
                    for (long long k = a_ptr(start + row); k < a_ptr(start + row + 1); ++k) {
                        const long long column = a_idx(k);
                        if (column == row) {
                            diagonal += a_val(k);
                        } else {
                            total -= Real(a_val(k)) * xs(offset + column);
                        }
                    }
                    xs(offset + row) = total / diagonal;
                }
                __syncthreads();
            }
        }
        for (long long i = first_thread; i < size; i += step) {
            Real total = bs(offset + i);
            for (long long k = a_ptr(start + i); k < a_ptr(start + i + 1); ++k) {
                total -= Real(a_val(k)) * xs(offset + a_idx(k));
            }
            rs(offset + i) = total;
        }
        __syncthreads();
        const long long below = offsets(level + 1);
        const long long coarse_rows = offsets(level + 2) - below;
        const long long rstart = r_start(level);
        for (long long i = first_thread; i < coarse_rows; i += step) {
            Real total = 0;
            for (long long k = r_ptr(rstart + i); k < r_ptr(rstart + i + 1); ++k) {
                total += Real(r_val(k)) * rs(offset + r_idx(k));
            }
            bs(below + i) = total;
        }
        __syncthreads();
    }
    {
        const long long last = offsets(levels - 1);
        const long long size = offsets(levels) - last;
        for (long long i = first_thread; i < size; i += step) {
            double total = 0.0;
            for (long long j = 0; j < size; ++j) total += coarse(i, j) * bs(last + j);
            xs(last + i) = Real(total);
        }
        __syncthreads();
    }
    for (long long level = levels - 2; level >= 0; --level) {
        const long long offset = offsets(level);
        const long long size = offsets(level + 1) - offset;
        const long long below = offsets(level + 1);
        const long long pstart = p_start(level);
        for (long long i = first_thread; i < size; i += step) {
            Real total = 0;
            for (long long k = p_ptr(pstart + i); k < p_ptr(pstart + i + 1); ++k) {
                total += Real(p_val(k)) * xs(below + p_idx(k));
            }
            xs(offset + i) += total;
        }
        __syncthreads();
        const long long start = a_start(level);
        const long long first = color_level(level);
        const long long colors = color_level(level + 1) - first - 1;
        for (long long sweep = 0; sweep < sweeps; ++sweep) {
            for (long long back = 0; back < colors; ++back) {
                const long long color = colors - 1 - back;
                const long long low = color_start(first + color);
                const long long high = color_start(first + color + 1);
                for (long long row = low + first_thread; row < high; row += step) {
                    Real total = bs(offset + row);
                    Real diagonal = 0;
                    for (long long k = a_ptr(start + row); k < a_ptr(start + row + 1); ++k) {
                        const long long column = a_idx(k);
                        if (column == row) {
                            diagonal += a_val(k);
                        } else {
                            total -= Real(a_val(k)) * xs(offset + column);
                        }
                    }
                    xs(offset + row) = total / diagonal;
                }
                __syncthreads();
            }
        }
    }
    for (long long i = first_thread; i < fine; i += step) x(order(i)) = xs(i) * (1.0 / scale);
}
