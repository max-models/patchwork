// The device version of the matrix-free nodal multigrid's levels (stencil_levels.hpp): the
// operator, its smoother and the transfers on flat arrays of the patches' nodes.
//
// The CUDA versions of stencil_apply, stencil_cg and stencil_cycle run as one thread block:
// each phase is parallel over its rows and the threads meet at __syncthreads() between the
// phases that depend on each other. The lists are the ones of stencil_nodes and
// patchwork/kernels/_stencil_numpy.py describes the arrays; the arithmetic is that of
// stencil_levels.hpp, so the results agree with the host versions to rounding.

#ifndef PATCHWORK_KERNELS_STENCIL_LEVELS_CUH
#define PATCHWORK_KERNELS_STENCIL_LEVELS_CUH

#include "cunumpy/array_view.cuh"
#include "cunumpy/atomic.cuh"

namespace patchwork_stencil_dev {

using i64 = long long;

struct Mesh {
    Array2D<i64> levels;
    Array2D<i64> patches;
    Array2D<double> coefs;
    Array2D<i64> systems;
    Array2D<int> segments;
    Array1D<int> nodes;
    Array1D<int> counts;
    Array1D<int> link_nodes;
    Array1D<int> link_starts;
    Array1D<int> link_sources;
    Array1D<int> zeros;
    Array2D<i64> transfers;
    Array1D<double> inverse;
    Array1D<double> reaction;
};

// One operator of the multigrid, as in stencil_levels.hpp.
struct System {
    const Mesh* mesh;
    i64 lo, hi, first_patch, last_patch, first, begin, places, size;
    bool three;
    double share;
};

struct Patch {
    i64 lower[3], cells[3], nodes[3], stride[3], offset;
};

__device__ __forceinline__ System system_of(const Mesh& m, i64 number) {
    System s;
    s.mesh = &m;
    s.lo = m.systems(number, 0);
    s.hi = m.systems(number, 1);
    s.begin = m.systems(number, 2);
    s.places = m.systems(number, 3);
    s.size = m.systems(number, 4);
    s.first_patch = m.levels(s.lo, 0);
    s.last_patch = m.levels(s.hi, 1);
    s.first = m.patches(s.first_patch, 6);
    s.three = m.coefs(s.lo, 0) != 0.0;
    s.share = s.three ? 0.25 : 0.5;
    return s;
}

__device__ __forceinline__ Patch patch_of(const Mesh& m, i64 p) {
    Patch patch;
    for (int a = 0; a < 3; ++a) {
        patch.lower[a] = m.patches(p, a);
        patch.cells[a] = m.patches(p, 3 + a);
        patch.nodes[a] = patch.cells[a] + 1;
    }
    patch.stride[2] = 1;
    patch.stride[1] = patch.nodes[2];
    patch.stride[0] = patch.nodes[1] * patch.nodes[2];
    patch.offset = m.patches(p, 6);
    return patch;
}

__device__ __forceinline__ void segment_range(const Mesh& m, const System& s, i64 level,
                                              i64 p, i64& begin, i64& end) {
    const int col = level == s.hi ? 7 : 9;
    begin = m.patches(p, col);
    end = m.patches(p, col + 1);
}

__device__ __forceinline__ void node_range(const Mesh& m, const System& s, i64 level,
                                           i64 p, i64& begin, i64& end) {
    const int col = level == s.hi ? 11 : 13;
    begin = m.patches(p, col);
    end = m.patches(p, col + 1);
}

__device__ __forceinline__ double reaction_of(const System& s, i64 local) {
    const Mesh& m = *s.mesh;
    return m.reaction.shape[0] > 0 ? m.reaction(s.begin + local) : 0.0;
}

// Sum over the block, the same value for every thread; `shared` holds blockDim.x doubles.
__device__ __forceinline__ double block_sum(double value, unsigned tid,
                                            unsigned nthreads, double* shared) {
    shared[tid] = value;
    __syncthreads();
    for (unsigned s = 1; s < nthreads; s <<= 1) {
        if (tid % (2 * s) == 0 && tid + s < nthreads) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    const double total = shared[0];
    __syncthreads();
    return total;
}

// Set the linked nodes of `x` from their sources, the coarsest level first.
template <typename T>
__device__ __forceinline__ void fill_system(const System& s, Array1D<T> x, i64 base,
                                            unsigned tid, unsigned nthreads) {
    const Mesh& m = *s.mesh;
    for (i64 level = s.lo; level <= s.hi; ++level) {
        const i64 low = m.levels(level, 2), high = m.levels(level, 3);
        for (i64 k = low + tid; k < high; k += nthreads) {
            const int begin = m.link_starts(k), end = m.link_starts(k + 1);
            const i64 node = (i64)m.link_nodes(k) - s.first;
            T total = T(0);
            if (end > begin) {
                total = x(base + (i64)m.link_sources(begin) - s.first);
                for (int j = begin + 1; j < end; ++j)
                    total = total + x(base + (i64)m.link_sources(j) - s.first);
            }
            x(base + node) = end - begin == 1 ? total : total / T(end - begin);
        }
        __syncthreads();
    }
}

// Add the linked nodes of `x` to their sources and clear `x` there, the transpose of fill.
template <typename T>
__device__ __forceinline__ void reduce_system(const System& s, Array1D<T> x, i64 base,
                                              unsigned tid, unsigned nthreads) {
    const Mesh& m = *s.mesh;
    for (i64 level = s.hi; level >= s.lo; --level) {
        const i64 low = m.levels(level, 2), high = m.levels(level, 3);
        for (i64 k = low + tid; k < high; k += nthreads) {
            const int begin = m.link_starts(k), end = m.link_starts(k + 1);
            const i64 node = (i64)m.link_nodes(k) - s.first;
            const T share = x(base + node) / T(end - begin);
            x(base + node) = T(0);
            for (int j = begin; j < end; ++j)
                cunumpy_atomic_add(&x(base + (i64)m.link_sources(j) - s.first), share);
        }
        __syncthreads();
    }
    for (i64 level = s.lo; level <= s.hi; ++level) {
        const i64 low = m.levels(level, 4), high = m.levels(level, 5);
        for (i64 k = low + tid; k < high; k += nthreads)
            x(base + (i64)m.zeros(k) - s.first) = T(0);
        __syncthreads();
    }
}

// The operator at a regular node: the stencil on its patch.
template <typename T>
__device__ __forceinline__ T image_at(const System& s, i64 level, const Patch& patch,
                                      i64 i, Array1D<T> x, i64 xbase) {
    const Mesh& m = *s.mesh;
    const i64 local = i - s.first;
    const double c0 = m.coefs(level, 0), c1 = m.coefs(level, 1), c2 = m.coefs(level, 2);
    const T centre = T(2.0 * (c0 + c1 + c2));
    const T diagonal = centre + T(reaction_of(s, local));
    const T my = x(xbase + local);
    T total = diagonal * my - T(c2) * (x(xbase + local - 1) + x(xbase + local + 1)) -
              T(c1) * (x(xbase + local - patch.stride[1]) +
                       x(xbase + local + patch.stride[1]));
    if (s.three)
        total = total - T(c0) * (x(xbase + local - patch.stride[0]) +
                                 x(xbase + local + patch.stride[0]));
    return total;
}

template <typename T>
__device__ __forceinline__ T inverse_regular(const System& s, i64 level, i64 local) {
    const Mesh& m = *s.mesh;
    const T centre =
        T(2.0 * (m.coefs(level, 0) + m.coefs(level, 1) + m.coefs(level, 2)));
    return T(1) / (centre + T(reaction_of(s, local)));
}

// out = the operator on x at the regular nodes; `partial` also gets x . out there.
template <typename T, bool DOT>
__device__ __forceinline__ void runs_image(const System& s, Array1D<T> x, i64 xbase,
                                           Array1D<T> out, i64 obase, unsigned tid,
                                           unsigned nthreads, double& partial) {
    const Mesh& m = *s.mesh;
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            const Patch patch = patch_of(m, p);
            i64 low, high;
            segment_range(m, s, level, p, low, high);
            for (i64 r = low + tid; r < high; r += nthreads) {
                const i64 first = m.segments(r, 0), number = m.segments(r, 1);
                for (i64 j = 0; j < number; ++j) {
                    const i64 i = first + j;
                    const T value = image_at(s, level, patch, i, x, xbase);
                    out(obase + i - s.first) = value;
                    if (DOT) partial += double(value) * double(x(xbase + i - s.first));
                }
            }
        }
    }
}

// rest = b - the operator on x at the regular nodes.
template <typename T>
__device__ __forceinline__ void runs_residual(const System& s, Array1D<T> x, i64 xbase,
                                              Array1D<T> b, i64 bbase, Array1D<T> rest,
                                              i64 rest_base, unsigned tid,
                                              unsigned nthreads) {
    const Mesh& m = *s.mesh;
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            const Patch patch = patch_of(m, p);
            i64 low, high;
            segment_range(m, s, level, p, low, high);
            for (i64 r = low + tid; r < high; r += nthreads) {
                const i64 first = m.segments(r, 0), number = m.segments(r, 1);
                for (i64 j = 0; j < number; ++j) {
                    const i64 i = first + j;
                    const i64 local = i - s.first;
                    rest(rest_base + local) =
                        b(bbase + local) - image_at(s, level, patch, i, x, xbase);
                }
            }
        }
    }
}

// out = sign * the share of the leaf cells around every irregular node, before reduce.
template <typename T>
__device__ __forceinline__ void irregular_system(const System& s, bool has_x, Array1D<T> x,
                                                 i64 xbase, Array1D<T> out, i64 obase,
                                                 double sign, unsigned tid,
                                                 unsigned nthreads) {
    const Mesh& m = *s.mesh;
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            const Patch patch = patch_of(m, p);
            i64 low, high;
            node_range(m, s, level, p, low, high);
            for (i64 k = low + tid; k < high; k += nthreads) {
                const i64 i = m.nodes(k);
                const i64 local = i - s.first;
                const i64 counts = (i64)m.counts(k);
                T sum = T(0);
                for (int a = 0; a < 3; ++a) {
                    const T part = T(s.share * m.coefs(level, a));
                    const i64 below = (counts >> (8 * a)) & 15;
                    const i64 above = (counts >> (8 * a + 4)) & 15;
                    if (!has_x) {
                        sum = sum + part * T(below + above);
                        continue;
                    }
                    const i64 step = patch.stride[a];
                    if (below)
                        sum = sum + part * T(below) *
                                      (x(xbase + local) - x(xbase + local - step));
                    if (above)
                        sum = sum + part * T(above) *
                                      (x(xbase + local) - x(xbase + local + step));
                }
                if (m.reaction.shape[0] > 0) {
                    const double weight = reaction_of(s, local);
                    sum = sum + T(weight) * (has_x ? x(xbase + local) : T(1));
                }
                out(obase + local) = T(sign) * sum;
            }
        }
    }
    __syncthreads();
}

// rest[i] += b[i] at the irregular nodes.
template <typename T>
__device__ __forceinline__ void add_b_at_nodes(const System& s, Array1D<T> rest,
                                               i64 rest_base, Array1D<T> b, i64 b_base,
                                               unsigned tid, unsigned nthreads) {
    const Mesh& m = *s.mesh;
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            i64 low, high;
            node_range(m, s, level, p, low, high);
            for (i64 k = low + tid; k < high; k += nthreads) {
                const i64 local = (i64)m.nodes(k) - s.first;
                rest(rest_base + local) = rest(rest_base + local) + b(b_base + local);
            }
        }
    }
    __syncthreads();
}

// Copy (or add) the live nodes of the levels below the finest one between two systems.
template <typename T, bool ADD>
__device__ __forceinline__ void shared_live(const System& live, const System& source,
                                            const System& target, Array1D<T> src,
                                            i64 src_base, Array1D<T> dst, i64 dst_base,
                                            unsigned tid, unsigned nthreads) {
    const Mesh& m = *live.mesh;
    for (i64 level = live.lo; level < live.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            i64 low, high;
            segment_range(m, live, level, p, low, high);
            for (i64 r = low + tid; r < high; r += nthreads) {
                const i64 first = m.segments(r, 0), number = m.segments(r, 1);
                for (i64 j = 0; j < number; ++j) {
                    const i64 i = first + j;
                    const T value = src(src_base + i - source.first);
                    const i64 at = dst_base + i - target.first;
                    dst(at) = ADD ? dst(at) + value : value;
                }
            }
            node_range(m, live, level, p, low, high);
            for (i64 k = low + tid; k < high; k += nthreads) {
                const i64 i = m.nodes(k);
                const T value = src(src_base + i - source.first);
                const i64 at = dst_base + i - target.first;
                dst(at) = ADD ? dst(at) + value : value;
            }
        }
    }
    __syncthreads();
}

// The one or two coarse nodes around a fine coordinate along an axis, with their weight.
__device__ __forceinline__ int around_axis(i64 g, bool real, i64 node[2],
                                           double weight[2]) {
    if (!real) {
        node[0] = g;
        weight[0] = 1.0;
        return 1;
    }
    if ((g & 1) == 0) {
        node[0] = g / 2;
        weight[0] = 1.0;
        return 1;
    }
    node[0] = (g - 1) / 2;
    node[1] = (g + 1) / 2;
    weight[0] = weight[1] = 0.5;
    return 2;
}

// Add the interpolation of `coarse` to `x` on the finest patches, transfer by transfer.
template <typename T>
__device__ __forceinline__ void prolong_add(const System& fine, const System& coarse,
                                            Array1D<T> xs, i64 coarse_base, i64 fine_base,
                                            unsigned tid, unsigned nthreads) {
    const Mesh& m = *fine.mesh;
    for (i64 k = m.levels(fine.hi, 6); k < m.levels(fine.hi, 7); ++k) {
        const i64 p = m.transfers(k, 0), q = m.transfers(k, 1);
        const Patch pf = patch_of(m, p), pc = patch_of(m, q);
        i64 low[3], high[3], span[3];
        bool real[3];
        i64 total = 1;
        for (int a = 0; a < 3; ++a) {
            low[a] = m.transfers(k, 2 + a);
            high[a] = m.transfers(k, 5 + a);
            span[a] = high[a] - low[a];
            real[a] = a > 0 || fine.three;
            if (span[a] < 0) total = 0;
            else total *= span[a];
        }
        for (i64 idx = tid; idx < total; idx += nthreads) {
            i64 rest = idx;
            i64 i[3];
            i[2] = low[2] + rest % span[2];
            rest /= span[2];
            i[1] = low[1] + rest % span[1];
            i[0] = low[0] + rest / span[1];
            const i64 fine_local = pf.offset +
                                   (i[0] - pf.lower[0]) * pf.stride[0] +
                                   (i[1] - pf.lower[1]) * pf.stride[1] +
                                   (i[2] - pf.lower[2]) - fine.first;
            i64 nodes[3][2];
            double weights[3][2];
            int number[3];
            for (int a = 0; a < 3; ++a)
                number[a] = around_axis(i[a], real[a], nodes[a], weights[a]);
            T value = T(0);
            for (int a = 0; a < number[0]; ++a)
                for (int b = 0; b < number[1]; ++b)
                    for (int c = 0; c < number[2]; ++c) {
                        const i64 coarse_local =
                            pc.offset + (nodes[0][a] - pc.lower[0]) * pc.stride[0] +
                            (nodes[1][b] - pc.lower[1]) * pc.stride[1] +
                            (nodes[2][c] - pc.lower[2]) - coarse.first;
                        value = value + T(weights[0][a] * weights[1][b] * weights[2][c]) *
                                            xs(coarse_base + coarse_local);
                    }
            const i64 at = fine_base + fine_local;
            xs(at) = xs(at) + value;
        }
        __syncthreads();
    }
}

// Add the transposed interpolation of `rest` to `target`, transfer by transfer.
template <typename T>
__device__ __forceinline__ void restrict_add(const System& fine, const System& coarse,
                                             Array1D<T> rest, i64 rest_base,
                                             Array1D<T> target, i64 target_base,
                                             unsigned tid, unsigned nthreads) {
    const Mesh& m = *fine.mesh;
    for (i64 k = m.levels(fine.hi, 6); k < m.levels(fine.hi, 7); ++k) {
        const i64 p = m.transfers(k, 0), q = m.transfers(k, 1);
        const Patch pf = patch_of(m, p), pc = patch_of(m, q);
        i64 low[3], high[3], span[3];
        bool real[3];
        i64 total = 1;
        for (int a = 0; a < 3; ++a) {
            low[a] = m.transfers(k, 2 + a);
            high[a] = m.transfers(k, 5 + a);
            span[a] = high[a] - low[a];
            real[a] = a > 0 || fine.three;
            if (span[a] < 0) total = 0;
            else total *= span[a];
        }
        for (i64 idx = tid; idx < total; idx += nthreads) {
            i64 rest_idx = idx;
            i64 i[3];
            i[2] = low[2] + rest_idx % span[2];
            rest_idx /= span[2];
            i[1] = low[1] + rest_idx % span[1];
            i[0] = low[0] + rest_idx / span[1];
            const i64 fine_local = pf.offset +
                                   (i[0] - pf.lower[0]) * pf.stride[0] +
                                   (i[1] - pf.lower[1]) * pf.stride[1] +
                                   (i[2] - pf.lower[2]) - fine.first;
            const T value = rest(rest_base + fine_local);
            if (value == T(0)) continue;
            i64 nodes[3][2];
            double weights[3][2];
            int number[3];
            for (int a = 0; a < 3; ++a)
                number[a] = around_axis(i[a], real[a], nodes[a], weights[a]);
            for (int a = 0; a < number[0]; ++a)
                for (int b = 0; b < number[1]; ++b)
                    for (int c = 0; c < number[2]; ++c) {
                        const i64 coarse_local =
                            pc.offset + (nodes[0][a] - pc.lower[0]) * pc.stride[0] +
                            (nodes[1][b] - pc.lower[1]) * pc.stride[1] +
                            (nodes[2][c] - pc.lower[2]) - coarse.first;
                        const T share =
                            value * T(weights[0][a] * weights[1][b] * weights[2][c]);
                        cunumpy_atomic_add(&target(target_base + coarse_local), share);
                    }
        }
        __syncthreads();
    }
}

// target = the transposed interpolation of `rest` (fine) on `target` (coarse), reduced.
template <typename T>
__device__ __forceinline__ void restrict_rest(const System& fine, const System& coarse,
                                              Array1D<T> rest, i64 rest_base,
                                              Array1D<T> target, i64 target_base,
                                              unsigned tid, unsigned nthreads) {
    for (i64 i = tid; i < coarse.size; i += nthreads) target(target_base + i) = T(0);
    __syncthreads();
    if (coarse.lo == fine.lo)
        shared_live<T, false>(fine, fine, coarse, rest, rest_base, target, target_base,
                              tid, nthreads);
    restrict_add(fine, coarse, rest, rest_base, target, target_base, tid, nthreads);
    reduce_system(coarse, target, target_base, tid, nthreads);
}

// step = keep * step + scale * (b - A x) / D then x += step; `zero` sets x to 0 before.
template <typename T>
__device__ __forceinline__ void relax_system(const System& s, Array1D<T> xs, i64 xbase,
                                             Array1D<T> bs, i64 bbase, Array1D<T> step,
                                             Array1D<T> rest, T keep, T scale, bool zero,
                                             unsigned tid, unsigned nthreads) {
    const Mesh& m = *s.mesh;
    if (zero) {
        // regular nodes
        for (i64 level = s.lo; level <= s.hi; ++level) {
            for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
                i64 low, high;
                segment_range(m, s, level, p, low, high);
                for (i64 r = low + tid; r < high; r += nthreads) {
                    const i64 first = m.segments(r, 0), number = m.segments(r, 1);
                    for (i64 j = 0; j < number; ++j) {
                        const i64 local = first + j - s.first;
                        const T value = scale * bs(bbase + local) *
                                        inverse_regular<T>(s, level, local);
                        xs(xbase + local) = value;
                        step(local) = value;
                    }
                }
            }
        }
        // irregular nodes, with their place in the system's inverse list
        i64 place = 0;
        for (i64 level = s.lo; level <= s.hi; ++level) {
            for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
                i64 low, high;
                node_range(m, s, level, p, low, high);
                for (i64 k = low + tid; k < high; k += nthreads) {
                    const i64 local = (i64)m.nodes(k) - s.first;
                    const T value = scale * T(m.inverse(s.places + place + (k - low))) *
                                    bs(bbase + local);
                    xs(xbase + local) = value;
                    step(local) = value;
                }
                place += high - low;
            }
        }
        __syncthreads();
        return;
    }
    fill_system(s, xs, xbase, tid, nthreads);
    // regular nodes
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            const Patch patch = patch_of(m, p);
            i64 low, high;
            segment_range(m, s, level, p, low, high);
            for (i64 r = low + tid; r < high; r += nthreads) {
                const i64 first = m.segments(r, 0), number = m.segments(r, 1);
                for (i64 j = 0; j < number; ++j) {
                    const i64 i = first + j;
                    const i64 local = i - s.first;
                    const T image = image_at(s, level, patch, i, xs, xbase);
                    const T residual = bs(bbase + local) - image;
                    const T next = scale * residual * inverse_regular<T>(s, level, local);
                    step(local) =
                        keep == T(0) ? next : keep * step(local) + next;
                }
            }
        }
    }
    irregular_system(s, true, xs, xbase, rest, 0, -1.0, tid, nthreads);
    reduce_system(s, rest, 0, tid, nthreads);
    // irregular nodes
    i64 place = 0;
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            i64 low, high;
            node_range(m, s, level, p, low, high);
            for (i64 k = low + tid; k < high; k += nthreads) {
                const i64 local = (i64)m.nodes(k) - s.first;
                const T old = keep == T(0) ? T(0) : keep * step(local);
                step(local) = old + scale * T(m.inverse(s.places + place + (k - low))) *
                                        (bs(bbase + local) + rest(local));
            }
            place += high - low;
        }
    }
    __syncthreads();
    // x += step on all live nodes
    for (i64 level = s.lo; level <= s.hi; ++level) {
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            i64 low, high;
            segment_range(m, s, level, p, low, high);
            for (i64 r = low + tid; r < high; r += nthreads) {
                const i64 first = m.segments(r, 0), number = m.segments(r, 1);
                for (i64 j = 0; j < number; ++j) {
                    const i64 local = first + j - s.first;
                    xs(xbase + local) = xs(xbase + local) + step(local);
                }
            }
            node_range(m, s, level, p, low, high);
            for (i64 k = low + tid; k < high; k += nthreads) {
                const i64 local = (i64)m.nodes(k) - s.first;
                xs(xbase + local) = xs(xbase + local) + step(local);
            }
        }
    }
    __syncthreads();
}

// Chebyshev smoothing on [lower, upper] with Jacobi preconditioning, `steps` cycles.
template <typename T>
__device__ __forceinline__ void smooth_system(const System& s, Array1D<T> xs, i64 xbase,
                                              Array1D<T> bs, i64 bbase, Array1D<T> step,
                                              Array1D<T> rest, i64 steps, double lower,
                                              double upper, bool zero, unsigned tid,
                                              unsigned nthreads) {
    const double theta = 0.5 * (upper + lower), delta = 0.5 * (upper - lower);
    const double sigma = theta / delta;
    double rho = 1.0 / sigma;
    for (i64 k = 0; k < steps; ++k) {
        if (k == 0) {
            relax_system(s, xs, xbase, bs, bbase, step, rest, T(0), T(1.0 / theta), zero,
                         tid, nthreads);
            continue;
        }
        const double next = 1.0 / (2.0 * sigma - rho);
        relax_system(s, xs, xbase, bs, bbase, step, rest, T(next * rho),
                     T(2.0 * next / delta), false, tid, nthreads);
        rho = next;
    }
}

// One step of conjugate gradients on system 0, as stencil_cg_cpp.cpp, with `shared` for
// the block reductions.
template <typename W>
__device__ __forceinline__ void conjugate_gradient(const Mesh& m, double scale,
                                                   Array1D<W> z, Array1D<double> direction,
                                                   Array1D<double> image,
                                                   Array1D<double> x,
                                                   Array1D<double> residual,
                                                   Array1D<double> sums, unsigned tid,
                                                   unsigned nthreads, double* shared) {
    const System s = system_of(m, 0);
    const i64 rows = x.shape[0];
    double mine = 0.0;
    for (i64 i = tid; i < rows; i += nthreads)
        mine += residual(i) * (scale * double(z(i)));
    const double rz = block_sum(mine, tid, nthreads, shared);
    const double beta = sums(0) != 0.0 ? rz / sums(0) : 0.0;
    for (i64 i = tid; i < rows; i += nthreads)
        direction(i) = scale * double(z(i)) + beta * direction(i);
    __syncthreads();
    fill_system(s, direction, 0, tid, nthreads);
    double dot = 0.0;
    runs_image<double, true>(s, direction, 0, image, 0, tid, nthreads, dot);
    __syncthreads();
    irregular_system(s, true, direction, 0, image, 0, 1.0, tid, nthreads);
    reduce_system(s, image, 0, tid, nthreads);
    // the irregular part of x . out, after reduce
    for (i64 level = s.lo; level <= s.hi; ++level)
        for (i64 p = m.levels(level, 0); p < m.levels(level, 1); ++p) {
            i64 low, high;
            node_range(m, s, level, p, low, high);
            for (i64 k = low + tid; k < high; k += nthreads) {
                const i64 local = (i64)m.nodes(k) - s.first;
                dot += double(image(local)) * double(direction(local));
            }
        }
    const double along = block_sum(dot, tid, nthreads, shared);
    const double alpha = rz / along;
    mine = 0.0;
    for (i64 i = tid; i < rows; i += nthreads) {
        x(i) = x(i) + alpha * direction(i);
        residual(i) = residual(i) - alpha * image(i);
        mine += residual(i) * residual(i);
    }
    const double square = block_sum(mine, tid, nthreads, shared);
    if (tid == 0) {
        sums(0) = rz;
        sums(1) = along;
        sums(2) = square;
    }
}

}  // namespace patchwork_stencil_dev

#endif  // PATCHWORK_KERNELS_STENCIL_LEVELS_CUH
