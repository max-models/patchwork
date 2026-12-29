// The levels of the matrix-free nodal multigrid (`patchwork.solvers.stencil_multigrid`): the
// operator, its smoother and the transfers on flat arrays of the patches' nodes.
//
// A level is a set of patches, a vector one value per node of every patch (`offset` + the
// C-order index in the patch). A node of several patches has one *master* copy; the other copies
// and the hanging nodes are *links*: the mean of 1, 2 or 4 nodes. `fill` sets them from the
// masters, `reduce` is its transpose. The operator sums over the leaf cells: the nodes with all
// cells leaves of their patch are `segments` (the plain stencil on runs of the last axis), the
// others are listed with the number of leaf cells around each of their edges.
//
// A *system* is an operator of the multigrid: the levels lo..hi, the leaf cells of hi being all
// its cells. The arrays are described in `patchwork/kernels/_stencil_numpy.py`.

#ifndef PATCHWORK_KERNELS_STENCIL_LEVELS_HPP
#define PATCHWORK_KERNELS_STENCIL_LEVELS_HPP

#include <algorithm>
#include <cstdint>
#include <vector>

#include "patchwork/kernels/threads.hpp"

namespace patchwork_stencil {

using i64 = std::int64_t;
using i32 = std::int32_t;

constexpr int LEVEL_COLUMNS = 8, PATCH_COLUMNS = 15, SYSTEM_COLUMNS = 5, TRANSFER_COLUMNS = 8;

// Nodes below which starting the threads costs more than they save.
constexpr i64 MIN_NODES = 20000;

struct Mesh {
    const i64* levels;       // patches, links, zeros and transfers of a level: begin, end
    const i64* patches;      // lower corner (3), cells (3), offset, ranges (8)
    const double* coefs;     // conductance of an edge with all its cells, per level and axis
    const i64* systems;      // lo, hi, begin in the vectors, begin in `inverse`, size
    i64 num_systems;
    const i32* segments;     // first node, number of nodes
    const i32* nodes;        // the irregular nodes
    const i32* counts;       // leaf cells around their six edges, four bits each
    const i32* link_nodes;
    const i32* link_starts;
    const i32* link_sources;
    const i32* zeros;        // the master nodes with a prescribed value
    const i64* transfers;    // fine patch, coarse patch, nodes: lower (3), upper (3)
    const double* inverse;   // of the diagonal at the irregular nodes; 0 off the unknowns
    const double* reaction;  // the reaction's weight of every node, or nullptr
    i64 threads;
};

struct Patch {
    i64 lower[3], nodes[3], strides[3], offset;
    const i64* ranges;
};

inline Patch patch_of(const Mesh& mesh, i64 p) {
    const i64* row = mesh.patches + PATCH_COLUMNS * p;
    Patch patch;
    for (int a = 0; a < 3; ++a) {
        patch.lower[a] = row[a];
        patch.nodes[a] = row[3 + a] + 1;
    }
    patch.strides[2] = 1;
    patch.strides[1] = patch.nodes[2];
    patch.strides[0] = patch.nodes[1] * patch.nodes[2];
    patch.offset = row[6];
    patch.ranges = row + 7;
    return patch;
}

// One system: its patches with their place in the lists, and where its vectors are.
struct System {
    const Mesh& mesh;
    const i64* row;
    i64 lo, hi, first, last, size, shift;
    bool three;                        // whether the first axis is one of the mesh
    std::vector<i64> segments, nodes;  // counted over the patches before
    int threads;

    struct Range {
        i64 begin, end;
    };

    System(const Mesh& m, i64 s) : mesh(m), row(m.systems + SYSTEM_COLUMNS * s) {
        lo = row[0];
        hi = row[1];
        first = mesh.levels[LEVEL_COLUMNS * lo];
        last = mesh.levels[LEVEL_COLUMNS * hi + 1];
        size = row[4];
        shift = row[2] - mesh.patches[PATCH_COLUMNS * first + 6];
        three = mesh.coefs[3 * lo] != 0.0;
        segments.assign(size_t(last - first + 1), 0);
        nodes.assign(size_t(last - first + 1), 0);
        for (i64 level = lo; level <= hi; ++level)
            each_patch(level, [&](i64 p) {
                const Range s = segment_range(level, p), n = node_range(level, p);
                segments[size_t(p - first + 1)] = segments[size_t(p - first)] + s.end - s.begin;
                nodes[size_t(p - first + 1)] = nodes[size_t(p - first)] + n.end - n.begin;
            });
        threads = size < MIN_NODES ? 1 : int(std::max<i64>(mesh.threads, 1));
    }

    template <typename Body>
    void each_patch(i64 level, Body&& body) const {
        const i64* l = mesh.levels + LEVEL_COLUMNS * level;
        for (i64 p = l[0]; p < l[1]; ++p) body(p);
    }
    // where the finest level of the system has no patches above it: the first lists
    Range segment_range(i64 level, i64 p) const {
        const i64* r = mesh.patches + PATCH_COLUMNS * p + (level == hi ? 7 : 9);
        return {r[0], r[1]};
    }
    Range node_range(i64 level, i64 p) const {
        const i64* r = mesh.patches + PATCH_COLUMNS * p + (level == hi ? 11 : 13);
        return {r[0], r[1]};
    }
    // The values of the system in `vector`, indexed by the number of a node.
    template <typename T>
    T* view(T* vector) const {
        return vector == nullptr ? nullptr : vector + shift;
    }
    // `vector` holds this system alone (the shared work arrays).
    template <typename T>
    T* own(T* vector) const {
        return vector + (shift - row[2]);
    }

    // body(level, patch, range of its list, number of the range's first entry in the system),
    // the entries counted by `before` in equal parts over the threads.
    template <typename Body>
    void split_lists(const std::vector<i64>& before, bool runs, Body&& body) const {
        patchwork_threads::split(before.back(), threads, [&](i64 begin, i64 end) {
            i64 p = first + (std::upper_bound(before.begin(), before.end(), begin) -
                             before.begin()) - 1;
            i64 level = lo;
            for (; p < last && before[size_t(p - first)] < end; ++p) {
                while (p >= mesh.levels[LEVEL_COLUMNS * level + 1]) ++level;
                const i64 zero = before[size_t(p - first)];
                const i64 from = std::max(begin, zero),
                          to = std::min(end, before[size_t(p - first + 1)]);
                if (from >= to) continue;
                const Range all = runs ? segment_range(level, p) : node_range(level, p);
                body(level, p, Range{all.begin + from - zero, all.begin + to - zero}, from);
            }
        });
    }
    template <typename Body>
    void each_segments(Body&& body) const {
        split_lists(segments, true, body);
    }
    template <typename Body>
    void each_nodes(Body&& body) const {
        split_lists(nodes, false, body);
    }
    // body(node) for the irregular nodes, on this thread.
    template <typename Body>
    void list_nodes(Body&& body) const {
        for (i64 level = lo; level <= hi; ++level)
            each_patch(level, [&](i64 p) {
                const Range range = node_range(level, p);
                for (i64 k = range.begin; k < range.end; ++k) body(i64(mesh.nodes[k]));
            });
    }
    const double* inverse() const { return mesh.inverse + row[3]; }
    const double* reaction() const { return view(mesh.reaction); }
};

template <typename T>
void fill(const System& system, T* x) {
    const Mesh& mesh = system.mesh;
    for (i64 level = system.lo; level <= system.hi; ++level) {
        const i64* l = mesh.levels + LEVEL_COLUMNS * level;
        for (i64 k = l[2]; k < l[3]; ++k) {
            const i32 begin = mesh.link_starts[k], end = mesh.link_starts[k + 1];
            T total = x[mesh.link_sources[begin]];
            for (i32 j = begin + 1; j < end; ++j) total += x[mesh.link_sources[j]];
            x[mesh.link_nodes[k]] = end - begin == 1 ? total : total / T(end - begin);
        }
    }
}

template <typename T>
void reduce(const System& system, T* x) {
    const Mesh& mesh = system.mesh;
    for (i64 level = system.hi; level >= system.lo; --level) {
        const i64* l = mesh.levels + LEVEL_COLUMNS * level;
        for (i64 k = l[2]; k < l[3]; ++k) {
            const i32 begin = mesh.link_starts[k], end = mesh.link_starts[k + 1];
            const T share = x[mesh.link_nodes[k]] / T(end - begin);
            x[mesh.link_nodes[k]] = T(0);
            for (i32 j = begin; j < end; ++j) x[mesh.link_sources[j]] += share;
        }
    }
    for (i64 level = system.lo; level <= system.hi; ++level) {
        const i64* l = mesh.levels + LEVEL_COLUMNS * level;
        for (i64 k = l[4]; k < l[5]; ++k) x[mesh.zeros[k]] = T(0);
    }
}

// visit(first, number, image(i), inverse(i)) for the runs of regular nodes of the threads'
// parts; image(i) is the operator on `x` at node i, inverse(i) one over its diagonal.
template <typename T, bool THREE, bool REACTS, typename Visit>
inline void runs_as(const System& system, const T* __restrict__ x, Visit&& visit) {
    const Mesh& mesh = system.mesh;
    const double* w = system.reaction();
    system.each_segments([&](i64 level, i64 p, System::Range range, i64) {
        const Patch patch = patch_of(mesh, p);
        const double* c = mesh.coefs + 3 * level;
        const T c0 = T(c[0]), c1 = T(c[1]), c2 = T(c[2]);
        const T centre = T(2.0 * (c[0] + c[1] + c[2]));
        const i64 s0 = patch.strides[0], s1 = patch.strides[1];
        const T over = T(1) / centre;
        const auto diagonal = [=](i64 i) {
            if constexpr (REACTS) return centre + T(w[i]);
            else return (void)i, (void)w, centre;
        };
        const auto inverse = [=](i64 i) {
            if constexpr (REACTS) return T(1) / (centre + T(w[i]));
            else return (void)i, (void)centre, over;
        };
        const auto image = [=](i64 i) {
            T sum = diagonal(i) * x[i] - c2 * (x[i - 1] + x[i + 1]) - c1 * (x[i - s1] + x[i + s1]);
            if constexpr (THREE) sum -= c0 * (x[i - s0] + x[i + s0]);
            else (void)c0, (void)s0;
            return sum;
        };
        for (i64 k = range.begin; k < range.end; ++k)
            visit(i64(mesh.segments[2 * k]), i64(mesh.segments[2 * k + 1]), image, inverse);
    });
}

template <typename T, typename Visit>
inline void runs(const System& system, const T* x, Visit&& visit) {
    const bool reacts = system.mesh.reaction != nullptr;
    if (system.three) {
        if (reacts) runs_as<T, true, true>(system, x, visit);
        else runs_as<T, true, false>(system, x, visit);
    } else {
        if (reacts) runs_as<T, false, true>(system, x, visit);
        else runs_as<T, false, false>(system, x, visit);
    }
}

// The share of the leaf cells of every patch: out = sign * operator(x) at the irregular nodes,
// before `reduce`. Without `x` the sum of the conductances (and the reaction).
template <typename T>
void irregular(const System& system, const T* x, T* out, T sign) {
    const Mesh& mesh = system.mesh;
    const double* w = system.reaction();
    const double share = system.three ? 0.25 : 0.5;
    system.each_nodes([&](i64 level, i64 p, System::Range range, i64) {
        const Patch patch = patch_of(mesh, p);
        T part[3];
        for (int a = 0; a < 3; ++a) part[a] = T(share * mesh.coefs[3 * level + a]);
        for (i64 k = range.begin; k < range.end; ++k) {
            const i64 i = mesh.nodes[k];
            T sum = T(0);
            for (int a = 0; a < 3; ++a) {
                const i64 s = patch.strides[a];
                const int below = (mesh.counts[k] >> (8 * a)) & 15,
                          above = (mesh.counts[k] >> (8 * a + 4)) & 15;
                if (x == nullptr) {
                    sum += part[a] * T(below + above);
                    continue;
                }
                if (below) sum += part[a] * T(below) * (x[i] - x[i - s]);
                if (above) sum += part[a] * T(above) * (x[i] - x[i + s]);
            }
            if (w != nullptr) sum += T(w[i]) * (x == nullptr ? T(1) : x[i]);
            out[i] = sign * sum;
        }
    });
}

// out = operator(x), zero off the unknowns; `x` gets its links filled. Returns x . out.
template <typename T>
double product(const System& system, T* x, T* out) {
    fill(system, x);
    std::vector<double> parts(size_t(std::max(system.threads, 1)), 0.0);
    runs<T>(system, x, [&](i64 first, i64 number, auto&& image, auto&&) {
        double sum = 0.0;
        #pragma omp simd reduction(+ : sum)
        for (i64 i = first; i < first + number; ++i) {
            const T value = image(i);
            out[i] = value;
            sum += double(value) * double(x[i]);
        }
#ifdef _OPENMP
        parts[size_t(omp_get_thread_num())] += sum;
#else
        parts[0] += sum;
#endif
    });
    irregular<T>(system, x, out, T(1));
    reduce(system, out);
    double total = 0.0;
    for (const double part : parts) total += part;
    system.list_nodes([&](i64 i) { total += double(out[i]) * double(x[i]); });
    return total;
}

// A row of `transfers`; `real` where an axis is one of the mesh, which are refined by two.
struct Transfer {
    Patch fine, coarse;
    i64 lower[3], upper[3];
    bool real[3];
};

inline Transfer transfer_of(const System& system, const i64* row) {
    Transfer t;
    t.fine = patch_of(system.mesh, row[0]);
    t.coarse = patch_of(system.mesh, row[1]);
    for (int a = 0; a < 3; ++a) {
        t.lower[a] = row[2 + a];
        t.upper[a] = row[5 + a];
        t.real[a] = a > 0 || system.three;
    }
    return t;
}

// The one or two coarse nodes around a fine one along an axis, with their weight.
struct Around {
    i64 node[2];
    int number;
};

inline Around around(i64 g, bool real) {
    if (!real) return {{g, g}, 1};
    if (g % 2 == 0) return {{g / 2, g / 2}, 1};
    return {{(g - 1) / 2, (g + 1) / 2}, 2};
}

// x += the interpolation of `coarse` (its links filled), on all nodes of the finest patches.
template <typename T>
void prolong(const System& system, const T* coarse, T* x) {
    const Mesh& mesh = system.mesh;
    const i64* l = mesh.levels + LEVEL_COLUMNS * system.hi;
    for (i64 k = l[6]; k < l[7]; ++k) {
        const Transfer t = transfer_of(system, mesh.transfers + TRANSFER_COLUMNS * k);
        const i64 rows = t.upper[1] - t.lower[1];
        const i64 low = t.lower[2], high = t.upper[2];
        const i64 first = low / 2, last = high / 2;  // the coarse nodes of a row
        patchwork_threads::split((t.upper[0] - t.lower[0]) * rows, system.threads,
                                 [&](i64 begin, i64 end) {
            std::vector<T> buffer(size_t(last - first + 1));
            for (i64 row = begin; row < end; ++row) {
                const i64 i = t.lower[0] + row / rows, j = t.lower[1] + row % rows;
                const Around a = around(i, t.real[0]), b = around(j, t.real[1]);
                const T* from[4];
                int number = 0;
                for (int p = 0; p < a.number; ++p)
                    for (int q = 0; q < b.number; ++q)
                        from[number++] = coarse + t.coarse.offset +
                                         (a.node[p] - t.coarse.lower[0]) * t.coarse.strides[0] +
                                         (b.node[q] - t.coarse.lower[1]) * t.coarse.strides[1] +
                                         (first - t.coarse.lower[2]);
                // the last coarse node is read only where a fine one needs it
                const i64 width = (high - 1 + (high - 1) % 2) / 2 - first + 1;
                T* __restrict__ line = buffer.data();
                if (number == 1) {
                    for (i64 n = 0; n < width; ++n) line[n] = from[0][n];
                } else if (number == 2) {
                    for (i64 n = 0; n < width; ++n) line[n] = T(0.5) * (from[0][n] + from[1][n]);
                } else {
                    for (i64 n = 0; n < width; ++n)
                        line[n] = T(0.25) * (from[0][n] + from[1][n] + from[2][n] + from[3][n]);
                }
                T* __restrict__ to = x + t.fine.offset +
                                     (i - t.fine.lower[0]) * t.fine.strides[0] +
                                     (j - t.fine.lower[1]) * t.fine.strides[1] -
                                     t.fine.lower[2];
                for (i64 c = (low + 1) / 2; 2 * c < high; ++c) to[2 * c] += line[c - first];
                for (i64 c = low / 2; 2 * c + 1 < high; ++c)
                    to[2 * c + 1] += T(0.5) * (line[c - first] + line[c - first + 1]);
            }
        });
    }
}

// The transpose of `prolong`: adds to `coarse`, whose links are not reduced yet. The threads
// split the planes of the coarse nodes, and each gathers its own.
template <typename T>
void restrict_to(const System& system, const T* fine, T* coarse) {
    const Mesh& mesh = system.mesh;
    const i64* l = mesh.levels + LEVEL_COLUMNS * system.hi;
    // the axis whose planes are split and the one of the rows in a plane
    const int A = system.three ? 0 : 1, B = system.three ? 1 : 0;
    for (i64 k = l[6]; k < l[7]; ++k) {
        const Transfer t = transfer_of(system, mesh.transfers + TRANSFER_COLUMNS * k);
        const i64 low = t.lower[2], high = t.upper[2];
        const i64 first = low / 2, width = (high - 1 + (high - 1) % 2) / 2 - first + 1;
        const i64 plane0 = t.lower[A] / 2, plane1 = t.upper[A] / 2 + 1;
        const i64 row0 = around(t.lower[B], t.real[B]).node[0];
        const i64 rows = around(t.upper[B] - 1, t.real[B]).node[1] - row0 + 1;
        patchwork_threads::split(plane1 - plane0, system.threads, [&](i64 begin, i64 end) {
            // the fine plane between two coarse ones is used twice
            std::vector<T> buffer(size_t(rows * width)), line{};
            line.resize(size_t(width));
            i64 held = -1;
            const auto restrict_plane = [&](i64 i) {
                if (held == i) return;
                held = i;
                std::fill(buffer.begin(), buffer.end(), T(0));
                for (i64 j = t.lower[B]; j < t.upper[B]; ++j) {
                    const T* __restrict__ from = fine + t.fine.offset +
                                                 (i - t.fine.lower[A]) * t.fine.strides[A] +
                                                 (j - t.fine.lower[B]) * t.fine.strides[B] -
                                                 t.fine.lower[2];
                    T* __restrict__ sum = line.data();
                    std::fill(line.begin(), line.end(), T(0));
                    for (i64 c = (low + 1) / 2; 2 * c < high; ++c) sum[c - first] = from[2 * c];
                    for (i64 c = low / 2; 2 * c + 1 < high; ++c)
                        sum[c - first] += T(0.5) * from[2 * c + 1];
                    for (i64 c = low / 2; 2 * c + 1 < high; ++c)
                        sum[c - first + 1] += T(0.5) * from[2 * c + 1];
                    const Around b = around(j, t.real[B]);
                    const T weight = T(1) / T(b.number);
                    for (int q = 0; q < b.number; ++q) {
                        T* __restrict__ to = buffer.data() + (b.node[q] - row0) * width;
                        for (i64 n = 0; n < width; ++n) to[n] += weight * sum[n];
                    }
                }
            };
            for (i64 plane = plane0 + begin; plane < plane0 + end; ++plane) {
                for (i64 i = 2 * plane - 1; i <= 2 * plane + 1; ++i) {
                    if (i < t.lower[A] || i >= t.upper[A]) continue;
                    restrict_plane(i);
                    const T weight = i % 2 == 0 ? T(1) : T(0.5);
                    for (i64 r = 0; r < rows; ++r) {
                        T* __restrict__ to =
                            coarse + t.coarse.offset +
                            (plane - t.coarse.lower[A]) * t.coarse.strides[A] +
                            (row0 + r - t.coarse.lower[B]) * t.coarse.strides[B] +
                            (first - t.coarse.lower[2]);
                        const T* __restrict__ from = buffer.data() + r * width;
                        for (i64 n = 0; n < width; ++n) to[n] += weight * from[n];
                    }
                }
            }
        });
    }
}

// body(first, number) for the runs and body(node, 1) for the irregular nodes of the system.
template <typename Body>
void live_nodes(const System& system, i64 below, Body&& body) {
    const Mesh& mesh = system.mesh;
    system.each_segments([&](i64 level, i64, System::Range range, i64) {
        if (level >= below) return;
        for (i64 k = range.begin; k < range.end; ++k)
            body(i64(mesh.segments[2 * k]), i64(mesh.segments[2 * k + 1]));
    });
    system.each_nodes([&](i64 level, i64, System::Range range, i64) {
        if (level >= below) return;
        for (i64 k = range.begin; k < range.end; ++k) body(i64(mesh.nodes[k]), i64(1));
    });
}

// target = the transposed interpolation of `rest`, a vector of `fine` that is zero off its
// unknowns, to `coarse`: on the levels that both have the unknowns are the same.
template <typename T>
void restrict_rest(const System& fine, const System& coarse, const T* rest, T* target) {
    std::fill(target - coarse.shift + coarse.row[2],
              target - coarse.shift + coarse.row[2] + coarse.size, T(0));
    if (coarse.lo == fine.lo)
        live_nodes(fine, fine.hi, [&](i64 first, i64 number) {
            for (i64 i = first; i < first + number; ++i) target[i] = rest[i];
        });
    restrict_to(fine, rest, target);
    reduce(coarse, target);
}

}  // namespace patchwork_stencil

// The arguments of a mesh, the same in every kernel, and the `Mesh` made of them.
#define PATCHWORK_STENCIL_ARGUMENTS                                                     \
    const int64_t *levels, const int64_t*, const int64_t *patches, const int64_t*,      \
        const double *coefs, const int64_t*, const int64_t *systems,                    \
        const int64_t *systems_shape, const int32_t *segments, const int64_t*,          \
        const int32_t *nodes, const int64_t*, const int32_t *counts, const int64_t*,    \
        const int32_t *link_nodes, const int64_t*, const int32_t *link_starts,          \
        const int64_t*, const int32_t *link_sources, const int64_t*,                    \
        const int32_t *zeros, const int64_t*, const int64_t *transfers, const int64_t*, \
        double *inverse, const int64_t*, const double *reaction,                        \
        const int64_t *reaction_shape, int64_t threads

#define PATCHWORK_STENCIL_MESH                                                          \
    patchwork_stencil::Mesh {                                                           \
        levels, patches, coefs, systems, systems_shape[0], segments, nodes, counts,     \
            link_nodes, link_starts, link_sources, zeros, transfers, inverse,           \
            reaction_shape[0] ? reaction : nullptr, threads                             \
    }

#endif  // PATCHWORK_KERNELS_STENCIL_LEVELS_HPP
