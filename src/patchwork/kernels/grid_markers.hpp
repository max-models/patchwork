// Scatter and gather between markers and the nodes, edges or forms of one uniform grid.
//
// One template over the dimension and the stencil rule for the scatter_*, gather_*,
// gather_edges_* and *_forms_* kernels. The fields are nodes x components in C order
// ((x, c), (x, y, c), (x, y, z, c)), positions and values (axis or component, marker).

#ifndef PATCHWORK_KERNELS_GRID_MARKERS_HPP
#define PATCHWORK_KERNELS_GRID_MARKERS_HPP

#include <algorithm>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "patchwork/kernels/grid_cells.hpp"

namespace patchwork_grid {

// Below these the threads cost more than they save.
constexpr i64 MIN_PARALLEL_SCATTER = 20000;
constexpr i64 MIN_PARALLEL_GATHER = 4096;
// The most values in the threads' private grids of a scatter with a wide stencil (128 MB).
constexpr i64 MAX_BUFFER_VALUES = 16777216;

inline int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// The uniform grid of the kernels' arguments.
template <int NDIM>
struct Grid {
    double lower[NDIM];
    double inverse[NDIM];  // cells per length
    i64 num[NDIM];
    i64 periodic[NDIM];

    Grid(const double (&lower_)[NDIM], const double (&cell_size)[NDIM],
         const i64 (&num_)[NDIM], const i64 (&periodic_)[NDIM]) {
        for (int d = 0; d < NDIM; ++d) {
            lower[d] = lower_[d];
            inverse[d] = 1.0 / cell_size[d];
            num[d] = num_[d];
            periodic[d] = periodic_[d];
        }
    }

    // The position of a marker along an axis, in cells from the first node.
    template <typename S>
    double cells(const S* positions, i64 markers, int axis, i64 marker) const {
        return ((double)positions[axis * markers + marker] - lower[axis]) * inverse[axis];
    }

    // The same, clamped to a bounded or clamped axis.
    template <typename S>
    double on_axis(const S* positions, i64 markers, int axis, i64 marker) const {
        const double rel = cells(positions, markers, axis, marker);
        return periodic[axis] == 1 ? rel : clamped(rel, num[axis]);
    }
};

// The nodes per axis and the components of a field, and its strides.
template <int NDIM>
struct Layout {
    i64 extent[NDIM];
    i64 stride[NDIM];
    i64 components;

    Layout(const i64* extent_, i64 components_) : components(components_) {
        i64 step = components_;
        for (int d = NDIM - 1; d >= 0; --d) {
            extent[d] = extent_[d];
            stride[d] = step;
            step *= extent_[d];
        }
    }

    i64 size() const { return extent[0] * stride[0]; }
};

// The calling thread's scratch for the threads' private copies, so repeated calls do not
// fault in fresh pages; grows to the largest call and is at most MAX_BUFFER_VALUES doubles.
inline double* scatter_buffer(i64 values) {
    static thread_local std::vector<double> buffer;
    if ((i64)buffer.size() < values) buffer.resize(values);
    return buffer.data();
}

// Runs scatter(first, last, buffer) over [0, count) on the threads, each into its own
// zeroed copy of `field`, and adds the copies; on one thread straight into `field`.
// `work` estimates the serial marker work in node updates (a buffer update costs 1, the
// stencil of a marker about 32 per component); the private copies pay for their fill and
// addition when it clearly exceeds them. Without an estimate, `min_count` gates the
// threads as before.
template <typename Scatter>
void scatter_private(i64 count, i64 min_count, double* field, i64 size, Scatter&& scatter,
                     double work = 0.0) {
    const int threads = max_threads();
    if (threads == 1 || count < MIN_PARALLEL_SCATTER) {
        scatter((i64)0, count, field);
        return;
    }
    const i64 copies = threads * size;
    const bool fits = copies <= MAX_BUFFER_VALUES;
    // The copies pay off at about 0.35 of their values when they fit the shared cache and
    // 0.8 beyond it, where they spill to memory; the old gate remains without an estimate.
    const double cost = copies * (copies <= (i64)3 * 1024 * 1024 ? 0.35 : 0.8);
    const bool parallel = fits && (work > 0.0 ? work > cost : count >= min_count);
    if (!parallel) {
        scatter((i64)0, count, field);
        return;
    }
    double* buffer = scatter_buffer(copies);
    const i64 chunk = (count + threads - 1) / threads;
#pragma omp parallel num_threads(threads)
    {
        // every copy is zeroed by the loop, also when the team is smaller than asked for
#pragma omp for schedule(static)
        for (int part = 0; part < threads; ++part) {
            double* own = buffer + part * size;
            std::fill(own, own + size, 0.0);
            const i64 first = std::min(part * chunk, count);
            scatter(first, std::min(first + chunk, count), own);
        }
#pragma omp for schedule(static)
        for (i64 at = 0; at < size; ++at) {
            double total = 0.0;
            for (int part = 0; part < threads; ++part) total += buffer[part * size + at];
            field[at] += total;
        }
    }
}

// Adds the markers [first, last) to `buffer`, whose x plane i starts at start[i].
// COMPONENTS is 1 or 0 (any number).
template <int NDIM, typename Rule, int COMPONENTS, typename S>
void scatter_chunk(const Grid<NDIM>& grid, const Layout<NDIM>& layout, const S* positions,
                   const S* values, i64 markers, i64 first, i64 last, double* buffer,
                   const i64* start) {
    const i64 components = COMPONENTS ? COMPONENTS : layout.components;
    for (i64 marker = first; marker < last; ++marker) {
        bool deposit = false;
        for (i64 c = 0; c < components; ++c)
            deposit |= values[c * markers + marker] != S(0);
        if (!deposit) continue;
        i64 node[NDIM][Rule::size];
        double weight[NDIM][Rule::size];
        for (int d = 0; d < NDIM; ++d)
            Rule::fill(grid.cells(positions, markers, d, marker), grid.num[d],
                       grid.periodic[d], node[d], weight[d]);
        const auto add = [&](i64 at, double w) {
            for (i64 c = 0; c < components; ++c)
                buffer[at + c] += w * (double)values[c * markers + marker];
        };
        for (int a = 0; a < Rule::size; ++a) {
            const i64 plane = start[node[0][a]];
            if constexpr (NDIM == 1) {
                add(plane, weight[0][a]);
            } else {
                for (int b = 0; b < Rule::size; ++b) {
                    const i64 row = plane + node[1][b] * layout.stride[1];
                    const double w = weight[0][a] * weight[1][b];
                    if constexpr (NDIM == 2) {
                        add(row, w);
                    } else {
                        for (int e = 0; e < Rule::size; ++e)
                            add(row + node[2][e] * layout.stride[2], w * weight[2][e]);
                    }
                }
            }
        }
    }
}

// Adds the markers' values to the field. The threads scatter into private x planes, only
// the planes their markers touch: sorted markers need little more than one grid in total.
template <int NDIM, typename Rule, typename S>
void scatter(const Grid<NDIM>& grid, const Layout<NDIM>& layout, const S* positions,
             const S* values, i64 markers, double* field, i64 min_count,
             i64 max_buffer_values) {
    const auto chunk_of = [&](i64 first, i64 last, double* buffer, const i64* start) {
        if (layout.components == 1)
            scatter_chunk<NDIM, Rule, 1>(grid, layout, positions, values, markers, first,
                                         last, buffer, start);
        else
            scatter_chunk<NDIM, Rule, 0>(grid, layout, positions, values, markers, first,
                                         last, buffer, start);
    };
    if (NDIM == 1 && max_threads() * layout.size() <= MAX_BUFFER_VALUES) {
        // the private lines are small: no need to look for the nodes in use
        const i64 stride = layout.stride[0];
        std::vector<i64> start(layout.extent[0]);
        for (i64 i = 0; i < layout.extent[0]; ++i) start[i] = i * stride;
        scatter_private(markers, min_count, field, layout.size(),
                        [&](i64 first, i64 last, double* buffer) {
                            chunk_of(first, last, buffer, start.data());
                        });
        return;
    }
    const i64 planes = layout.extent[0], plane = layout.stride[0];
    const int threads = max_threads();
    // A private buffer is worth its fresh pages and traffic up to this many values (32 MB).
    constexpr i64 SMALL_BUFFER = 4 * 1024 * 1024;
    if (threads > 1 && markers >= MIN_PARALLEL_SCATTER) {
        const i64 chunk = (markers + threads - 1) / threads;
        const i64 corners = Rule::size * (NDIM > 1 ? Rule::size : 1)
                            * (NDIM > 2 ? Rule::size : 1);
        const i64 updates = markers * corners * layout.components;
        // The old gate asks for at least min_count markers; below it the stencil work must
        // still clearly pay for the private planes. First bound the touched planes without
        // a pass over the markers, so a rejected case pays nothing.
        const bool old_gate = markers >= min_count;
        i64 upper_planes = 0;
        for (int part = 0; part < threads; ++part) {
            const i64 first = std::min(part * chunk, markers);
            const i64 last = std::min(first + chunk, markers);
            upper_planes += std::min(planes, (last - first) * Rule::size);
        }
        const bool upper_ok =
            plane > 0 && upper_planes <= MAX_BUFFER_VALUES / plane &&
            (upper_planes <= SMALL_BUFFER / plane ||
             (plane > 0 && 2 * upper_planes * plane < updates));
        const bool attempt =
            old_gate ||
            (upper_ok &&
             3 * upper_planes * plane < updates * (threads - 1));
        if (attempt) {
            // start[part][i]: the place of x plane i in the buffer, -1 if the part has none
            std::vector<i64> start(threads * planes, -1);
#pragma omp parallel for num_threads(threads) schedule(static)
            for (int part = 0; part < threads; ++part) {
                i64* own = start.data() + part * planes;
                const i64 first = std::min(part * chunk, markers);
                const i64 last = std::min(first + chunk, markers);
                for (i64 marker = first; marker < last; ++marker) {
                    i64 node[Rule::size];
                    double weight[Rule::size];
                    Rule::fill(grid.cells(positions, markers, 0, marker), grid.num[0],
                               grid.periodic[0], node, weight);
                    for (int a = 0; a < Rule::size; ++a) own[node[a]] = 0;
                }
            }
            i64 used = 0;
            for (i64& place : start)
                if (place == 0) place = plane * used++;
            const i64 buffer_values = used * plane;
            const i64 result_limit = max_buffer_values ? max_buffer_values : MAX_BUFFER_VALUES;
            const bool fits = buffer_values <= result_limit;
            const bool small = buffer_values <= SMALL_BUFFER;
            const bool cheap = small || 2 * buffer_values < updates;
            const bool worth =
                old_gate ? (max_buffer_values == 0 || fits)
                         : (fits && cheap &&
                            3 * buffer_values < updates * (threads - 1));
            if (worth) {
                // the calling thread's scratch: repeated calls skip the page faults of a
                // fresh allocation
                double* buffer = scatter_buffer(used * plane);
#pragma omp parallel num_threads(threads)
                {
#pragma omp for schedule(static)
                    for (int part = 0; part < threads; ++part) {
                        const i64* own = start.data() + part * planes;
                        for (i64 i = 0; i < planes; ++i)
                            if (own[i] >= 0) std::fill_n(buffer + own[i], plane, 0.0);
                        const i64 first = std::min(part * chunk, markers);
                        chunk_of(first, std::min(first + chunk, markers), buffer, own);
                    }
#pragma omp for schedule(dynamic, 1)
                    for (i64 i = 0; i < planes; ++i) {
                        for (int part = 0; part < threads; ++part) {
                            const i64 place = start[part * planes + i];
                            if (place < 0) continue;
                            double* to = field + i * plane;
                            const double* from = buffer + place;
#pragma omp simd
                            for (i64 at = 0; at < plane; ++at) to[at] += from[at];
                        }
                    }
                }
                return;
            }
        }
    }
    std::vector<i64> start(planes);
    for (i64 i = 0; i < planes; ++i) start[i] = i * plane;
    chunk_of(0, markers, field, start.data());
}

// Writes the field at the markers to `result`.
template <int NDIM, typename Rule, typename S>
void gather(const Grid<NDIM>& grid, const Layout<NDIM>& layout, const S* positions,
            i64 markers, const double* field, S* result) {
#pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
    for (i64 marker = 0; marker < markers; ++marker) {
        i64 node[NDIM][Rule::size];
        double weight[NDIM][Rule::size];
        // the strides are applied where a node is used: a loop over the nodes just stored
        // would be vectorised and wait for the stores
        for (int d = 0; d < NDIM; ++d)
            Rule::fill(grid.cells(positions, markers, d, marker), grid.num[d],
                       grid.periodic[d], node[d], weight[d]);
        for (i64 c = 0; c < layout.components; ++c) {
            const double* values = field + c;
            double total = 0.0;
            for (int a = 0; a < Rule::size; ++a) {
                if constexpr (NDIM == 1) {
                    total += weight[0][a] * values[node[0][a] * layout.stride[0]];
                } else {
                    for (int b = 0; b < Rule::size; ++b) {
                        const i64 row =
                            node[0][a] * layout.stride[0] + node[1][b] * layout.stride[1];
                        const double w = weight[0][a] * weight[1][b];
                        if constexpr (NDIM == 2) {
                            total += w * values[row];
                        } else {
                            for (int e = 0; e < Rule::size; ++e)
                                total += w * weight[2][e]
                                       * values[row + node[2][e] * layout.stride[2]];
                        }
                    }
                }
            }
            result[c * markers + marker] = (S)total;
        }
    }
}

// The stencil of one component of a form along the axes: per axis the nodes or, where the
// component is staggered, the edges.
template <int NDIM>
struct FormStencil {
    int size[NDIM];
    i64 node[NDIM][4];
    double weight[NDIM][4];

    template <int DEGREE>
    void fill(const Grid<NDIM>& grid, const double* rel, const bool* staggered) {
        for (int d = 0; d < NDIM; ++d) {
            if (staggered[d]) {
                size[d] = along_cell<DEGREE>(rel[d], grid.num[d], grid.periodic[d], node[d],
                                             weight[d]);
            } else {
                size[d] = DEGREE + 1;
                Spline<DEGREE>::fill(rel[d], grid.num[d], grid.periodic[d], node[d],
                                     weight[d]);
            }
        }
    }

    // Calls body(place, weight) for every node of the stencil.
    template <typename Body>
    void each(const Layout<NDIM>& layout, Body&& body) const {
        for (int a = 0; a < size[0]; ++a) {
            if constexpr (NDIM == 1) {
                body(node[0][a] * layout.stride[0], weight[0][a]);
            } else {
                for (int b = 0; b < size[1]; ++b) {
                    const i64 row =
                            node[0][a] * layout.stride[0] + node[1][b] * layout.stride[1];
                    const double w = weight[0][a] * weight[1][b];
                    if constexpr (NDIM == 2) {
                        body(row, w);
                    } else {
                        for (int e = 0; e < size[2]; ++e)
                            body(row + node[2][e] * layout.stride[2], w * weight[2][e]);
                    }
                }
            }
        }
    }
};

// Whether a component of a form is staggered along an axis: edges (1-forms) along their
// direction, faces (2-forms in 3D) across their normal, the top form along every axis.
template <int NDIM>
constexpr bool is_staggered(i64 form, i64 component, int axis) {
    if (form == NDIM) return true;
    if (form == 1) return axis == component;
    if (form == 2 && NDIM == 3) return axis != component;
    return false;
}

// Calls body(std::integral_constant<int, form>) for a form 0 to 3. An unknown form is
// treated as the nodes (no axis staggered), as `is_staggered` does.
template <typename Body>
inline void with_form(i64 form, Body&& body) {
    switch (form) {
        case 0: body(std::integral_constant<int, 0>{}); break;
        case 1: body(std::integral_constant<int, 1>{}); break;
        case 2: body(std::integral_constant<int, 2>{}); break;
        case 3: body(std::integral_constant<int, 3>{}); break;
        default: body(std::integral_constant<int, 0>{}); break;
    }
}

// The components of a form: one per axis for a 1-form, one per normal (or pair) for a
// 2-form, one for the top form.
template <int NDIM, int FORM>
constexpr int form_components() {
    if constexpr (FORM == 0 || FORM == NDIM) return 1;
    else if constexpr (NDIM == 3 && FORM == 2) return 3;
    else return NDIM;
}

template <int COMPS, typename Body, int... C>
inline void for_each_component_impl(std::integer_sequence<int, C...>, Body&& body) {
    (body(std::integral_constant<int, C>{}), ...);
}

// Calls body(std::integral_constant<int, component>) for a component 0 to COMPS - 1.
template <int COMPS, typename Body>
inline void for_each_component(Body&& body) {
    for_each_component_impl<COMPS>(std::make_integer_sequence<int, COMPS>{},
                                   std::forward<Body>(body));
}

// The stencils of one position for every axis and both kinds: the nodes along an axis in
// [d][0] and the edges along it in [d][1], filled once and shared by the components.
template <int NDIM, int FORM, int DEGREE>
inline void fill_form_axes(const Grid<NDIM>& grid, const double* rel,
                           i64 (&node)[NDIM][2][DEGREE + 1],
                           double (&weight)[NDIM][2][DEGREE + 1],
                           int (&count)[NDIM][2]) {
    for (int d = 0; d < NDIM; ++d) {
        if constexpr (FORM != NDIM) {
            count[d][0] = DEGREE + 1;
            Spline<DEGREE>::fill(rel[d], grid.num[d], grid.periodic[d], node[d][0],
                                 weight[d][0]);
        }
        if constexpr (FORM != 0)
            count[d][1] = along_cell<DEGREE>(rel[d], grid.num[d], grid.periodic[d],
                                             node[d][1], weight[d][1]);
    }
}

// Whether a component's stencil has every node (the marker is not at a bounded wall, where
// an edge of the axis does not exist).
template <int NDIM, int FORM, int COMPONENT, int DEGREE>
inline bool full_stencil(const int (&count)[NDIM][2]) {
    for (int d = 0; d < NDIM; ++d) {
        const bool staggered = is_staggered<NDIM>(FORM, COMPONENT, d);
        const int kind = staggered ? 1 : 0;
        if (count[d][kind] != (staggered ? DEGREE : DEGREE + 1)) return false;
    }
    return true;
}

// Calls body(place, weight) for every node of a component with a full stencil: the loop
// bounds are known at compile time, so the loops are unrolled and their loads overlap.
template <int NDIM, int DEGREE, bool S0, bool S1, bool S2, typename Body>
inline void each_full(const i64 (&node)[NDIM][2][DEGREE + 1],
                      const double (&weight)[NDIM][2][DEGREE + 1],
                      const i64 (&stride)[NDIM], Body&& body) {
    constexpr int N0 = S0 ? DEGREE : DEGREE + 1;
    constexpr int N1 = S1 ? DEGREE : DEGREE + 1;
    constexpr int N2 = S2 ? DEGREE : DEGREE + 1;
    const int k0 = S0 ? 1 : 0;
    for (int a = 0; a < N0; ++a) {
        const i64 i0 = node[0][k0][a] * stride[0];
        const double w0 = weight[0][k0][a];
        if constexpr (NDIM == 1) {
            body(i0, w0);
        } else {
            const int k1 = S1 ? 1 : 0;
            for (int b = 0; b < N1; ++b) {
                const i64 row = i0 + node[1][k1][b] * stride[1];
                const double w = w0 * weight[1][k1][b];
                if constexpr (NDIM == 2) {
                    body(row, w);
                } else {
                    const int k2 = S2 ? 1 : 0;
                    for (int e = 0; e < N2; ++e)
                        body(row + node[2][k2][e] * stride[2], w * weight[2][k2][e]);
                }
            }
        }
    }
}

// The same with the runtime counts near a bounded wall, where an edge of the axis past
// the wall is dropped.
template <int NDIM, int DEGREE, typename Body>
inline void each_dynamic(const i64 (&node)[NDIM][2][DEGREE + 1],
                         const double (&weight)[NDIM][2][DEGREE + 1],
                         const int (&count)[NDIM][2], const int (&kind)[NDIM],
                         const i64 (&stride)[NDIM], Body&& body) {
    const int s0 = count[0][kind[0]];
    for (int a = 0; a < s0; ++a) {
        const i64 i0 = node[0][kind[0]][a] * stride[0];
        const double w0 = weight[0][kind[0]][a];
        if constexpr (NDIM == 1) {
            body(i0, w0);
        } else {
            const int s1 = count[1][kind[1]];
            for (int b = 0; b < s1; ++b) {
                const i64 row = i0 + node[1][kind[1]][b] * stride[1];
                const double w = w0 * weight[1][kind[1]][b];
                if constexpr (NDIM == 2) {
                    body(row, w);
                } else {
                    const int s2 = count[2][kind[2]];
                    for (int e = 0; e < s2; ++e)
                        body(row + node[2][kind[2]][e] * stride[2],
                             w * weight[2][kind[2]][e]);
                }
            }
        }
    }
}

// Writes a spline form (or, with `per_length`, the edge field) at the markers to `result`.
template <int NDIM, typename S>
void gather_forms(const Grid<NDIM>& grid, const Layout<NDIM>& layout, i64 degree, i64 form,
                  bool per_length, const S* positions, i64 markers, const double* field,
                  S* result) {
    i64 stride[NDIM];
    for (int d = 0; d < NDIM; ++d) stride[d] = layout.stride[d];
    with_form(form, [&](auto f) {
        with_degree(degree, [&](auto p) {
            constexpr int FORM = decltype(f)::value;
            constexpr int DEGREE = decltype(p)::value;
            if constexpr (FORM == 0 || FORM == NDIM) {
                // one component and one kind of stencil: nothing to share between components
#pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
                for (i64 marker = 0; marker < markers; ++marker) {
                    double rel[NDIM];
                    for (int d = 0; d < NDIM; ++d)
                        rel[d] = grid.on_axis(positions, markers, d, marker);
                    FormStencil<NDIM> stencil;
                    bool staggered[NDIM];
                    for (i64 c = 0; c < layout.components; ++c) {
                        for (int d = 0; d < NDIM; ++d)
                            staggered[d] = is_staggered<NDIM>(FORM, c, d);
                        stencil.template fill<DEGREE>(grid, rel, staggered);
                        double total = 0.0;
                        stencil.each(layout,
                                     [&](i64 at, double w) { total += w * field[at + c]; });
                        result[c * markers + marker] =
                                (S)(per_length ? total * grid.inverse[c] : total);
                    }
                }
            } else {
                constexpr int COMPS = form_components<NDIM, FORM>();
#pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
                for (i64 marker = 0; marker < markers; ++marker) {
                    double rel[NDIM];
                    for (int d = 0; d < NDIM; ++d)
                        rel[d] = grid.on_axis(positions, markers, d, marker);
                    i64 node[NDIM][2][DEGREE + 1];
                    double weight[NDIM][2][DEGREE + 1];
                    int count[NDIM][2];
                    fill_form_axes<NDIM, FORM, DEGREE>(grid, rel, node, weight, count);
                    for_each_component<COMPS>([&](auto c) {
                        constexpr int C = decltype(c)::value;
                        constexpr bool S0 = is_staggered<NDIM>(FORM, C, 0);
                        constexpr bool S1 = NDIM > 1 && is_staggered<NDIM>(FORM, C, 1);
                        constexpr bool S2 = NDIM > 2 && is_staggered<NDIM>(FORM, C, 2);
                        double total = 0.0;
                        const auto add = [&](i64 at, double w) { total += w * field[at + C]; };
                        if (full_stencil<NDIM, FORM, C, DEGREE>(count)) {
                            each_full<NDIM, DEGREE, S0, S1, S2>(node, weight, stride, add);
                        } else {
                            int kind[NDIM];
                            for (int d = 0; d < NDIM; ++d)
                                kind[d] = is_staggered<NDIM>(FORM, C, d);
                            each_dynamic<NDIM, DEGREE>(node, weight, count, kind, stride, add);
                        }
                        result[C * markers + marker] =
                                (S)(per_length ? total * grid.inverse[C] : total);
                    });
                }
            }
        });
    });
}

// Adds the markers' values to a spline form.
template <int NDIM, typename S>
void scatter_forms(const Grid<NDIM>& grid, const Layout<NDIM>& layout, i64 degree, i64 form,
                   const S* positions, const S* values, i64 markers, double* field) {
    i64 stride[NDIM];
    for (int d = 0; d < NDIM; ++d) stride[d] = layout.stride[d];
    const auto chunk = [&](i64 first, i64 last, double* buffer) {
        with_form(form, [&](auto f) {
            with_degree(degree, [&](auto p) {
                constexpr int FORM = decltype(f)::value;
                constexpr int DEGREE = decltype(p)::value;
                for (i64 marker = first; marker < last; ++marker) {
                    if constexpr (FORM == 0 || FORM == NDIM) {
                        double rel[NDIM];
                        for (int d = 0; d < NDIM; ++d)
                            rel[d] = grid.on_axis(positions, markers, d, marker);
                        for (i64 c = 0; c < layout.components; ++c) {
                            const double value = values[c * markers + marker];
                            if (value == 0.0) continue;
                            bool staggered[NDIM];
                            for (int d = 0; d < NDIM; ++d)
                                staggered[d] = is_staggered<NDIM>(FORM, c, d);
                            FormStencil<NDIM> stencil;
                            stencil.template fill<DEGREE>(grid, rel, staggered);
                            stencil.each(layout, [&](i64 at, double w) {
                                buffer[at + c] += w * value;
                            });
                        }
                    } else {
                        // a marker whose values are all zero deposits nothing and its
                        // position is not read (it may be non-finite), as in the NumPy
                        // version
                        bool active = false;
                        for (i64 c = 0; c < layout.components; ++c)
                            active |= values[c * markers + marker] != S(0);
                        if (!active) continue;
                        double rel[NDIM];
                        for (int d = 0; d < NDIM; ++d)
                            rel[d] = grid.on_axis(positions, markers, d, marker);
                        constexpr int COMPS = form_components<NDIM, FORM>();
                        i64 node[NDIM][2][DEGREE + 1];
                        double weight[NDIM][2][DEGREE + 1];
                        int count[NDIM][2];
                        fill_form_axes<NDIM, FORM, DEGREE>(grid, rel, node, weight, count);
                        for_each_component<COMPS>([&](auto c) {
                            constexpr int C = decltype(c)::value;
                            const double value = values[C * markers + marker];
                            if (value == 0.0) return;
                            constexpr bool S0 = is_staggered<NDIM>(FORM, C, 0);
                            constexpr bool S1 = NDIM > 1 && is_staggered<NDIM>(FORM, C, 1);
                            constexpr bool S2 = NDIM > 2 && is_staggered<NDIM>(FORM, C, 2);
                            const auto add = [&](i64 at, double w) {
                                buffer[at + C] += w * value;
                            };
                            if (full_stencil<NDIM, FORM, C, DEGREE>(count)) {
                                each_full<NDIM, DEGREE, S0, S1, S2>(node, weight, stride,
                                                                    add);
                            } else {
                                int kind[NDIM];
                                for (int d = 0; d < NDIM; ++d)
                                    kind[d] = is_staggered<NDIM>(FORM, C, d);
                                each_dynamic<NDIM, DEGREE>(node, weight, count, kind,
                                                           stride, add);
                            }
                        });
                    }
                }
            });
        });
    };
    // The stencil's buffer updates plus the setup per component of a marker.
    i64 updates = 0;
    for (i64 c = 0; c < layout.components; ++c) {
        i64 nodes = 1;
        for (int d = 0; d < NDIM; ++d)
            nodes *= is_staggered<NDIM>(form, c, d) ? degree : degree + 1;
        updates += nodes;
    }
    const double work = (double)markers * (double)(updates + 32 * layout.components);
    if (max_threads() * layout.size() > MAX_BUFFER_VALUES) chunk(0, markers, field);
    else scatter_private(markers, layout.size(), field, layout.size(), chunk, work);
}

// Writes the field of the lowest-order (Whitney) edges at the markers to `result`:
// component a is the sum over the cell's edges along a, linear across them, per length.
template <int NDIM, typename S>
void gather_edges(const Grid<NDIM>& grid, const Layout<NDIM>& layout, const S* positions,
                  i64 markers, const double* edges, S* result) {
#pragma omp parallel for schedule(dynamic, 4096) if (markers >= MIN_PARALLEL_GATHER)
    for (i64 marker = 0; marker < markers; ++marker) {
        if constexpr (NDIM == 1) {
            double rel = grid.cells(positions, markers, 0, marker);
            const i64 cell = Linear::left(rel, grid.num[0], grid.periodic[0]);
            result[marker] = (S)(edges[cell * layout.stride[0]] * grid.inverse[0]);
            continue;
        }
        i64 at[NDIM][2];
        double weight[NDIM][2];
        for (int d = 0; d < NDIM; ++d) {
            Linear::fill(grid.cells(positions, markers, d, marker), grid.num[d],
                         grid.periodic[d], at[d], weight[d]);
            at[d][0] *= layout.stride[d];
            at[d][1] *= layout.stride[d];
        }
        for (int c = 0; c < NDIM; ++c) {
            double total;
            if constexpr (NDIM < 3) {
                const int u = NDIM - 1 - c;
                const double* row = edges + at[c][0] + c;
                total = weight[u][0] * row[at[u][0]] + weight[u][1] * row[at[u][1]];
            } else {
                const int u = c == 0 ? 1 : 0, v = c == 2 ? 1 : 2;
                const double* row = edges + at[c][0] + c;
                total = weight[u][0] * weight[v][0] * row[at[u][0] + at[v][0]]
                      + weight[u][1] * weight[v][0] * row[at[u][1] + at[v][0]]
                      + weight[u][0] * weight[v][1] * row[at[u][0] + at[v][1]]
                      + weight[u][1] * weight[v][1] * row[at[u][1] + at[v][1]];
            }
            result[c * markers + marker] = (S)(total * grid.inverse[c]);
        }
    }
}

}  // namespace patchwork_grid

#endif  // PATCHWORK_KERNELS_GRID_MARKERS_HPP
