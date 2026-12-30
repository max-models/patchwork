// The deposit of charges moving along straight paths onto the edges of one grid.
//
// Every edge gets the charge times the integral of its basis function along the path, so
// the deposit is charge conserving: its divergence is the change of the charge density.

#ifndef PATCHWORK_KERNELS_GRID_PATHS_HPP
#define PATCHWORK_KERNELS_GRID_PATHS_HPP

#include "patchwork/kernels/grid_markers.hpp"
#include "patchwork/kernels/whitney_cell.hpp"

namespace patchwork_grid {

// False for a NaN, an infinity or a position too far to follow cell by cell.
inline bool in_range(double rel) { return rel > -1.0e300 && rel < 1.0e300; }

// The mean number of cells a path crosses plus one (a path at least lies in one cell),
// over evenly spaced samples of the paths: the work estimate of the parallel scatters.
template <int NDIM, typename S>
double mean_path_pieces(const Grid<NDIM>& grid, const S* start, const S* end,
                        const S* charges, i64 paths) {
    constexpr int SAMPLES = 32;
    const i64 count = std::min<i64>(paths, SAMPLES);
    double total = 0.0;
    i64 used = 0;
    for (i64 k = 0; k < count; ++k) {
        const i64 path = count == 1 ? 0 : k * (paths - 1) / (count - 1);
        if (charges[path] == 0.0) continue;
        double cells = 0.0;
        bool finite = true;
        for (int d = 0; d < NDIM; ++d) {
            const double from = grid.cells(start, paths, d, path);
            const double to = grid.cells(end, paths, d, path);
            finite = finite && in_range(from) && in_range(to);
            cells += std::fabs(to - from);
        }
        if (!finite) continue;
        total += cells;
        ++used;
    }
    return used ? 1.0 + total / used : 1.0;
}

// The lowest-order (Whitney) edges: the path is cut at the grid planes, and in a cell the
// average of an edge's weight over the piece is known exactly.
template <int NDIM, typename S>
void deposit_paths(const Grid<NDIM>& grid, const Layout<NDIM>& layout, const S* start,
                   const S* end, const S* charges, i64 paths, double* edges) {
    const auto on_axis = [&](double rel, int d) {
        return grid.periodic[d] == 1 ? rel : clamped(rel, grid.num[d]);
    };
    const auto chunk = [&](i64 first, i64 last, double* buffer) {
        for (i64 path = first; path < last; ++path) {
            const double q = charges[path];
            if (q == 0.0) continue;
            double from[NDIM], to[NDIM], delta[NDIM], plane[NDIM], step[NDIM], begin[NDIM];
            bool finite = true;
            for (int d = 0; d < NDIM; ++d) {
                from[d] = grid.cells(start, paths, d, path);
                to[d] = grid.cells(end, paths, d, path);
                finite = finite && in_range(from[d]) && in_range(to[d]);
            }
            if (!finite) continue;
            for (int d = 0; d < NDIM; ++d) {
                delta[d] = to[d] - from[d];
                patchwork_first_plane(from[d], delta[d], &plane[d], &step[d]);
                begin[d] = on_axis(from[d], d);
            }
            double time = 0.0;
            while (time < 1.0) {
                double crossing[NDIM];  // the times at which the next planes are reached
                double next = 1.0;
                for (int d = 0; d < NDIM; ++d) {
                    crossing[d] = patchwork_plane_time(plane[d], from[d], delta[d]);
                    if (crossing[d] < next) next = crossing[d];
                }
                i64 at[NDIM][2];
                double weight[NDIM][2], length[NDIM];
                for (int d = 0; d < NDIM; ++d) {
                    const double stop = on_axis(next < 1.0 ? from[d] + next * delta[d] : to[d], d);
                    if (crossing[d] <= next) plane[d] += step[d];
                    Linear::fill(0.5 * (begin[d] + stop), grid.num[d], grid.periodic[d], at[d],
                                 weight[d]);
                    at[d][0] *= layout.stride[d];
                    at[d][1] *= layout.stride[d];
                    length[d] = stop - begin[d];
                    begin[d] = stop;
                }
                for (int c = 0; c < NDIM; ++c) {
                    const double along = q * length[c];
                    double* row = buffer + at[c][0] + c;
                    if constexpr (NDIM == 1) {
                        row[0] += along;
                    } else if constexpr (NDIM == 2) {
                        const int u = 1 - c;
                        row[at[u][0]] += weight[u][0] * along;
                        row[at[u][1]] += weight[u][1] * along;
                    } else {
                        // quadratic along the piece: the midpoint value and a cross term
                        const int u = c == 0 ? 1 : 0, v = c == 2 ? 1 : 2;
                        const auto average = [&](int upper_u, int upper_v) {
                            return along * patchwork_edge_path_weight(weight[u][1], weight[v][1],
                                                                      length[u], length[v],
                                                                      upper_u, upper_v);
                        };
                        row[at[u][0] + at[v][0]] += average(0, 0);
                        row[at[u][1] + at[v][0]] += average(1, 0);
                        row[at[u][0] + at[v][1]] += average(0, 1);
                        row[at[u][1] + at[v][1]] += average(1, 1);
                    }
                }
                time = next;
            }
        }
    };
    const i64 per_piece = NDIM == 1 ? 1 : NDIM == 2 ? 4 : 12;
    const double pieces = mean_path_pieces<NDIM>(grid, start, end, charges, paths);
    const double entry = 64.0 + 32.0 * layout.components;
    const double work = (double)paths * (pieces * (double)per_piece + entry);
    scatter_private(paths, layout.size() / NDIM, edges, layout.size(), chunk, work);
}

// The Gauss-Legendre rule of `count` (1 to 5) points on [0, 1].
inline void gauss_rule(int count, double* point, double* weight) {
    static constexpr double points[5][5] = {
        {0.5},
        {0.21132486540518713, 0.7886751345948129},
        {0.1127016653792583, 0.5, 0.8872983346207417},
        {0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262},
        {0.04691007703066802, 0.23076534494715845, 0.5, 0.7692346550528415,
         0.9530899229693319},
    };
    static constexpr double weights[5][5] = {
        {1.0},
        {0.5, 0.5},
        {0.2777777777777778, 0.4444444444444444, 0.2777777777777778},
        {0.17392742256872692, 0.3260725774312731, 0.3260725774312731, 0.17392742256872692},
        {0.11846344252809454, 0.2393143352496832, 0.28444444444444444, 0.2393143352496832,
         0.11846344252809454},
    };
    for (int g = 0; g < count; ++g) {
        point[g] = points[count - 1][g];
        weight[g] = weights[count - 1][g];
    }
}

// Fills `cuts` with 0, the sorted times at which the path from r0 to r1 crosses the knot
// planes k + shift and the walls, and 1; returns their number. The caller keeps every
// axis's extent within 4 cells, so 32 entries suffice.
template <int NDIM>
int path_cuts(const Grid<NDIM>& grid, const double* r0, const double* r1, double shift,
              double* cuts) {
    int count = 0;
    cuts[count++] = 0.0;
    for (int d = 0; d < NDIM; ++d) {
        const double delta = r1[d] - r0[d];
        if (delta == 0.0) continue;
        const auto cut = [&](double plane) {
            const double t = (plane - r0[d]) / delta;
            if (t > 0.0 && t < 1.0) cuts[count++] = t;
        };
        const double low = std::min(r0[d], r1[d]), high = std::max(r0[d], r1[d]);
        const double offset = grid.periodic[d] == 2 ? 0.0 : shift;  // clamped: the nodes
        for (double plane = std::floor(low - offset) + 1.0 + offset; plane < high; plane += 1.0)
            cut(plane);
        if (grid.periodic[d] != 1) {
            cut(0.0);
            cut(grid.num[d] - 1.0);
        }
    }
    std::sort(cuts + 1, cuts + count);
    cuts[count++] = 1.0;
    return count;
}

// The spline edges of degree 1 to 3: between two knot planes the integrand is a polynomial,
// which the Gauss rule integrates exactly.
template <int NDIM, typename S>
void deposit_paths_spline(const Grid<NDIM>& grid, const Layout<NDIM>& layout, i64 degree,
                          const S* start, const S* end, const S* charges, i64 paths,
                          double* edges) {
    if (degree < 1) return;
    const double shift = degree % 2 == 0 ? 0.5 : 0.0;
    const int num_points = (int)(NDIM * degree - 1) / 2 + 1;
    double point[5], share[5];
    gauss_rule(num_points, point, share);
    const auto chunk = [&](i64 first, i64 last, double* buffer) {
        with_degree(degree, [&](auto p) {
            for (i64 path = first; path < last; ++path) {
                const double q = charges[path];
                if (q == 0.0) continue;
                double r0[NDIM], r1[NDIM], extent = 0.0;
                bool finite = true;
                for (int d = 0; d < NDIM; ++d) {
                    finite = finite && std::isfinite(start[d * paths + path])
                             && std::isfinite(end[d * paths + path]);
                    r0[d] = grid.cells(start, paths, d, path);
                    r1[d] = grid.cells(end, paths, d, path);
                    extent = std::max(extent, std::fabs(r1[d] - r0[d]));
                }
                if (!finite) continue;
                const i64 stretches = (i64)(extent / 4.0) + 1;
                for (i64 stretch = 0; stretch < stretches; ++stretch) {
                    double a0[NDIM], a1[NDIM], cuts[32];
                    for (int d = 0; d < NDIM; ++d) {
                        a0[d] = r0[d] + (r1[d] - r0[d]) * stretch / stretches;
                        a1[d] = r0[d] + (r1[d] - r0[d]) * (stretch + 1) / stretches;
                    }
                    const int num_cuts = path_cuts<NDIM>(grid, a0, a1, shift, cuts);
                    for (int piece = 0; piece + 1 < num_cuts; ++piece) {
                        const double t0 = cuts[piece], t1 = cuts[piece + 1];
                        if (t1 <= t0) continue;
                        double begin[NDIM], step[NDIM];
                        for (int d = 0; d < NDIM; ++d) {
                            begin[d] = a0[d] + t0 * (a1[d] - a0[d]);
                            double finish = a0[d] + t1 * (a1[d] - a0[d]);
                            if (grid.periodic[d] != 1) {
                                begin[d] = clamped(begin[d], grid.num[d]);
                                finish = clamped(finish, grid.num[d]);
                            }
                            step[d] = finish - begin[d];
                        }
                        for (int g = 0; g < num_points; ++g) {
                            double rel[NDIM];
                            for (int d = 0; d < NDIM; ++d) rel[d] = begin[d] + point[g] * step[d];
                            for (int c = 0; c < NDIM; ++c) {
                                const double amount = q * share[g] * step[c];
                                if (amount == 0.0) continue;
                                bool staggered[NDIM];
                                for (int d = 0; d < NDIM; ++d) staggered[d] = d == c;
                                FormStencil<NDIM> stencil;
                                stencil.template fill<decltype(p)::value>(grid, rel, staggered);
                                stencil.each(layout, [&](i64 at, double w) {
                                    buffer[at + c] += amount * w;
                                });
                            }
                        }
                    }
                }
            }
        });
    };
    i64 per_point = 0;
    for (i64 c = 0; c < layout.components; ++c) {
        i64 nodes = 1;
        for (int d = 0; d < NDIM; ++d)
            nodes *= d == c ? degree : degree + 1;
        per_point += nodes;
    }
    const double pieces = mean_path_pieces<NDIM>(grid, start, end, charges, paths);
    const double entry = 96.0 + 32.0 * layout.components;
    const double work =
        (double)paths * (pieces * (double)(num_points * per_point) + entry);
    if (max_threads() * layout.size() > MAX_BUFFER_VALUES) chunk(0, paths, edges);
    else scatter_private(paths, layout.size(), edges, layout.size(), chunk, work);
}

}  // namespace patchwork_grid

#endif  // PATCHWORK_KERNELS_GRID_PATHS_HPP
